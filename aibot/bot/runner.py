"""Bot lifecycle runner: signals, background loops, and graceful shutdown."""

from __future__ import annotations

import asyncio
import signal
import sqlite3
from typing import Any

from aibot.bot.client import AIBot
from aibot.bot.heartbeat import heartbeat_loop
from aibot.bot.reconcile import reconcile_loop
from aibot.core.config import Config, ConfigError
from aibot.core.logging import get_logger
from aibot.core.registry import MANIFESTS

try:
    import discord
    from discord import app_commands
except ModuleNotFoundError:  # pragma: no cover - host tests may run without discord.py
    discord = None  # type: ignore[assignment]
    app_commands = None  # type: ignore[assignment]

logger = get_logger(__name__)


async def _wait_for_ready_or_stop(ready: asyncio.Event, stop: asyncio.Event) -> bool:
    """Return True when ``ready`` triggers first, or False if ``stop`` triggers first."""
    if stop.is_set():
        return False
    if ready.is_set():
        return True

    ready_waiter = asyncio.create_task(ready.wait())
    stop_waiter = asyncio.create_task(stop.wait())
    try:
        done, pending = await asyncio.wait(
            {ready_waiter, stop_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        return ready_waiter in done and not stop.is_set()
    except asyncio.CancelledError:
        ready_waiter.cancel()
        stop_waiter.cancel()
        await asyncio.gather(ready_waiter, stop_waiter, return_exceptions=True)
        raise


async def _close_extensions(bot: Any) -> None:
    ext_names: list[str] = []
    seen: set[str] = set()
    for collection in (getattr(bot, "loaded_extensions", ()), getattr(bot, "extensions", ())):
        for name in list(collection):
            if name not in seen:
                seen.add(name)
                ext_names.append(name)

    for ext in ext_names:
        try:
            await bot.unload_extension(ext)
        except Exception as exc:
            logger.warning(
                "failed to unload extension during shutdown",
                extra={"extension": ext, "error_type": type(exc).__name__},
            )


async def clear_global_commands(config: Config) -> int:
    """Authenticate a bare Discord client, clear global app commands, and sync globally."""
    if discord is None or app_commands is None:
        raise RuntimeError("discord.py is required to clear global commands")
    if config.discord_token is None:
        raise ConfigError("DISCORD_TOKEN is required to clear global commands")

    client = discord.Client(intents=discord.Intents.none())
    tree = app_commands.CommandTree(client)
    try:
        async with client:
            await client.login(config.discord_token.reveal())
            tree.clear_commands(guild=None)
            synced = await tree.sync(guild=None)
    finally:
        if not client.is_closed():
            await client.close()

    return len(synced) if synced is not None else 0


async def run_bot(config: Config, conn: sqlite3.Connection) -> int:
    """Build and run the Discord bot with reconcile and heartbeat loops."""
    if config.discord_token is None:
        raise ConfigError("DISCORD_TOKEN is required to run the bot")
    if config.guild_id is None:
        raise ConfigError("AIBOT_GUILD_ID is required to run the bot")

    bot = AIBot(config, conn, MANIFESTS)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    installed_signals: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
            installed_signals.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    async def _run_reconcile() -> None:
        if not await _wait_for_ready_or_stop(bot.setup_complete, stop):
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=2.0)
            return
        except asyncio.TimeoutError:
            pass
        await reconcile_loop(
            bot,
            conn,
            MANIFESTS,
            bot.capabilities,
            interval=2.0,
            stop=stop,
        )

    async def _run_heartbeat() -> None:
        if not await _wait_for_ready_or_stop(bot.setup_complete, stop):
            return
        await heartbeat_loop(conn, bot, interval=30.0, stop=stop)

    async def _watch_stop() -> None:
        await stop.wait()
        if not bot.is_closed():
            await bot.close()

    reconcile_task = asyncio.create_task(_run_reconcile(), name="aibot-reconcile")
    heartbeat_task = asyncio.create_task(_run_heartbeat(), name="aibot-heartbeat")
    stop_watcher = asyncio.create_task(_watch_stop(), name="aibot-stop-watcher")
    tasks = (reconcile_task, heartbeat_task, stop_watcher)

    try:
        await bot.start(config.discord_token.reveal())
    finally:
        stop.set()
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        await _close_extensions(bot)
        if not bot.is_closed():
            await bot.close()

    return 0
