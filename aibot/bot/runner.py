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


def _is_privileged_intent_rejection(exc: BaseException) -> bool:
    """Return True for Gateway close 4014 / PrivilegedIntentsRequired errors."""
    if discord is not None:
        privileged_cls = getattr(discord, "PrivilegedIntentsRequired", None)
        if isinstance(privileged_cls, type) and isinstance(exc, privileged_cls):
            return True
        conn_closed_cls = getattr(discord, "ConnectionClosed", None)
        if conn_closed_cls is None:
            conn_closed_cls = getattr(getattr(discord, "errors", None), "ConnectionClosed", None)
        if (
            isinstance(conn_closed_cls, type)
            and isinstance(exc, conn_closed_cls)
            and getattr(exc, "code", None) == 4014
        ):
            return True
    name = type(exc).__name__
    if name == "PrivilegedIntentsRequired":
        return True
    if name == "ConnectionClosed" and getattr(exc, "code", None) == 4014:
        return True
    return False


def _message_content_is_only_privileged_intent(bot: Any) -> bool:
    """Return True when Message Content is the sole requested privileged intent on ``bot``."""
    return _matches_expected_privileged_intents(
        bot,
        expect_message_content=True,
        expect_members=False,
    )


def _matches_expected_privileged_intents(
    bot: Any,
    *,
    expect_message_content: bool,
    expect_members: bool,
) -> bool:
    """Return True when ``bot.intents`` requests only the expected privileged intent bits."""
    intents = getattr(bot, "intents", None)
    if intents is None:
        return False
    return (
        bool(getattr(intents, "message_content", False)) is expect_message_content
        and bool(getattr(intents, "members", False)) is expect_members
        and not bool(getattr(intents, "presences", False))
    )


async def _run_bot_attempt(
    bot: Any,
    config: Config,
    conn: sqlite3.Connection,
    process_stop: asyncio.Event,
) -> None:
    """Run one client attempt with attempt-scoped background loops and cleanup."""
    assert config.discord_token is not None
    attempt_stop = asyncio.Event()

    async def _run_reconcile() -> None:
        if not await _wait_for_ready_or_stop(bot.setup_complete, attempt_stop):
            return
        try:
            await asyncio.wait_for(attempt_stop.wait(), timeout=2.0)
            return
        except asyncio.TimeoutError:
            pass
        await reconcile_loop(
            bot,
            conn,
            MANIFESTS,
            bot.capabilities,
            interval=2.0,
            stop=attempt_stop,
        )

    async def _run_heartbeat() -> None:
        if not await _wait_for_ready_or_stop(bot.setup_complete, attempt_stop):
            return
        await heartbeat_loop(conn, bot, interval=30.0, stop=attempt_stop)

    async def _watch_stop() -> None:
        if not await _wait_for_ready_or_stop(process_stop, attempt_stop):
            return
        attempt_stop.set()
        if not bot.is_closed():
            await bot.close()

    reconcile_task = asyncio.create_task(_run_reconcile(), name="aibot-reconcile")
    heartbeat_task = asyncio.create_task(_run_heartbeat(), name="aibot-heartbeat")
    stop_watcher = asyncio.create_task(_watch_stop(), name="aibot-stop-watcher")
    tasks = (reconcile_task, heartbeat_task, stop_watcher)

    try:
        await bot.start(config.discord_token.reveal())
    finally:
        attempt_stop.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        await _close_extensions(bot)
        if not bot.is_closed():
            await bot.close()


async def run_bot(config: Config, conn: sqlite3.Connection) -> int:
    """Build and run the Discord bot with reconcile, heartbeat, and 4014 degraded fallback."""
    if config.discord_token is None:
        raise ConfigError("DISCORD_TOKEN is required to run the bot")
    if config.guild_id is None:
        raise ConfigError("AIBOT_GUILD_ID is required to run the bot")

    process_stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    installed_signals: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, process_stop.set)
            installed_signals.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    attempts: tuple[tuple[bool, bool, str], ...]
    if config.reaction_roles_member_intent:
        attempts = (
            (True, True, "enabled"),
            (True, False, "dropped"),
            (False, False, "dropped"),
        )
    else:
        attempts = (
            (True, False, "off"),
            (False, False, "off"),
        )

    try:
        for idx, (enable_message_content, enable_members, members_status) in enumerate(attempts):
            if process_stop.is_set():
                break
            bot = AIBot(
                config,
                conn,
                MANIFESTS,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_status,
            )
            try:
                await _run_bot_attempt(bot, config, conn, process_stop)
                break
            except Exception as exc:
                has_next = idx + 1 < len(attempts)
                if (
                    has_next
                    and _is_privileged_intent_rejection(exc)
                    and _matches_expected_privileged_intents(
                        bot,
                        expect_message_content=enable_message_content,
                        expect_members=enable_members,
                    )
                ):
                    if enable_members:
                        logger.warning(
                            "members_intent_unavailable",
                            extra={
                                "category": "members_intent_unavailable",
                                "reason": "members_intent_denied",
                            },
                        )
                    else:
                        logger.warning(
                            "channel_context_unavailable",
                            extra={
                                "category": "channel_context_unavailable",
                                "reason": "message_content_denied",
                            },
                        )
                    if process_stop.is_set():
                        break
                    continue
                raise
    finally:
        process_stop.set()
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    return 0
