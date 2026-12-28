"""Periodic bot liveness heartbeat into SQLite ``bot_status``."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import sqlite3
from typing import Any

from aibot import __version__
from aibot.bot.channels import publish_guild_channels
from aibot.bot.reconcile import _get_bot_guild_id
from aibot.core.db import transaction
from aibot.core.logging import get_logger

logger = get_logger(__name__)


def _is_bot_ready(bot: Any) -> bool:
    # Known limitation: a gateway outage does not clear is_ready(), so
    # gateway_connected can stay true while disconnected until a
    # connection-state hook is added.
    is_ready_fn = getattr(bot, "is_ready", None)
    is_closed_fn = getattr(bot, "is_closed", None)
    ready = bool(is_ready_fn()) if callable(is_ready_fn) else False
    closed = bool(is_closed_fn()) if callable(is_closed_fn) else False
    return ready and not closed


def _bot_identity(bot: Any) -> tuple[str | None, str | None, str | None]:
    """Return the bot's Discord identity (user id, username, global name) when available."""
    user = getattr(bot, "user", None)
    if user is None:
        return (None, None, None)
    raw_id = getattr(user, "id", None)
    user_id = str(raw_id) if raw_id is not None else None
    username = getattr(user, "name", None)
    global_name = getattr(user, "global_name", None)
    return (
        user_id or None,
        username.strip() if isinstance(username, str) and username.strip() else None,
        global_name.strip()
        if isinstance(global_name, str) and global_name.strip()
        else None,
    )


def write_heartbeat(
    conn: sqlite3.Connection,
    bot: Any,
    *,
    started_at: str,
    version: str = __version__,
    now: str | None = None,
    gateway_connected: bool | None = None,
) -> bool:
    """UPSERT row 1 in ``bot_status`` with heartbeat metadata, never touching reconcile columns.

    When connected (``bot.is_ready() and not bot.is_closed()`` unless explicitly overridden),
    updates ``last_beat_at`` and sets ``gateway_connected = 1``. Otherwise sets
    ``gateway_connected = 0`` without advancing ``last_beat_at``.
    """
    connected = _is_bot_ready(bot) if gateway_connected is None else bool(gateway_connected)
    guild_id = _get_bot_guild_id(bot)
    guild_id_str = str(guild_id) if guild_id is not None else None
    bot_user_id, bot_username, bot_global_name = _bot_identity(bot)

    if connected:
        beat_at = datetime.now(timezone.utc).isoformat() if now is None else now
        with transaction(conn):
            conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, version, gateway_connected, "
                "bot_user_id, bot_username, bot_global_name) "
                "VALUES (1, ?, ?, ?, ?, 1, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "started_at = excluded.started_at, "
                "last_beat_at = excluded.last_beat_at, "
                "guild_id = excluded.guild_id, "
                "version = excluded.version, "
                "gateway_connected = 1, "
                "bot_user_id = CASE WHEN excluded.bot_user_id IS NULL "
                "THEN bot_status.bot_user_id ELSE excluded.bot_user_id END, "
                "bot_username = CASE WHEN excluded.bot_user_id IS NULL "
                "THEN bot_status.bot_username ELSE excluded.bot_username END, "
                "bot_global_name = CASE WHEN excluded.bot_user_id IS NULL "
                "THEN bot_status.bot_global_name ELSE excluded.bot_global_name END",
                (
                    started_at,
                    beat_at,
                    guild_id_str,
                    version,
                    bot_user_id,
                    bot_username,
                    bot_global_name,
                ),
            )
        return True

    with transaction(conn):
        conn.execute(
            "INSERT INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, version, gateway_connected, "
            "bot_user_id, bot_username, bot_global_name) "
            "VALUES (1, ?, NULL, ?, ?, 0, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "started_at = excluded.started_at, "
            "guild_id = excluded.guild_id, "
            "version = excluded.version, "
            "gateway_connected = 0, "
            "bot_user_id = CASE WHEN excluded.bot_user_id IS NULL "
            "THEN bot_status.bot_user_id ELSE excluded.bot_user_id END, "
            "bot_username = CASE WHEN excluded.bot_user_id IS NULL "
            "THEN bot_status.bot_username ELSE excluded.bot_username END, "
            "bot_global_name = CASE WHEN excluded.bot_user_id IS NULL "
            "THEN bot_status.bot_global_name ELSE excluded.bot_global_name END",
            (
                started_at,
                guild_id_str,
                version,
                bot_user_id,
                bot_username,
                bot_global_name,
            ),
        )
    return False


async def heartbeat_loop(
    conn: sqlite3.Connection,
    bot: Any,
    *,
    interval: float = 30.0,
    stop: asyncio.Event | None = None,
) -> None:
    """Periodically update ``bot_status`` row 1 until ``stop`` is set or cancelled."""
    started_at = getattr(bot, "started_at", None) or datetime.now(timezone.utc).isoformat()
    wrote_disconnected = False
    try:
        while True:
            if stop is not None and stop.is_set():
                return
            try:
                if _is_bot_ready(bot):
                    write_heartbeat(
                        conn,
                        bot,
                        started_at=started_at,
                        gateway_connected=True,
                    )
                    wrote_disconnected = False
                    try:
                        publish_guild_channels(conn, bot)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("channel catalog publish failed")
                elif not wrote_disconnected:
                    write_heartbeat(
                        conn,
                        bot,
                        started_at=started_at,
                        gateway_connected=False,
                    )
                    wrote_disconnected = True
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("heartbeat write failed")

            if stop is None:
                await asyncio.sleep(interval)
            else:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    continue
    finally:
        if not wrote_disconnected:
            try:
                write_heartbeat(
                    conn,
                    bot,
                    started_at=started_at,
                    gateway_connected=False,
                )
            except Exception:
                logger.exception("heartbeat shutdown write failed")
