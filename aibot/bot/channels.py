"""Bot-side guild channel catalog publisher reading from the Discord gateway cache."""

from __future__ import annotations

import sqlite3
from typing import Any

from aibot.bot.reconcile import _get_bot_guild_id
from aibot.core.channels import ChannelRecord, sync_guild_channels
from aibot.core.logging import get_logger

logger = get_logger(__name__)

_PUBLISHABLE_KINDS: dict[str, str] = {
    "text": "text",
    "news": "announcement",
    "announcement": "announcement",
    "voice": "voice",
    "stage_voice": "stage",
    "stage": "stage",
    "forum": "forum",
    "media": "media",
}


def _raw_channel_type_name(channel: Any) -> str | None:
    raw_type = getattr(channel, "type", None)
    if raw_type is None:
        return None
    if isinstance(raw_type, str):
        return raw_type
    if hasattr(raw_type, "name"):
        return str(raw_type.name)
    return str(raw_type)


def _channel_kind(channel: Any) -> str | None:
    raw_name = _raw_channel_type_name(channel)
    if raw_name is None:
        return None
    return _PUBLISHABLE_KINDS.get(raw_name.lower())


def _can_view(channel: Any, member: Any) -> bool:
    perms_fn = getattr(channel, "permissions_for", None)
    if not callable(perms_fn):
        return False
    perms = perms_fn(member)
    return bool(getattr(perms, "view_channel", False))


def collect_visible_guild_channels(guild: Any) -> list[ChannelRecord] | None:
    """Read visible publishable channels from a cached Discord guild object.

    Returns ``None`` when the guild is unavailable or its bot member (``guild.me``)
    is missing, signaling the caller to skip publication and preserve the last snapshot.
    """
    if guild is None or getattr(guild, "unavailable", False):
        return None
    me = getattr(guild, "me", None)
    if me is None:
        return None

    records: list[ChannelRecord] = []
    logged_unmapped: set[tuple[str | None, str | None]] = set()
    for channel in getattr(guild, "channels", ()):
        kind = _channel_kind(channel)
        if kind is None:
            raw_channel_id = getattr(channel, "id", None)
            channel_id_str = str(raw_channel_id) if raw_channel_id is not None else None
            raw_type_name = _raw_channel_type_name(channel)
            unmapped_key = (channel_id_str, raw_type_name)
            if unmapped_key not in logged_unmapped:
                logged_unmapped.add(unmapped_key)
                logger.debug(
                    "skipping unmapped channel type channel_id=%s raw_type=%s",
                    channel_id_str,
                    raw_type_name,
                    extra={
                        "channel_id": channel_id_str,
                        "raw_type": raw_type_name,
                    },
                )
            continue
        if not _can_view(channel, me):
            continue

        channel_id = getattr(channel, "id", None)
        name = getattr(channel, "name", None)
        if channel_id is None or name is None:
            continue

        position = getattr(channel, "position", None)

        category = getattr(channel, "category", None)
        category_id: str | None = None
        category_name: str | None = None
        category_position: int | None = None
        if category is not None and _can_view(category, me):
            raw_cat_id = getattr(category, "id", None)
            raw_cat_name = getattr(category, "name", None)
            if raw_cat_id is not None:
                category_id = str(raw_cat_id)
            if raw_cat_name is not None:
                category_name = str(raw_cat_name)
            category_position = getattr(category, "position", None)

        records.append(
            ChannelRecord(
                channel_id=str(channel_id),
                name=str(name),
                kind=kind,
                category_id=category_id,
                category_name=category_name,
                position=position,
                category_position=category_position,
            )
        )

    return records


def publish_guild_channels(
    conn: sqlite3.Connection,
    bot: Any,
    *,
    now: str | None = None,
) -> tuple[int, int] | None:
    """Publish changed/deleted visible channels for the configured guild from gateway cache.

    Skips publication without modifying SQLite when the guild is absent/unavailable or
    its bot member is missing. Returns ``(upserted, deleted)`` when synced, or ``None``
    when skipped.
    """
    guild_id = _get_bot_guild_id(bot)
    if guild_id is None:
        return None

    get_guild = getattr(bot, "get_guild", None)
    if not callable(get_guild):
        return None

    guild = get_guild(guild_id)
    records = collect_visible_guild_channels(guild)
    if records is None:
        return None

    return sync_guild_channels(conn, guild_id, records, now=now)
