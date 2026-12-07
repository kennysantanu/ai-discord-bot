"""Bot-side guild channel catalog publisher reading from the Discord gateway cache."""

from __future__ import annotations

import sqlite3
from typing import Any

from aibot.bot.reconcile import _get_bot_guild_id
from aibot.core.channels import ChannelRecord, sync_guild_channels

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


def _channel_kind(channel: Any) -> str | None:
    raw_type = getattr(channel, "type", None)
    if raw_type is None:
        return None
    if isinstance(raw_type, str):
        key = raw_type.lower()
    elif hasattr(raw_type, "name"):
        key = str(raw_type.name).lower()
    else:
        key = str(raw_type).lower()
    return _PUBLISHABLE_KINDS.get(key)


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
    for channel in getattr(guild, "channels", ()):
        kind = _channel_kind(channel)
        if kind is None:
            continue
        if not _can_view(channel, me):
            continue

        channel_id = getattr(channel, "id", None)
        name = getattr(channel, "name", None)
        if channel_id is None or name is None:
            continue

        category = getattr(channel, "category", None)
        category_id: str | None = None
        category_name: str | None = None
        if category is not None and _can_view(category, me):
            raw_cat_id = getattr(category, "id", None)
            raw_cat_name = getattr(category, "name", None)
            if raw_cat_id is not None:
                category_id = str(raw_cat_id)
            if raw_cat_name is not None:
                category_name = str(raw_cat_name)

        records.append(
            ChannelRecord(
                channel_id=str(channel_id),
                name=str(name),
                kind=kind,
                category_id=category_id,
                category_name=category_name,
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
