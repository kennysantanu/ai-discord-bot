"""Per-channel allowlist lookup and guild channel catalog diffing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import sqlite3

from aibot.core.db import transaction
from aibot.core.logging import get_logger

logger = get_logger(__name__)


CHANNEL_ORDER_CTE_SQL = (
    "WITH channel_order_state AS ("
    "SELECT EXISTS ("
    "SELECT 1 FROM guild_channels "
    "WHERE guild_id = :guild_id "
    "AND (position IS NOT NULL OR category_position IS NOT NULL)"
    ") AS has_positions"
    ")"
)

CHANNEL_ORDER_BY_SQL = (
    "ORDER BY "
    "CASE WHEN gc.category_name IS NOT NULL THEN 1 "
    "WHEN s.has_positions THEN 0 "
    "ELSE 2 END, "
    "gc.category_position IS NULL, "
    "gc.category_position, "
    "CASE WHEN gc.category_position IS NOT NULL THEN CAST(gc.category_id AS INTEGER) END, "
    "LOWER(COALESCE(gc.category_name, '')), "
    "CASE WHEN :legacy_board AND NOT s.has_positions THEN '' "
    "ELSE COALESCE(gc.category_id, '') END, "
    "CASE WHEN s.has_positions AND gc.kind IN ('voice','stage') THEN 1 ELSE 0 END, "
    "gc.position IS NULL, "
    "gc.position, "
    "CASE WHEN gc.position IS NOT NULL THEN CAST(gc.channel_id AS INTEGER) END, "
    "LOWER(gc.name), "
    "gc.channel_id"
)


@dataclass(frozen=True)
class ChannelRecord:
    """Plain representation of a publishable guild channel."""

    channel_id: str
    name: str
    kind: str
    category_id: str | None = None
    category_name: str | None = None
    position: int | None = None
    category_position: int | None = None


def _normalize_id(value: int | str | None) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _normalize_position(value: int | None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def channel_allowed(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str | None,
    channel_id: int | str | None,
    parent_id: int | str | None = None,
) -> bool:
    """Return True only when ``guild_id`` has an allowlist row for ``channel_id`` or ``parent_id``.

    An empty allowlist denies every channel. Missing IDs, missing tables, and any
    ``sqlite3.Error`` log a warning and deny. Performs at most one read and never writes.
    """
    norm_guild = _normalize_id(guild_id)
    norm_channel = _normalize_id(channel_id)
    norm_parent = _normalize_id(parent_id)

    if norm_guild is None or norm_channel is None:
        logger.warning(
            "channel allowlist denied: missing guild_id or channel_id",
            extra={
                "reason": "missing_id",
                "guild_id": norm_guild,
                "channel_id": norm_channel,
                "parent_id": norm_parent,
            },
        )
        return False

    try:
        if norm_parent is not None and norm_parent != norm_channel:
            row = conn.execute(
                "SELECT 1 FROM channel_allowlist "
                "WHERE guild_id = ? AND channel_id IN (?, ?) "
                "LIMIT 1",
                (norm_guild, norm_channel, norm_parent),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM channel_allowlist "
                "WHERE guild_id = ? AND channel_id = ? "
                "LIMIT 1",
                (norm_guild, norm_channel),
            ).fetchone()
    except sqlite3.Error as exc:
        logger.warning(
            "channel allowlist denied: database error (%s: %s)",
            type(exc).__name__,
            exc,
            extra={
                "reason": "db_error",
                "error_type": type(exc).__name__,
                "guild_id": norm_guild,
                "channel_id": norm_channel,
                "parent_id": norm_parent,
            },
        )
        return False

    return row is not None


def sync_guild_channels(
    conn: sqlite3.Connection,
    guild_id: int | str,
    channels: Iterable[ChannelRecord],
    *,
    now: str | None = None,
) -> tuple[int, int]:
    """Diff ``channels`` against ``guild_channels`` and write only changes and deletions.

    Returns ``(upserted_count, deleted_count)``. An unchanged snapshot performs one read
    and zero writes.
    """
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ValueError("guild_id must be a non-empty int or str")

    incoming: dict[str, ChannelRecord] = {}
    for ch in channels:
        cid = _normalize_id(ch.channel_id)
        if cid is None:
            continue
        incoming[cid] = ChannelRecord(
            channel_id=cid,
            name=ch.name,
            kind=ch.kind,
            category_id=_normalize_id(ch.category_id),
            category_name=ch.category_name,
            position=_normalize_position(ch.position),
            category_position=_normalize_position(ch.category_position),
        )

    existing_rows = conn.execute(
        "SELECT channel_id, name, kind, category_id, category_name, position, category_position "
        "FROM guild_channels WHERE guild_id = ?",
        (norm_guild,),
    ).fetchall()
    existing: dict[str, tuple[str, str, str | None, str | None, int | None, int | None]] = {
        str(row["channel_id"]): (
            str(row["name"]),
            str(row["kind"]),
            str(row["category_id"]) if row["category_id"] is not None else None,
            str(row["category_name"]) if row["category_name"] is not None else None,
            int(row["position"]) if row["position"] is not None else None,
            int(row["category_position"]) if row["category_position"] is not None else None,
        )
        for row in existing_rows
    }

    to_upsert = [
        ch
        for cid, ch in incoming.items()
        if existing.get(cid)
        != (
            ch.name,
            ch.kind,
            ch.category_id,
            ch.category_name,
            ch.position,
            ch.category_position,
        )
    ]
    to_delete = [cid for cid in existing if cid not in incoming]

    if not to_upsert and not to_delete:
        return (0, 0)

    updated_at = datetime.now(timezone.utc).isoformat() if now is None else now
    with transaction(conn):
        if to_upsert:
            conn.executemany(
                "INSERT INTO guild_channels "
                "(guild_id, channel_id, name, kind, category_id, category_name, "
                "position, category_position, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, channel_id) DO UPDATE SET "
                "name = excluded.name, "
                "kind = excluded.kind, "
                "category_id = excluded.category_id, "
                "category_name = excluded.category_name, "
                "position = excluded.position, "
                "category_position = excluded.category_position, "
                "updated_at = excluded.updated_at",
                [
                    (
                        norm_guild,
                        ch.channel_id,
                        ch.name,
                        ch.kind,
                        ch.category_id,
                        ch.category_name,
                        ch.position,
                        ch.category_position,
                        updated_at,
                    )
                    for ch in to_upsert
                ],
            )
        if to_delete:
            conn.executemany(
                "DELETE FROM guild_channels WHERE guild_id = ? AND channel_id = ?",
                [(norm_guild, cid) for cid in to_delete],
            )

    return (len(to_upsert), len(to_delete))
