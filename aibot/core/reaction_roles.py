"""SQLite storage, validation, and state transitions for reaction-role boards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
import sqlite3
from typing import Any

from aibot.core.chat_emoji import normalize_ack_emoji
from aibot.core.db import transaction

MAX_TITLE_LENGTH = 256
MAX_DESCRIPTION_LENGTH = 4096
MAX_EMBED_TOTAL_LENGTH = 6000
EMBED_FOOTER_PREFIX = "Reaction Roles · "
EMBED_FIELD_VALUE_SOFT_LIMIT = 1000
MIN_BINDINGS = 1
MAX_BINDINGS = 20
MAX_CREATE_KEY_LENGTH = 64

KIND_NORMAL = 1
KIND_BURST = 2
KIND_BOTH = 3

BOARD_STATES = frozenset(
    {"posting", "syncing", "active", "paused", "deleting", "invalid", "error"}
)
MEMBERS_INTENT_STATUSES = frozenset({"enabled", "off", "dropped"})

CATALOG_STALE_SECONDS = 180.0
HEARTBEAT_STALE_SECONDS = 90.0

ALLOWED_ROLE_PERMISSION_NAMES: tuple[str, ...] = (
    # Channel access and messaging
    "view_channel",
    "read_message_history",
    "send_messages",
    "send_messages_in_threads",
    "embed_links",
    "attach_files",
    "add_reactions",
    "use_external_emojis",
    "use_external_stickers",
    "use_application_commands",
    "send_polls",
    # Member and voice participation
    "change_nickname",
    "connect",
    "speak",
    "stream",
    "use_voice_activation",
)
ALLOWED_ROLE_PERMISSION_SET: frozenset[str] = frozenset(ALLOWED_ROLE_PERMISSION_NAMES)

_CUSTOM_EMOJI_RE = re.compile(r"^([A-Za-z0-9_]{2,32}):([1-9][0-9]{0,19})$")
_CREATE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SNOWFLAKE_RE = re.compile(r"^[1-9][0-9]{0,19}$")

_UNSET: Any = object()


class ReactionRoleError(ValueError):
    """Base error for reaction-role storage and validation failures."""


class ReactionRoleValidationError(ReactionRoleError):
    """Raised when board or binding inputs fail validation."""

    def __init__(self, message: str, *, field_errors: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.field_errors: dict[str, str] = dict(field_errors or {})


class ReactionRoleNotFoundError(ReactionRoleError):
    """Raised when a board does not exist or belongs to another guild."""


class ReactionRoleConflictError(ReactionRoleError):
    """Raised on stale revision or conflicting board mutation."""


class ReactionRoleCatalogUnavailableError(ReactionRoleError):
    """Raised when a catalog-backed write is attempted without a fresh guild catalog."""


@dataclass(frozen=True)
class BindingInput:
    """Raw ordered emoji-to-role binding submitted by the panel or service caller."""

    position: int
    emoji_input: str
    role_id: str


@dataclass(frozen=True)
class StagedBinding:
    """Validated binding stored in a revision-tagged staged payload."""

    position: int
    emoji_key: str
    emoji_value: str
    role_id: str


@dataclass(frozen=True)
class StagedEdit:
    """Revision-tagged desired board configuration awaiting bot application."""

    revision: int
    title: str
    description: str
    bindings: tuple[StagedBinding, ...]


@dataclass(frozen=True)
class BoardRecord:
    """Persisted reaction-role board row."""

    id: int
    guild_id: str
    channel_id: str
    message_id: str | None
    title: str
    description: str
    enabled: bool
    revision: int
    applied_revision: int
    staged_edit: StagedEdit | None
    delete_requested: bool
    state: str
    warning_code: str | None
    warning_detail: str | None
    create_key: str
    post_history_after: str | None
    post_nonce: str | None
    post_attempt_state: str | None
    retry_request_id: int
    retry_acked_id: int
    obsolete_seeds: tuple[str, ...]
    needs_seed_repair: bool
    needs_catchup: bool
    catchup_revision: int
    created_at: str
    updated_at: str

    @property
    def has_pending_edit(self) -> bool:
        return (
            self.staged_edit is not None
            and self.staged_edit.revision > self.applied_revision
        )

    @property
    def has_pending_retry(self) -> bool:
        return self.retry_request_id > self.retry_acked_id


@dataclass(frozen=True)
class BindingRecord:
    """Applied reaction-role binding row."""

    id: int
    board_id: int
    position: int
    emoji_key: str
    emoji_value: str
    role_id: str
    require_fresh_add: bool
    warning_code: str | None
    warning_detail: str | None
    updated_at: str


@dataclass(frozen=True)
class MemberRoleRecord:
    """Persisted ownership and pending write state for one (member, role)."""

    guild_id: str
    member_id: str
    role_id: str
    ownership: str
    confirmed: bool
    joined_at: str | None
    pending_action: str | None
    pending_joined_at: str | None
    updated_at: str


@dataclass(frozen=True)
class SourceRecord:
    """Persisted reaction source linking a member to a binding."""

    binding_id: int
    member_id: str
    role_id: str
    kinds: int
    created_at: str
    last_seen_at: str


@dataclass(frozen=True)
class GuildRoleRecord:
    """Catalog snapshot of a guild role and its computed eligibility."""

    role_id: str
    name: str
    color: int
    position: int
    eligible: bool
    eligibility_reason: str | None = None
    unlocked_channels: tuple[dict[str, str], ...] = ()
    updated_at: str | None = None


@dataclass(frozen=True)
class GuildEmojiRecord:
    """Catalog snapshot of a guild custom emoji."""

    emoji_id: str
    name: str
    animated: bool = False
    available: bool = True
    usable: bool = True
    updated_at: str | None = None


@dataclass(frozen=True)
class CatalogStatus:
    """Current guild catalog freshness and Members intent status."""

    guild_id: str | None
    ready: bool
    fresh: bool
    updated_at: str | None
    members_intent_status: str
    gateway_connected: bool
    bot_online: bool


def _utc_iso(now: datetime | str | None = None) -> str:
    if isinstance(now, str):
        return now
    dt = datetime.now(timezone.utc) if now is None else now
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="microseconds")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _normalize_id(value: int | str | None) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text or not _SNOWFLAKE_RE.fullmatch(text):
        return None
    if int(text) > (1 << 64) - 1:
        return None
    return text


def parse_binding_emoji(raw: str) -> tuple[str, str]:
    """Validate an emoji input and return ``(emoji_key, emoji_value)``.

    Unicode emoji keep their validated display sequence as ``emoji_value`` and strip
    ``U+FE0F`` for ``emoji_key`` (``unicode:<stripped>``). Custom emoji normalize to
    ``name:id`` and match on ``custom:<id>``.
    """
    normalized = normalize_ack_emoji(raw)
    custom = _CUSTOM_EMOJI_RE.fullmatch(normalized)
    if custom is not None:
        return (f"custom:{custom.group(2)}", normalized)
    stripped = normalized.replace("\ufe0f", "")
    return (f"unicode:{stripped}", normalized)


def emoji_key_from_discord(
    name: str | None,
    emoji_id: int | str | None = None,
) -> str | None:
    """Compute a normalized match key from a Discord PartialEmoji or Emoji."""
    if emoji_id is not None:
        norm = _normalize_id(emoji_id)
        if norm is not None:
            return f"custom:{norm}"
    if name:
        cleaned = str(name).strip()
        if cleaned:
            stripped = cleaned.replace("\ufe0f", "")
            return f"unicode:{stripped}"
    return None


def parse_custom_emoji_value(emoji_value: str) -> tuple[str, str] | None:
    """Return ``(name, id)`` if ``emoji_value`` is a ``name:id`` custom emoji."""
    match = _CUSTOM_EMOJI_RE.fullmatch(emoji_value)
    if match is None:
        return None
    return (match.group(1), match.group(2))


def _serialize_staged_edit(staged: StagedEdit) -> str:
    payload = {
        "revision": int(staged.revision),
        "title": staged.title,
        "description": staged.description,
        "bindings": [
            {
                "position": int(b.position),
                "emoji_key": b.emoji_key,
                "emoji_value": b.emoji_value,
                "role_id": b.role_id,
            }
            for b in staged.bindings
        ],
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _deserialize_staged_edit(raw: str | None) -> StagedEdit | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    raw_bindings = data.get("bindings", ())
    bindings = tuple(
        StagedBinding(
            position=int(item["position"]),
            emoji_key=str(item["emoji_key"]),
            emoji_value=str(item["emoji_value"]),
            role_id=str(item["role_id"]),
        )
        for item in raw_bindings
        if isinstance(item, dict)
    )
    return StagedEdit(
        revision=int(data["revision"]),
        title=str(data["title"]),
        description=str(data["description"]),
        bindings=bindings,
    )


def _deserialize_string_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    if not isinstance(data, list):
        return ()
    return tuple(str(item) for item in data if isinstance(item, str) and item)


def _row_to_board(row: sqlite3.Row) -> BoardRecord:
    return BoardRecord(
        id=int(row["id"]),
        guild_id=str(row["guild_id"]),
        channel_id=str(row["channel_id"]),
        message_id=str(row["message_id"]) if row["message_id"] is not None else None,
        title=str(row["title"]),
        description=str(row["description"]),
        enabled=bool(row["enabled"]),
        revision=int(row["revision"]),
        applied_revision=int(row["applied_revision"]),
        staged_edit=_deserialize_staged_edit(row["staged_edit_json"]),
        delete_requested=bool(row["delete_requested"]),
        state=str(row["state"]),
        warning_code=str(row["warning_code"]) if row["warning_code"] is not None else None,
        warning_detail=(
            str(row["warning_detail"]) if row["warning_detail"] is not None else None
        ),
        create_key=str(row["create_key"]),
        post_history_after=(
            str(row["post_history_after"]) if row["post_history_after"] is not None else None
        ),
        post_nonce=str(row["post_nonce"]) if row["post_nonce"] is not None else None,
        post_attempt_state=(
            str(row["post_attempt_state"]) if row["post_attempt_state"] is not None else None
        ),
        retry_request_id=int(row["retry_request_id"]),
        retry_acked_id=int(row["retry_acked_id"]),
        obsolete_seeds=_deserialize_string_list(row["obsolete_seeds_json"]),
        needs_seed_repair=bool(row["needs_seed_repair"]),
        needs_catchup=bool(row["needs_catchup"]),
        catchup_revision=int(row["catchup_revision"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_binding(row: sqlite3.Row) -> BindingRecord:
    return BindingRecord(
        id=int(row["id"]),
        board_id=int(row["board_id"]),
        position=int(row["position"]),
        emoji_key=str(row["emoji_key"]),
        emoji_value=str(row["emoji_value"]),
        role_id=str(row["role_id"]),
        require_fresh_add=bool(row["require_fresh_add"]),
        warning_code=str(row["warning_code"]) if row["warning_code"] is not None else None,
        warning_detail=(
            str(row["warning_detail"]) if row["warning_detail"] is not None else None
        ),
        updated_at=str(row["updated_at"]),
    )


def _row_to_member_role(row: sqlite3.Row) -> MemberRoleRecord:
    return MemberRoleRecord(
        guild_id=str(row["guild_id"]),
        member_id=str(row["member_id"]),
        role_id=str(row["role_id"]),
        ownership=str(row["ownership"]),
        confirmed=bool(row["confirmed"]),
        joined_at=str(row["joined_at"]) if row["joined_at"] is not None else None,
        pending_action=(
            str(row["pending_action"]) if row["pending_action"] is not None else None
        ),
        pending_joined_at=(
            str(row["pending_joined_at"]) if row["pending_joined_at"] is not None else None
        ),
        updated_at=str(row["updated_at"]),
    )


def _row_to_source(row: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        binding_id=int(row["binding_id"]),
        member_id=str(row["member_id"]),
        role_id=str(row["role_id"]),
        kinds=int(row["kinds"]),
        created_at=str(row["created_at"]),
        last_seen_at=str(row["last_seen_at"]),
    )


def _write_audit(
    conn: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    target: str,
    change: dict[str, Any],
    at: str,
) -> None:
    clean_actor = actor.strip()
    if not clean_actor:
        raise ReactionRoleValidationError("actor must not be empty")
    conn.execute(
        "INSERT INTO audit_log (at, actor, action, target, change_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (at, clean_actor, action, target, json.dumps(change, sort_keys=True)),
    )


# ---------------------------------------------------------------------------
# Catalog and status helpers
# ---------------------------------------------------------------------------


def get_catalog_status(
    conn: sqlite3.Connection,
    *,
    now: datetime | None = None,
) -> CatalogStatus:
    """Return catalog readiness, freshness, and Members intent status from ``bot_status``."""
    row = conn.execute(
        "SELECT started_at, last_beat_at, guild_id, gateway_connected, "
        "reaction_roles_catalog_updated_at, reaction_roles_catalog_ready, "
        "members_intent_status "
        "FROM bot_status WHERE id = 1"
    ).fetchone()
    if row is None:
        return CatalogStatus(
            guild_id=None,
            ready=False,
            fresh=False,
            updated_at=None,
            members_intent_status="off",
            gateway_connected=False,
            bot_online=False,
        )

    now_dt = datetime.now(timezone.utc) if now is None else now
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_dt.astimezone(timezone.utc)

    guild_id = str(row["guild_id"]).strip() if row["guild_id"] is not None else None
    guild_id = guild_id or None
    gateway_connected = bool(row["gateway_connected"])
    started_dt = _parse_iso_utc(row["started_at"])
    beat_dt = _parse_iso_utc(row["last_beat_at"])
    catalog_dt = _parse_iso_utc(row["reaction_roles_catalog_updated_at"])
    ready = bool(row["reaction_roles_catalog_ready"])
    members_status = str(row["members_intent_status"] or "off")

    beat_fresh = (
        beat_dt is not None
        and (now_dt - beat_dt).total_seconds() <= HEARTBEAT_STALE_SECONDS
    )
    bot_online = gateway_connected and beat_fresh

    catalog_after_start = (
        catalog_dt is not None
        and (started_dt is None or catalog_dt >= started_dt)
    )
    catalog_recent = (
        catalog_dt is not None
        and (now_dt - catalog_dt).total_seconds() <= CATALOG_STALE_SECONDS
    )
    fresh = bool(
        guild_id is not None
        and bot_online
        and ready
        and catalog_after_start
        and catalog_recent
    )

    return CatalogStatus(
        guild_id=guild_id,
        ready=ready,
        fresh=fresh,
        updated_at=(
            str(row["reaction_roles_catalog_updated_at"])
            if row["reaction_roles_catalog_updated_at"] is not None
            else None
        ),
        members_intent_status=members_status,
        gateway_connected=gateway_connected,
        bot_online=bot_online,
    )


def record_members_intent_status(
    conn: sqlite3.Connection,
    *,
    status: str,
    guild_id: int | str | None = None,
    started_at: str | None = None,
    version: str = "0.0.0",
) -> None:
    """Persist the bot's actual Members intent status into ``bot_status`` row 1."""
    if status not in MEMBERS_INTENT_STATUSES:
        raise ValueError(f"invalid members_intent_status: {status!r}")
    guild_str = str(guild_id) if guild_id is not None else None
    start_ts = _utc_iso(started_at)
    with transaction(conn):
        conn.execute(
            "INSERT INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, "
            "gateway_connected, last_reconcile_at, reaction_roles_catalog_updated_at, "
            "reaction_roles_catalog_ready, members_intent_status) "
            "VALUES (1, ?, NULL, ?, 0, ?, 0, NULL, NULL, 0, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "members_intent_status = excluded.members_intent_status, "
            "guild_id = COALESCE(excluded.guild_id, bot_status.guild_id)",
            (start_ts, guild_str, version, status),
        )


def set_catalog_readiness(
    conn: sqlite3.Connection,
    *,
    ready: bool,
    guild_id: int | str | None = None,
    members_intent_status: str | None = None,
    started_at: str | None = None,
    version: str = "0.0.0",
    now: datetime | str | None = None,
) -> None:
    """Update catalog readiness flag (e.g. invalidate on disconnect)."""
    guild_str = str(guild_id) if guild_id is not None else None
    start_ts = _utc_iso(started_at)
    ts = _utc_iso(now)
    ready_int = 1 if ready else 0
    with transaction(conn):
        if members_intent_status is not None:
            if members_intent_status not in MEMBERS_INTENT_STATUSES:
                raise ValueError(f"invalid members_intent_status: {members_intent_status!r}")
            conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, command_count, version, "
                "gateway_connected, reaction_roles_catalog_updated_at, "
                "reaction_roles_catalog_ready, members_intent_status) "
                "VALUES (1, ?, NULL, ?, 0, ?, 0, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "reaction_roles_catalog_ready = excluded.reaction_roles_catalog_ready, "
                "reaction_roles_catalog_updated_at = CASE "
                "  WHEN excluded.reaction_roles_catalog_ready = 1 "
                "  THEN excluded.reaction_roles_catalog_updated_at "
                "  ELSE bot_status.reaction_roles_catalog_updated_at END, "
                "members_intent_status = excluded.members_intent_status, "
                "guild_id = COALESCE(excluded.guild_id, bot_status.guild_id)",
                (start_ts, guild_str, version, ts if ready else None, ready_int, members_intent_status),
            )
        else:
            conn.execute(
                "UPDATE bot_status SET "
                "reaction_roles_catalog_ready = ?, "
                "reaction_roles_catalog_updated_at = CASE "
                "  WHEN ? = 1 THEN ? ELSE reaction_roles_catalog_updated_at END "
                "WHERE id = 1",
                (ready_int, ready_int, ts),
            )


def sync_guild_roles_and_emojis(
    conn: sqlite3.Connection,
    guild_id: int | str,
    roles: Iterable[GuildRoleRecord],
    emojis: Iterable[GuildEmojiRecord],
    *,
    members_intent_status: str = "off",
    ready: bool = True,
    started_at: str | None = None,
    version: str = "0.0.0",
    now: datetime | str | None = None,
) -> tuple[int, int, int, int]:
    """Atomically sync guild role and emoji snapshots and commit catalog freshness."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ValueError("guild_id must be a valid Discord snowflake")
    if members_intent_status not in MEMBERS_INTENT_STATUSES:
        raise ValueError(f"invalid members_intent_status: {members_intent_status!r}")

    ts = _utc_iso(now)
    start_ts = _utc_iso(started_at) if started_at is not None else ts

    incoming_roles: dict[str, tuple[str, int, int, int, str | None, str]] = {}
    for role in roles:
        rid = _normalize_id(role.role_id)
        if rid is None:
            continue
        unlocked_json = json.dumps(list(role.unlocked_channels), separators=(",", ":"), sort_keys=True)
        incoming_roles[rid] = (
            str(role.name),
            int(role.color),
            int(role.position),
            1 if role.eligible else 0,
            str(role.eligibility_reason) if role.eligibility_reason is not None else None,
            unlocked_json,
        )

    incoming_emojis: dict[str, tuple[str, int, int, int]] = {}
    for emoji in emojis:
        eid = _normalize_id(emoji.emoji_id)
        if eid is None:
            continue
        incoming_emojis[eid] = (
            str(emoji.name),
            1 if emoji.animated else 0,
            1 if emoji.available else 0,
            1 if emoji.usable else 0,
        )

    with transaction(conn):
        existing_roles = {
            str(r["role_id"]): (
                str(r["name"]),
                int(r["color"]),
                int(r["position"]),
                int(r["eligible"]),
                str(r["eligibility_reason"]) if r["eligibility_reason"] is not None else None,
                str(r["unlocked_channels_json"]),
            )
            for r in conn.execute(
                "SELECT role_id, name, color, position, eligible, eligibility_reason, "
                "unlocked_channels_json FROM guild_roles WHERE guild_id = ?",
                (norm_guild,),
            ).fetchall()
        }
        roles_upsert = [
            (norm_guild, rid, *vals, ts)
            for rid, vals in incoming_roles.items()
            if existing_roles.get(rid) != vals
        ]
        roles_delete = [
            (norm_guild, rid) for rid in existing_roles if rid not in incoming_roles
        ]
        if roles_upsert:
            conn.executemany(
                "INSERT INTO guild_roles "
                "(guild_id, role_id, name, color, position, eligible, eligibility_reason, "
                "unlocked_channels_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, role_id) DO UPDATE SET "
                "name = excluded.name, "
                "color = excluded.color, "
                "position = excluded.position, "
                "eligible = excluded.eligible, "
                "eligibility_reason = excluded.eligibility_reason, "
                "unlocked_channels_json = excluded.unlocked_channels_json, "
                "updated_at = excluded.updated_at",
                roles_upsert,
            )
        if roles_delete:
            conn.executemany(
                "DELETE FROM guild_roles WHERE guild_id = ? AND role_id = ?",
                roles_delete,
            )

        existing_emojis = {
            str(r["emoji_id"]): (
                str(r["name"]),
                int(r["animated"]),
                int(r["available"]),
                int(r["usable"]),
            )
            for r in conn.execute(
                "SELECT emoji_id, name, animated, available, usable "
                "FROM guild_emojis WHERE guild_id = ?",
                (norm_guild,),
            ).fetchall()
        }
        emojis_upsert = [
            (norm_guild, eid, *vals, ts)
            for eid, vals in incoming_emojis.items()
            if existing_emojis.get(eid) != vals
        ]
        emojis_delete = [
            (norm_guild, eid) for eid in existing_emojis if eid not in incoming_emojis
        ]
        if emojis_upsert:
            conn.executemany(
                "INSERT INTO guild_emojis "
                "(guild_id, emoji_id, name, animated, available, usable, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, emoji_id) DO UPDATE SET "
                "name = excluded.name, "
                "animated = excluded.animated, "
                "available = excluded.available, "
                "usable = excluded.usable, "
                "updated_at = excluded.updated_at",
                emojis_upsert,
            )
        if emojis_delete:
            conn.executemany(
                "DELETE FROM guild_emojis WHERE guild_id = ? AND emoji_id = ?",
                emojis_delete,
            )

        ready_int = 1 if ready else 0
        conn.execute(
            "INSERT INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, "
            "gateway_connected, reaction_roles_catalog_updated_at, "
            "reaction_roles_catalog_ready, members_intent_status) "
            "VALUES (1, ?, ?, ?, 0, ?, 1, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "guild_id = excluded.guild_id, "
            "reaction_roles_catalog_updated_at = excluded.reaction_roles_catalog_updated_at, "
            "reaction_roles_catalog_ready = excluded.reaction_roles_catalog_ready, "
            "members_intent_status = excluded.members_intent_status",
            (start_ts, ts, norm_guild, version, ts, ready_int, members_intent_status),
        )

    return (len(roles_upsert), len(roles_delete), len(emojis_upsert), len(emojis_delete))


def sync_guild_emojis_only(
    conn: sqlite3.Connection,
    guild_id: int | str,
    emojis: Iterable[GuildEmojiRecord],
    *,
    now: datetime | str | None = None,
) -> tuple[int, int]:
    """Sync custom emoji catalog for ``guild_id`` on ``on_guild_emojis_update``."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ValueError("guild_id must be a valid Discord snowflake")

    ts = _utc_iso(now)
    incoming: dict[str, tuple[str, int, int, int]] = {}
    for emoji in emojis:
        eid = _normalize_id(emoji.emoji_id)
        if eid is None:
            continue
        incoming[eid] = (
            str(emoji.name),
            1 if emoji.animated else 0,
            1 if emoji.available else 0,
            1 if emoji.usable else 0,
        )

    with transaction(conn):
        existing = {
            str(r["emoji_id"]): (
                str(r["name"]),
                int(r["animated"]),
                int(r["available"]),
                int(r["usable"]),
            )
            for r in conn.execute(
                "SELECT emoji_id, name, animated, available, usable "
                "FROM guild_emojis WHERE guild_id = ?",
                (norm_guild,),
            ).fetchall()
        }
        upserts = [
            (norm_guild, eid, *vals, ts)
            for eid, vals in incoming.items()
            if existing.get(eid) != vals
        ]
        deletes = [(norm_guild, eid) for eid in existing if eid not in incoming]
        if upserts:
            conn.executemany(
                "INSERT INTO guild_emojis "
                "(guild_id, emoji_id, name, animated, available, usable, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, emoji_id) DO UPDATE SET "
                "name = excluded.name, "
                "animated = excluded.animated, "
                "available = excluded.available, "
                "usable = excluded.usable, "
                "updated_at = excluded.updated_at",
                upserts,
            )
        if deletes:
            conn.executemany(
                "DELETE FROM guild_emojis WHERE guild_id = ? AND emoji_id = ?",
                deletes,
            )
        conn.execute(
            "UPDATE bot_status SET reaction_roles_catalog_updated_at = ? "
            "WHERE id = 1 AND reaction_roles_catalog_ready = 1",
            (ts,),
        )
    return (len(upserts), len(deletes))


def list_guild_roles(conn: sqlite3.Connection, guild_id: int | str) -> list[GuildRoleRecord]:
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        return []
    rows = conn.execute(
        "SELECT role_id, name, color, position, eligible, eligibility_reason, "
        "unlocked_channels_json, updated_at "
        "FROM guild_roles WHERE guild_id = ? "
        "ORDER BY position DESC, LOWER(name), role_id",
        (norm_guild,),
    ).fetchall()
    result: list[GuildRoleRecord] = []
    for row in rows:
        try:
            raw_unlocked = json.loads(row["unlocked_channels_json"] or "[]")
        except (TypeError, ValueError):
            raw_unlocked = []
        unlocked = tuple(
            {"id": str(item["id"]), "name": str(item["name"])}
            for item in raw_unlocked
            if isinstance(item, dict) and "id" in item and "name" in item
        )
        result.append(
            GuildRoleRecord(
                role_id=str(row["role_id"]),
                name=str(row["name"]),
                color=int(row["color"]),
                position=int(row["position"]),
                eligible=bool(row["eligible"]),
                eligibility_reason=(
                    str(row["eligibility_reason"])
                    if row["eligibility_reason"] is not None
                    else None
                ),
                unlocked_channels=unlocked,
                updated_at=str(row["updated_at"]),
            )
        )
    return result


def list_guild_emojis(conn: sqlite3.Connection, guild_id: int | str) -> list[GuildEmojiRecord]:
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        return []
    rows = conn.execute(
        "SELECT emoji_id, name, animated, available, usable, updated_at "
        "FROM guild_emojis WHERE guild_id = ? "
        "ORDER BY LOWER(name), emoji_id",
        (norm_guild,),
    ).fetchall()
    return [
        GuildEmojiRecord(
            emoji_id=str(row["emoji_id"]),
            name=str(row["name"]),
            animated=bool(row["animated"]),
            available=bool(row["available"]),
            usable=bool(row["usable"]),
            updated_at=str(row["updated_at"]),
        )
        for row in rows
    ]


def list_board_channels(conn: sqlite3.Connection, guild_id: int | str) -> list[dict[str, Any]]:
    """Return text and announcement channels from ``guild_channels`` for board creation."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        return []
    rows = conn.execute(
        "SELECT channel_id, name, kind, category_id, category_name "
        "FROM guild_channels "
        "WHERE guild_id = ? AND kind IN ('text', 'announcement') "
        "ORDER BY "
        "CASE WHEN category_name IS NULL THEN 1 ELSE 0 END, "
        "LOWER(COALESCE(category_name, '')), "
        "LOWER(name), channel_id",
        (norm_guild,),
    ).fetchall()
    return [
        {
            "channel_id": str(row["channel_id"]),
            "name": str(row["name"]),
            "kind": str(row["kind"]),
            "category_id": str(row["category_id"]) if row["category_id"] is not None else None,
            "category_name": (
                str(row["category_name"]) if row["category_name"] is not None else None
            ),
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Board & binding queries
# ---------------------------------------------------------------------------


def get_board(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    guild_id: int | str | None = None,
) -> BoardRecord | None:
    if guild_id is not None:
        norm_guild = _normalize_id(guild_id)
        if norm_guild is None:
            return None
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (int(board_id),),
        ).fetchone()
    return _row_to_board(row) if row is not None else None


def get_board_by_message(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    channel_id: int | str,
    message_id: int | str,
) -> BoardRecord | None:
    norm_guild = _normalize_id(guild_id)
    norm_channel = _normalize_id(channel_id)
    norm_message = _normalize_id(message_id)
    if norm_guild is None or norm_channel is None or norm_message is None:
        return None
    row = conn.execute(
        "SELECT * FROM reaction_role_boards "
        "WHERE guild_id = ? AND channel_id = ? AND message_id = ?",
        (norm_guild, norm_channel, norm_message),
    ).fetchone()
    return _row_to_board(row) if row is not None else None


def list_boards(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str | None = None,
) -> list[BoardRecord]:
    if guild_id is not None:
        norm_guild = _normalize_id(guild_id)
        if norm_guild is None:
            return []
        rows = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE guild_id = ? ORDER BY id ASC",
            (norm_guild,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM reaction_role_boards ORDER BY id ASC"
        ).fetchall()
    return [_row_to_board(row) for row in rows]


def list_bindings(conn: sqlite3.Connection, board_id: int) -> list[BindingRecord]:
    rows = conn.execute(
        "SELECT * FROM reaction_role_bindings WHERE board_id = ? ORDER BY position ASC, id ASC",
        (int(board_id),),
    ).fetchall()
    return [_row_to_binding(row) for row in rows]


def get_binding_by_emoji_key(
    conn: sqlite3.Connection,
    board_id: int,
    emoji_key: str,
) -> BindingRecord | None:
    row = conn.execute(
        "SELECT * FROM reaction_role_bindings WHERE board_id = ? AND emoji_key = ?",
        (int(board_id), emoji_key),
    ).fetchone()
    return _row_to_binding(row) if row is not None else None


# ---------------------------------------------------------------------------
# Validation & panel-side mutations
# ---------------------------------------------------------------------------


def build_board_embed_fields(
    bindings: Sequence[StagedBinding],
    *,
    emoji_displays: Mapping[str, str] | None = None,
    animated_emoji_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Build Discord embed fields for ordered board bindings."""
    animated_set = {str(eid) for eid in animated_emoji_ids}
    lines: list[str] = []
    for item in sorted(bindings, key=lambda b: b.position):
        if emoji_displays is not None and item.emoji_value in emoji_displays:
            display = emoji_displays[item.emoji_value]
        else:
            parsed = parse_custom_emoji_value(item.emoji_value)
            if parsed is None:
                display = item.emoji_value
            else:
                name, eid = parsed
                prefix = "a" if eid in animated_set else ""
                display = f"<{prefix}:{name}:{eid}>"
        lines.append(f"{display} — <@&{item.role_id}>")

    fields: list[dict[str, Any]] = []
    chunk: list[str] = []
    chunk_len = 0
    for line in lines:
        add_len = len(line) + (1 if chunk else 0)
        if chunk and chunk_len + add_len > EMBED_FIELD_VALUE_SOFT_LIMIT:
            fields.append(
                {
                    "name": "Roles" if not fields else "\u200b",
                    "value": "\n".join(chunk),
                    "inline": False,
                }
            )
            chunk = [line]
            chunk_len = len(line)
        else:
            chunk.append(line)
            chunk_len += add_len
    if chunk:
        fields.append(
            {
                "name": "Roles" if not fields else "\u200b",
                "value": "\n".join(chunk),
                "inline": False,
            }
        )
    return fields


def compute_board_embed_length(
    *,
    title: str,
    description: str,
    bindings: Sequence[StagedBinding],
    create_key: str,
    emoji_displays: Mapping[str, str] | None = None,
    animated_emoji_ids: Iterable[str] = (),
) -> int:
    """Compute the exact Discord total embed character count for a board payload."""
    fields = build_board_embed_fields(
        bindings,
        emoji_displays=emoji_displays,
        animated_emoji_ids=animated_emoji_ids,
    )
    fields_len = sum(len(f["name"]) + len(f["value"]) for f in fields)
    footer_len = len(EMBED_FOOTER_PREFIX) + len(create_key)
    return len(title) + len(description) + fields_len + footer_len


def _validate_board_payload(
    conn: sqlite3.Connection,
    guild_id: str,
    *,
    channel_id: str | None,
    title: str,
    description: str,
    bindings: Sequence[BindingInput],
    create_key: str,
    validate_channel: bool,
    require_fresh_catalog: bool,
    now: datetime | None = None,
) -> tuple[str, str, tuple[StagedBinding, ...]]:
    if require_fresh_catalog:
        status = get_catalog_status(conn, now=now)
        if not status.fresh or status.guild_id != guild_id:
            raise ReactionRoleCatalogUnavailableError(
                "The bot catalog is unavailable or stale. Wait for the bot to connect and sync."
            )

    field_errors: dict[str, str] = {}

    clean_title = title.strip() if isinstance(title, str) else ""
    if not clean_title:
        field_errors["title"] = "Title is required."
    elif len(clean_title) > MAX_TITLE_LENGTH:
        field_errors["title"] = f"Title must be at most {MAX_TITLE_LENGTH} characters."

    clean_description = description.strip() if isinstance(description, str) else ""
    if not clean_description:
        field_errors["description"] = "Description is required."
    elif len(clean_description) > MAX_DESCRIPTION_LENGTH:
        field_errors["description"] = (
            f"Description must be at most {MAX_DESCRIPTION_LENGTH} characters."
        )

    if validate_channel:
        norm_channel = _normalize_id(channel_id)
        if norm_channel is None:
            field_errors["channel_id"] = "Select a valid text or announcement channel."
        else:
            ch_row = conn.execute(
                "SELECT kind FROM guild_channels WHERE guild_id = ? AND channel_id = ?",
                (guild_id, norm_channel),
            ).fetchone()
            if ch_row is None or str(ch_row["kind"]) not in ("text", "announcement"):
                field_errors["channel_id"] = (
                    "Channel is not an available text or announcement channel in this server."
                )

    binding_list = list(bindings)
    if len(binding_list) < MIN_BINDINGS:
        field_errors["bindings"] = f"Add at least {MIN_BINDINGS} reaction-to-role binding."
    elif len(binding_list) > MAX_BINDINGS:
        field_errors["bindings"] = f"At most {MAX_BINDINGS} bindings are allowed per board."

    roles_by_id = {r.role_id: r for r in list_guild_roles(conn, guild_id)}
    emojis_by_id = {e.emoji_id: e for e in list_guild_emojis(conn, guild_id)}

    seen_positions: set[int] = set()
    seen_keys: dict[str, int] = {}
    validated: list[StagedBinding] = []

    for idx, item in enumerate(binding_list):
        pos = item.position
        if not isinstance(pos, int) or isinstance(pos, bool) or not 0 <= pos < MAX_BINDINGS:
            field_errors[f"bindings.{idx}.position"] = (
                f"Binding position must be an integer between 0 and {MAX_BINDINGS - 1}."
            )
            continue
        if pos in seen_positions:
            field_errors[f"bindings.{idx}.position"] = "Binding positions must be distinct."
            continue
        seen_positions.add(pos)

        raw_emoji = item.emoji_input.strip() if isinstance(item.emoji_input, str) else ""
        if not raw_emoji:
            field_errors[f"bindings.{idx}.emoji"] = "Enter a Unicode or custom server emoji."
            emoji_key = ""
            emoji_value = ""
        else:
            try:
                emoji_key, emoji_value = parse_binding_emoji(raw_emoji)
            except ValueError as exc:
                field_errors[f"bindings.{idx}.emoji"] = str(exc)
                emoji_key = ""
                emoji_value = ""

        if emoji_key:
            if emoji_key in seen_keys:
                field_errors[f"bindings.{idx}.emoji"] = (
                    "Duplicate emoji. Each binding on a board must use a distinct emoji."
                )
            else:
                seen_keys[emoji_key] = idx

            if emoji_key.startswith("custom:"):
                custom_id = emoji_key.split(":", 1)[1]
                cat_emoji = emojis_by_id.get(custom_id)
                if cat_emoji is None:
                    field_errors[f"bindings.{idx}.emoji"] = (
                        "Custom emoji is not in this server's catalog."
                    )
                elif not cat_emoji.available or not cat_emoji.usable:
                    field_errors[f"bindings.{idx}.emoji"] = (
                        "Custom emoji is currently unavailable or restricted."
                    )
                else:
                    emoji_value = f"{cat_emoji.name}:{cat_emoji.emoji_id}"

        norm_role = _normalize_id(item.role_id)
        if norm_role is None:
            field_errors[f"bindings.{idx}.role_id"] = "Select a role."
        else:
            cat_role = roles_by_id.get(norm_role)
            if cat_role is None:
                field_errors[f"bindings.{idx}.role_id"] = (
                    "Role was not found in this server's catalog."
                )
            elif not cat_role.eligible:
                reason = cat_role.eligibility_reason or "Role is not eligible for self-assignment."
                field_errors[f"bindings.{idx}.role_id"] = reason

        if emoji_key and norm_role is not None:
            validated.append(
                StagedBinding(
                    position=pos,
                    emoji_key=emoji_key,
                    emoji_value=emoji_value,
                    role_id=norm_role,
                )
            )

    if binding_list and seen_positions != set(range(len(binding_list))):
        field_errors.setdefault(
            "bindings",
            "Binding positions must be distinct and contiguous starting at 0.",
        )

    if not field_errors:
        animated_ids = {eid for eid, e in emojis_by_id.items() if e.animated}
        embed_total = compute_board_embed_length(
            title=clean_title,
            description=clean_description,
            bindings=validated,
            create_key=create_key,
            animated_emoji_ids=animated_ids,
        )
        if embed_total > MAX_EMBED_TOTAL_LENGTH:
            field_errors["description"] = (
                f"Total embed length ({embed_total} characters) exceeds Discord's "
                f"{MAX_EMBED_TOTAL_LENGTH}-character limit. Shorten the title or description."
            )

    if field_errors:
        first_msg = next(iter(field_errors.values()))
        raise ReactionRoleValidationError(first_msg, field_errors=field_errors)

    validated.sort(key=lambda b: b.position)
    return (clean_title, clean_description, tuple(validated))


def create_board(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    channel_id: int | str,
    title: str,
    description: str,
    bindings: Sequence[BindingInput],
    create_key: str,
    actor: str,
    require_fresh_catalog: bool = True,
    now: datetime | None = None,
) -> tuple[BoardRecord, bool]:
    """Create a reaction-role board with deduplication by ``create_key`` and atomic audit."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleValidationError("Configured guild_id is required.")
    clean_key = create_key.strip() if isinstance(create_key, str) else ""
    if not _CREATE_KEY_RE.fullmatch(clean_key):
        raise ReactionRoleValidationError(
            "Invalid create key.",
            field_errors={"create_key": "Invalid create key."},
        )

    ts = _utc_iso(now)
    with transaction(conn):
        existing_row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE create_key = ?",
            (clean_key,),
        ).fetchone()
        if existing_row is not None:
            if str(existing_row["guild_id"]) != norm_guild:
                raise ReactionRoleConflictError("Create key already used by another guild.")
            return (_row_to_board(existing_row), True)

        clean_title, clean_desc, staged_bindings = _validate_board_payload(
            conn,
            norm_guild,
            channel_id=str(channel_id),
            title=title,
            description=description,
            bindings=bindings,
            create_key=clean_key,
            validate_channel=True,
            require_fresh_catalog=require_fresh_catalog,
            now=now,
        )
        norm_channel = _normalize_id(channel_id)
        assert norm_channel is not None

        staged = StagedEdit(
            revision=1,
            title=clean_title,
            description=clean_desc,
            bindings=staged_bindings,
        )
        cursor = conn.execute(
            "INSERT INTO reaction_role_boards "
            "(guild_id, channel_id, message_id, title, description, enabled, "
            "revision, applied_revision, staged_edit_json, delete_requested, state, "
            "create_key, created_at, updated_at) "
            "VALUES (?, ?, NULL, ?, ?, 1, 1, 0, ?, 0, 'posting', ?, ?, ?)",
            (
                norm_guild,
                norm_channel,
                clean_title,
                clean_desc,
                _serialize_staged_edit(staged),
                clean_key,
                ts,
                ts,
            ),
        )
        board_id = int(cursor.lastrowid)
        _write_audit(
            conn,
            actor=actor,
            action="reaction_roles.create",
            target=str(board_id),
            change={
                "board_id": board_id,
                "channel_id": norm_channel,
                "title": clean_title,
                "binding_count": len(staged_bindings),
                "revision": 1,
            },
            at=ts,
        )
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board_id,),
        ).fetchone()
        assert row is not None
        return (_row_to_board(row), False)


def stage_board_edit(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    guild_id: int | str,
    expected_revision: int,
    title: str,
    description: str,
    bindings: Sequence[BindingInput],
    actor: str,
    require_fresh_catalog: bool = True,
    now: datetime | None = None,
) -> BoardRecord:
    """Stage the next desired revision for an existing board and write an atomic audit row."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleNotFoundError("Board not found.")

    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
        if row is None:
            raise ReactionRoleNotFoundError(f"Board {board_id} not found.")

        board = _row_to_board(row)
        if board.delete_requested:
            raise ReactionRoleConflictError("Cannot edit a board while deletion is staged.")
        if board.revision != int(expected_revision):
            raise ReactionRoleConflictError(
                "This board changed while you were editing. Reload to review the latest state."
            )

        clean_title, clean_desc, staged_bindings = _validate_board_payload(
            conn,
            norm_guild,
            channel_id=board.channel_id,
            title=title,
            description=description,
            bindings=bindings,
            create_key=board.create_key,
            validate_channel=False,
            require_fresh_catalog=require_fresh_catalog,
            now=now,
        )
        new_revision = board.revision + 1
        staged = StagedEdit(
            revision=new_revision,
            title=clean_title,
            description=clean_desc,
            bindings=staged_bindings,
        )
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET title = ?, description = ?, revision = ?, staged_edit_json = ?, updated_at = ? "
            "WHERE id = ?",
            (
                clean_title,
                clean_desc,
                new_revision,
                _serialize_staged_edit(staged),
                ts,
                board.id,
            ),
        )
        _write_audit(
            conn,
            actor=actor,
            action="reaction_roles.edit",
            target=str(board.id),
            change={
                "board_id": board.id,
                "title": clean_title,
                "binding_count": len(staged_bindings),
                "from_revision": board.revision,
                "revision": new_revision,
            },
            at=ts,
        )
        updated = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board.id,),
        ).fetchone()
        assert updated is not None
        return _row_to_board(updated)


def pause_board(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    guild_id: int | str,
    actor: str,
    now: datetime | None = None,
) -> BoardRecord:
    """Pause a board against its current row, bumping revision and preserving staged edits."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleNotFoundError("Board not found.")

    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
        if row is None:
            raise ReactionRoleNotFoundError(f"Board {board_id} not found.")

        board = _row_to_board(row)
        new_revision = board.revision + 1
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET enabled = 0, revision = ?, updated_at = ? "
            "WHERE id = ?",
            (new_revision, ts, board.id),
        )
        _write_audit(
            conn,
            actor=actor,
            action="reaction_roles.disable",
            target=str(board.id),
            change={
                "board_id": board.id,
                "from_enabled": board.enabled,
                "to_enabled": False,
                "revision": new_revision,
            },
            at=ts,
        )
        updated = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board.id,),
        ).fetchone()
        assert updated is not None
        return _row_to_board(updated)


def enable_board(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    guild_id: int | str,
    expected_revision: int,
    actor: str,
    now: datetime | None = None,
) -> BoardRecord:
    """Enable a board using optimistic concurrency on ``expected_revision``."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleNotFoundError("Board not found.")

    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
        if row is None:
            raise ReactionRoleNotFoundError(f"Board {board_id} not found.")

        board = _row_to_board(row)
        if board.delete_requested:
            raise ReactionRoleConflictError("Cannot enable a board while deletion is staged.")
        if board.revision != int(expected_revision):
            raise ReactionRoleConflictError(
                "This board changed while you were viewing it. Reload and try again."
            )

        new_revision = board.revision + 1
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET enabled = 1, revision = ?, updated_at = ? "
            "WHERE id = ?",
            (new_revision, ts, board.id),
        )
        _write_audit(
            conn,
            actor=actor,
            action="reaction_roles.enable",
            target=str(board.id),
            change={
                "board_id": board.id,
                "from_enabled": board.enabled,
                "to_enabled": True,
                "revision": new_revision,
            },
            at=ts,
        )
        updated = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board.id,),
        ).fetchone()
        assert updated is not None
        return _row_to_board(updated)


def request_board_delete(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    guild_id: int | str,
    expected_revision: int,
    actor: str,
    now: datetime | None = None,
) -> tuple[BoardRecord, bool]:
    """Stage deletion and pause the board atomically. Repeated delete at current revision is idempotent."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleNotFoundError("Board not found.")

    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
        if row is None:
            raise ReactionRoleNotFoundError(f"Board {board_id} not found.")

        board = _row_to_board(row)
        if board.revision != int(expected_revision):
            raise ReactionRoleConflictError(
                "This board changed while you were viewing it. Reload and try again."
            )
        if board.delete_requested:
            return (board, False)

        new_revision = board.revision + 1
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET delete_requested = 1, enabled = 0, state = 'deleting', "
            "warning_code = NULL, warning_detail = NULL, revision = ?, updated_at = ? "
            "WHERE id = ?",
            (new_revision, ts, board.id),
        )
        _write_audit(
            conn,
            actor=actor,
            action="reaction_roles.delete",
            target=str(board.id),
            change={
                "board_id": board.id,
                "channel_id": board.channel_id,
                "message_id": board.message_id,
                "revision": new_revision,
            },
            at=ts,
        )
        updated = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board.id,),
        ).fetchone()
        assert updated is not None
        return (_row_to_board(updated), True)


def request_board_retry(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    guild_id: int | str,
    expected_revision: int,
    now: datetime | None = None,
) -> BoardRecord:
    """Request another bot attempt at the same desired revision."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        raise ReactionRoleNotFoundError("Board not found.")

    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ? AND guild_id = ?",
            (int(board_id), norm_guild),
        ).fetchone()
        if row is None:
            raise ReactionRoleNotFoundError(f"Board {board_id} not found.")

        board = _row_to_board(row)
        if board.revision != int(expected_revision):
            raise ReactionRoleConflictError(
                "This board changed while you were viewing it. Reload and try again."
            )
        if board.delete_requested:
            if board.state != "error":
                raise ReactionRoleConflictError("Board deletion is already in progress.")
            if board.retry_request_id > board.retry_acked_id:
                raise ReactionRoleConflictError("Deletion retry is already queued.")

        new_retry_id = board.retry_request_id + 1
        conn.execute(
            "UPDATE reaction_role_boards SET retry_request_id = ?, updated_at = ? WHERE id = ?",
            (new_retry_id, ts, board.id),
        )
        updated = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (board.id,),
        ).fetchone()
        assert updated is not None
        return _row_to_board(updated)


# ---------------------------------------------------------------------------
# Bot-side board apply, promotion, and deletion helpers
# ---------------------------------------------------------------------------


def claim_board_for_apply(
    conn: sqlite3.Connection,
    board_id: int,
    expected_revision: int,
    *,
    new_state: str,
    for_deletion: bool = False,
    now: datetime | str | None = None,
) -> bool:
    """Claim a board revision with a compare-and-swap before performing Discord I/O."""
    if new_state not in BOARD_STATES:
        raise ValueError(f"invalid board state: {new_state!r}")
    ts = _utc_iso(now)
    delete_flag = 1 if for_deletion else 0
    with transaction(conn):
        cur = conn.execute(
            "UPDATE reaction_role_boards SET state = ?, updated_at = ? "
            "WHERE id = ? AND revision = ? AND delete_requested = ?",
            (new_state, ts, int(board_id), int(expected_revision), delete_flag),
        )
        return cur.rowcount > 0


def record_post_attempt_pre_dispatch(
    conn: sqlite3.Connection,
    board_id: int,
    expected_revision: int,
    *,
    history_after: str,
    nonce: str,
    retry_acked_id: int | None = None,
    now: datetime | str | None = None,
) -> bool:
    """Persist history lower bound and nonce BEFORE dispatching Create Message to Discord."""
    if len(nonce) > 25 or not nonce:
        raise ValueError("Discord nonce must be 1-25 characters")
    ts = _utc_iso(now)
    with transaction(conn):
        if retry_acked_id is not None:
            cur = conn.execute(
                "UPDATE reaction_role_boards "
                "SET post_history_after = ?, post_nonce = ?, post_attempt_state = 'uncertain', "
                "state = 'posting', warning_code = NULL, warning_detail = NULL, "
                "retry_acked_id = MAX(retry_acked_id, ?), updated_at = ? "
                "WHERE id = ? AND revision = ? AND message_id IS NULL AND delete_requested = 0",
                (history_after, nonce, int(retry_acked_id), ts, int(board_id), int(expected_revision)),
            )
        else:
            cur = conn.execute(
                "UPDATE reaction_role_boards "
                "SET post_history_after = ?, post_nonce = ?, post_attempt_state = 'uncertain', "
                "state = 'posting', warning_code = NULL, warning_detail = NULL, updated_at = ? "
                "WHERE id = ? AND revision = ? AND message_id IS NULL AND delete_requested = 0",
                (history_after, nonce, ts, int(board_id), int(expected_revision)),
            )
        return cur.rowcount > 0


def record_post_lookup_empty(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    expected_revision: int | None = None,
    retry_acked_id: int | None = None,
    warning_code: str = "post_not_found",
    warning_detail: str = "Could not find the previously attempted message in channel history. Click Retry to post a new message.",
    now: datetime | str | None = None,
) -> bool:
    """Record that an authorized complete history lookup found no matching post."""
    ts = _utc_iso(now)
    sets = [
        "post_attempt_state = 'lookup_empty'",
        "state = 'error'",
        "warning_code = ?",
        "warning_detail = ?",
        "updated_at = ?",
    ]
    params: list[Any] = [warning_code, warning_detail, ts]
    if retry_acked_id is not None:
        sets.append("retry_acked_id = MAX(retry_acked_id, ?)")
        params.append(int(retry_acked_id))

    where = "WHERE id = ? AND message_id IS NULL AND delete_requested = 0"
    params.append(int(board_id))
    if expected_revision is not None:
        where += " AND revision = ?"
        params.append(int(expected_revision))

    with transaction(conn):
        cur = conn.execute(
            f"UPDATE reaction_role_boards SET {', '.join(sets)} {where}",
            tuple(params),
        )
        return cur.rowcount > 0


def record_confirmed_post_message(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    message_id: int | str,
    now: datetime | str | None = None,
) -> bool:
    """Record a confirmed Discord message ID even if desired revision changed in flight."""
    norm_msg = _normalize_id(message_id)
    if norm_msg is None:
        raise ValueError("message_id must be a valid Discord snowflake")
    ts = _utc_iso(now)
    with transaction(conn):
        cur = conn.execute(
            "UPDATE reaction_role_boards "
            "SET message_id = ?, post_attempt_state = 'confirmed', updated_at = ? "
            "WHERE id = ? AND message_id IS NULL",
            (norm_msg, ts, int(board_id)),
        )
        return cur.rowcount > 0


def _retire_unowned_member_roles_after_config(
    conn: sqlite3.Connection,
    affected_pairs: Iterable[tuple[str, str]],
) -> None:
    """Release ownership for config-retired last sources while preserving opt-out removals."""
    for member_id, role_id in set(affected_pairs):
        remaining = conn.execute(
            "SELECT 1 FROM reaction_role_sources WHERE member_id = ? AND role_id = ? LIMIT 1",
            (member_id, role_id),
        ).fetchone()
        if remaining is not None:
            continue
        conn.execute(
            "DELETE FROM reaction_role_member_roles "
            "WHERE member_id = ? AND role_id = ? "
            "AND (pending_action IS NULL OR pending_action != 'remove')",
            (member_id, role_id),
        )


def promote_board_bindings(
    conn: sqlite3.Connection,
    board_id: int,
    expected_revision: int,
    *,
    staged_bindings: Sequence[StagedBinding],
    existing_nonbot_emoji_keys: Iterable[str] = (),
    retry_acked_id: int | None = None,
    needs_seed_repair: bool = False,
    warning_code: str | None = None,
    warning_detail: str | None = None,
    now: datetime | str | None = None,
) -> tuple[bool, list[str]]:
    """Atomically promote staged bindings under a revision compare-and-swap.

    Preserves binding IDs and sources on reorder and custom emoji rename.
    Allocates a new binding ID and sets ``require_fresh_add`` on remap, or on any
    newly added binding whose reaction group already has non-bot reactions.
    """
    ts = _utc_iso(now)
    nonbot_keys = set(existing_nonbot_emoji_keys)

    binding_list = list(staged_bindings)
    if not MIN_BINDINGS <= len(binding_list) <= MAX_BINDINGS:
        raise ReactionRoleValidationError(
            f"Board must have between {MIN_BINDINGS} and {MAX_BINDINGS} bindings."
        )
    positions = [b.position for b in binding_list]
    if len(set(positions)) != len(binding_list) or set(positions) != set(range(len(binding_list))):
        raise ReactionRoleValidationError(
            "Binding positions must be distinct and contiguous starting at 0."
        )
    if len({b.emoji_key for b in binding_list}) != len(binding_list):
        raise ReactionRoleValidationError("Binding emoji keys must be unique.")

    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (int(board_id),),
        ).fetchone()
        if row is None:
            return (False, [])
        board = _row_to_board(row)
        if board.revision != int(expected_revision) or board.delete_requested:
            return (False, [])

        existing_rows = conn.execute(
            "SELECT * FROM reaction_role_bindings WHERE board_id = ?",
            (board.id,),
        ).fetchall()
        existing_by_key = {str(r["emoji_key"]): _row_to_binding(r) for r in existing_rows}
        target_by_key = {b.emoji_key: b for b in binding_list}

        affected_member_roles: set[tuple[str, str]] = set()
        new_obsolete_seeds: list[str] = []

        # 1. Retire unbound bindings and remapped bindings first (so UNIQUE(board_id, emoji_key)
        #    is clear before inserting new remapped rows).
        to_delete_ids: list[int] = []
        remapped_keys: set[str] = set()
        for emoji_key, existing in existing_by_key.items():
            target = target_by_key.get(emoji_key)
            if target is None:
                to_delete_ids.append(existing.id)
                new_obsolete_seeds.append(existing.emoji_value)
            elif target.role_id != existing.role_id:
                to_delete_ids.append(existing.id)
                remapped_keys.add(emoji_key)

        if to_delete_ids:
            placeholders = ",".join("?" for _ in to_delete_ids)
            src_rows = conn.execute(
                f"SELECT member_id, role_id FROM reaction_role_sources "
                f"WHERE binding_id IN ({placeholders})",
                tuple(to_delete_ids),
            ).fetchall()
            for sr in src_rows:
                affected_member_roles.add((str(sr["member_id"]), str(sr["role_id"])))
            conn.execute(
                f"DELETE FROM reaction_role_bindings WHERE id IN ({placeholders})",
                tuple(to_delete_ids),
            )

        # 2. Update surviving bindings in place (preserving id, sources, and require_fresh_add)
        #    and insert newly added / remapped bindings.
        for item in sorted(binding_list, key=lambda b: b.position):
            existing = existing_by_key.get(item.emoji_key)
            if existing is not None and item.emoji_key not in remapped_keys:
                conn.execute(
                    "UPDATE reaction_role_bindings "
                    "SET position = ?, emoji_value = ?, updated_at = ? "
                    "WHERE id = ?",
                    (item.position, item.emoji_value, ts, existing.id),
                )
            else:
                fresh_flag = (
                    1
                    if (item.emoji_key in remapped_keys or item.emoji_key in nonbot_keys)
                    else 0
                )
                conn.execute(
                    "INSERT INTO reaction_role_bindings "
                    "(board_id, position, emoji_key, emoji_value, role_id, "
                    "require_fresh_add, warning_code, warning_detail, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
                    (
                        board.id,
                        item.position,
                        item.emoji_key,
                        item.emoji_value,
                        item.role_id,
                        fresh_flag,
                        ts,
                    ),
                )

        # 3. Release ownership on config-retired last sources (preserving opt-out removals).
        if affected_member_roles:
            _retire_unowned_member_roles_after_config(conn, affected_member_roles)

        # 4. Update obsolete seeds list (drop any emoji that is now active again).
        active_keys = set(target_by_key.keys())
        merged_obsolete: list[str] = []
        seen_obsolete_keys: set[str] = set()
        for val in (*board.obsolete_seeds, *new_obsolete_seeds):
            try:
                key, _ = parse_binding_emoji(val)
            except ValueError:
                key = val
            if key in active_keys or key in seen_obsolete_keys:
                continue
            seen_obsolete_keys.add(key)
            merged_obsolete.append(val)

        final_state = "active" if board.enabled else "paused"
        ack_val = (
            max(board.retry_acked_id, int(retry_acked_id))
            if retry_acked_id is not None
            else board.retry_acked_id
        )
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET applied_revision = ?, state = ?, warning_code = ?, warning_detail = ?, "
            "retry_acked_id = ?, obsolete_seeds_json = ?, needs_seed_repair = ?, "
            "needs_catchup = 1, updated_at = ? "
            "WHERE id = ?",
            (
                expected_revision,
                final_state,
                warning_code,
                warning_detail,
                ack_val,
                json.dumps(merged_obsolete),
                1 if (needs_seed_repair or bool(merged_obsolete)) else 0,
                ts,
                board.id,
            ),
        )
        return (True, merged_obsolete)


def acknowledge_board_toggle(
    conn: sqlite3.Connection,
    board_id: int,
    expected_revision: int,
    *,
    schedule_catchup: bool = False,
    retry_acked_id: int | None = None,
    now: datetime | str | None = None,
) -> bool:
    """Apply a pause/enable revision that has no unapplied staged edit."""
    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (int(board_id),),
        ).fetchone()
        if row is None:
            return False
        board = _row_to_board(row)
        if board.revision != int(expected_revision) or board.delete_requested:
            return False
        if board.has_pending_edit:
            return False
        if board.state == "invalid":
            new_state = "invalid"
        else:
            new_state = "active" if board.enabled else "paused"
        ack_val = (
            max(board.retry_acked_id, int(retry_acked_id))
            if retry_acked_id is not None
            else board.retry_acked_id
        )
        catchup_val = 1 if (schedule_catchup or board.needs_catchup) else 0
        conn.execute(
            "UPDATE reaction_role_boards "
            "SET applied_revision = ?, state = ?, retry_acked_id = ?, "
            "needs_catchup = ?, updated_at = ? "
            "WHERE id = ?",
            (expected_revision, new_state, ack_val, catchup_val, ts, board.id),
        )
        return True


def update_board_status(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    expected_revision: int | None = None,
    state: str | None = None,
    warning_code: Any = _UNSET,
    warning_detail: Any = _UNSET,
    retry_acked_id: int | None = None,
    obsolete_seeds: Any = _UNSET,
    needs_seed_repair: bool | None = None,
    needs_catchup: bool | None = None,
    catchup_revision: int | None = None,
    now: datetime | str | None = None,
) -> bool:
    """Update bot-owned status columns on a board."""
    if state is not None and state not in BOARD_STATES:
        raise ValueError(f"invalid board state: {state!r}")
    ts = _utc_iso(now)
    sets: list[str] = ["updated_at = ?"]
    params: list[Any] = [ts]

    if state is not None:
        sets.append("state = ?")
        params.append(state)
    if warning_code is not _UNSET:
        sets.append("warning_code = ?")
        params.append(warning_code)
    if warning_detail is not _UNSET:
        sets.append("warning_detail = ?")
        params.append(warning_detail)
    if retry_acked_id is not None:
        sets.append("retry_acked_id = MAX(retry_acked_id, ?)")
        params.append(int(retry_acked_id))
    if obsolete_seeds is not _UNSET:
        sets.append("obsolete_seeds_json = ?")
        params.append(json.dumps(list(obsolete_seeds)))
    if needs_seed_repair is not None:
        sets.append("needs_seed_repair = ?")
        params.append(1 if needs_seed_repair else 0)
    if needs_catchup is not None:
        sets.append("needs_catchup = ?")
        params.append(1 if needs_catchup else 0)
    if catchup_revision is not None:
        sets.append("catchup_revision = ?")
        params.append(int(catchup_revision))

    where = "WHERE id = ?"
    params.append(int(board_id))
    if expected_revision is not None:
        where += " AND revision = ?"
        params.append(int(expected_revision))

    with transaction(conn):
        cur = conn.execute(
            f"UPDATE reaction_role_boards SET {', '.join(sets)} {where}",
            tuple(params),
        )
        return cur.rowcount > 0


def invalidate_board(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    warning_code: str,
    warning_detail: str,
    now: datetime | str | None = None,
) -> bool:
    """Mark a board invalid (e.g. deleted message or channel) while keeping it for inspection."""
    ts = _utc_iso(now)
    with transaction(conn):
        cur = conn.execute(
            "UPDATE reaction_role_boards "
            "SET state = 'invalid', warning_code = ?, warning_detail = ?, "
            "needs_seed_repair = 0, needs_catchup = 0, updated_at = ? "
            "WHERE id = ? AND delete_requested = 0",
            (warning_code, warning_detail, ts, int(board_id)),
        )
        return cur.rowcount > 0


def complete_board_deletion(
    conn: sqlite3.Connection,
    board_id: int,
) -> bool:
    """Remove a board after message deletion is satisfied and retire its sources."""
    with transaction(conn):
        row = conn.execute(
            "SELECT id FROM reaction_role_boards WHERE id = ?",
            (int(board_id),),
        ).fetchone()
        if row is None:
            return False

        src_rows = conn.execute(
            "SELECT s.member_id, s.role_id "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            "WHERE b.board_id = ?",
            (int(board_id),),
        ).fetchall()
        affected = {(str(r["member_id"]), str(r["role_id"])) for r in src_rows}

        conn.execute("DELETE FROM reaction_role_boards WHERE id = ?", (int(board_id),))
        if affected:
            _retire_unowned_member_roles_after_config(conn, affected)
        return True


def update_binding_warning(
    conn: sqlite3.Connection,
    binding_id: int,
    *,
    warning_code: str | None,
    warning_detail: str | None = None,
    now: datetime | str | None = None,
) -> None:
    ts = _utc_iso(now)
    with transaction(conn):
        conn.execute(
            "UPDATE reaction_role_bindings "
            "SET warning_code = ?, warning_detail = ?, updated_at = ? "
            "WHERE id = ?",
            (warning_code, warning_detail, ts, int(binding_id)),
        )


def update_binding_emoji_value(
    conn: sqlite3.Connection,
    binding_id: int,
    *,
    emoji_value: str,
    now: datetime | str | None = None,
) -> None:
    ts = _utc_iso(now)
    with transaction(conn):
        conn.execute(
            "UPDATE reaction_role_bindings SET emoji_value = ?, updated_at = ? WHERE id = ?",
            (emoji_value, ts, int(binding_id)),
        )


# ---------------------------------------------------------------------------
# Assignment, source, catch-up, and rejoin storage helpers
# ---------------------------------------------------------------------------


def get_member_role(
    conn: sqlite3.Connection,
    member_id: int | str,
    role_id: int | str,
) -> MemberRoleRecord | None:
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_member is None or norm_role is None:
        return None
    row = conn.execute(
        "SELECT * FROM reaction_role_member_roles WHERE member_id = ? AND role_id = ?",
        (norm_member, norm_role),
    ).fetchone()
    return _row_to_member_role(row) if row is not None else None


def list_pending_member_roles(
    conn: sqlite3.Connection,
    guild_id: int | str,
    *,
    limit: int = 50,
) -> list[MemberRoleRecord]:
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        return []
    rows = conn.execute(
        "SELECT * FROM reaction_role_member_roles "
        "WHERE guild_id = ? AND pending_action IS NOT NULL "
        "ORDER BY updated_at ASC LIMIT ?",
        (norm_guild, int(limit)),
    ).fetchall()
    return [_row_to_member_role(r) for r in rows]


def list_sources_for_binding(conn: sqlite3.Connection, binding_id: int) -> list[SourceRecord]:
    rows = conn.execute(
        "SELECT * FROM reaction_role_sources WHERE binding_id = ? ORDER BY member_id ASC",
        (int(binding_id),),
    ).fetchall()
    return [_row_to_source(r) for r in rows]


def list_sources_for_board(conn: sqlite3.Connection, board_id: int) -> list[SourceRecord]:
    rows = conn.execute(
        "SELECT s.* FROM reaction_role_sources s "
        "JOIN reaction_role_bindings b ON b.id = s.binding_id "
        "WHERE b.board_id = ? ORDER BY s.binding_id ASC, s.member_id ASC",
        (int(board_id),),
    ).fetchall()
    return [_row_to_source(r) for r in rows]


def count_sources_for_member_role(
    conn: sqlite3.Connection,
    member_id: int | str,
    role_id: int | str,
) -> int:
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_member is None or norm_role is None:
        return 0
    row = conn.execute(
        "SELECT COUNT(*) FROM reaction_role_sources WHERE member_id = ? AND role_id = ?",
        (norm_member, norm_role),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def _apply_last_source_opt_out(
    conn: sqlite3.Connection,
    *,
    member_id: str,
    role_id: str,
    ts: str,
) -> bool:
    """Apply last-source opt-out rules after a source is removed. Returns True if removal queued."""
    remaining = conn.execute(
        "SELECT 1 FROM reaction_role_sources WHERE member_id = ? AND role_id = ? LIMIT 1",
        (member_id, role_id),
    ).fetchone()
    if remaining is not None:
        return False

    mr = conn.execute(
        "SELECT ownership, confirmed, pending_action FROM reaction_role_member_roles "
        "WHERE member_id = ? AND role_id = ?",
        (member_id, role_id),
    ).fetchone()
    if mr is None:
        return False

    if str(mr["ownership"]) == "module" and (
        int(mr["confirmed"]) == 1 or mr["pending_action"] == "remove"
    ):
        conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET pending_action = 'remove', pending_joined_at = NULL, updated_at = ? "
            "WHERE member_id = ? AND role_id = ?",
            (ts, member_id, role_id),
        )
        return True

    # Preexisting role (never removed) or unconfirmed provisional first grant (cancelled).
    conn.execute(
        "DELETE FROM reaction_role_member_roles WHERE member_id = ? AND role_id = ?",
        (member_id, role_id),
    )
    return False


def _record_add_in_tx(
    conn: sqlite3.Connection,
    *,
    guild_id: str,
    binding_id: int,
    role_id: str,
    member_id: str,
    kind_bit: int,
    member_has_role: bool,
    member_joined_at: str | None,
    board_eligible_for_new: bool,
    ts: str,
) -> dict[str, Any]:
    existing_src = conn.execute(
        "SELECT kinds, role_id FROM reaction_role_sources "
        "WHERE binding_id = ? AND member_id = ?",
        (binding_id, member_id),
    ).fetchone()

    if existing_src is not None:
        new_kinds = int(existing_src["kinds"]) | kind_bit
        conn.execute(
            "UPDATE reaction_role_sources SET kinds = ?, last_seen_at = ? "
            "WHERE binding_id = ? AND member_id = ?",
            (new_kinds, ts, binding_id, member_id),
        )
        if not board_eligible_for_new:
            return {"action": "updated_kinds", "needs_grant": False, "role_id": role_id}

        mr = conn.execute(
            "SELECT ownership, confirmed, pending_action FROM reaction_role_member_roles "
            "WHERE member_id = ? AND role_id = ?",
            (member_id, role_id),
        ).fetchone()
        if mr is not None and str(mr["ownership"]) == "module":
            if mr["pending_action"] == "remove":
                if member_has_role:
                    conn.execute(
                        "UPDATE reaction_role_member_roles "
                        "SET confirmed = 1, pending_action = NULL, pending_joined_at = NULL, "
                        "joined_at = COALESCE(?, joined_at), updated_at = ? "
                        "WHERE member_id = ? AND role_id = ?",
                        (member_joined_at, ts, member_id, role_id),
                    )
                    return {
                        "action": "cancelled_remove",
                        "needs_grant": False,
                        "role_id": role_id,
                    }
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET pending_action = 'add', pending_joined_at = ?, updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                return {"action": "grant", "needs_grant": True, "role_id": role_id}
            if not member_has_role and mr["pending_action"] is None:
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET pending_action = 'add', pending_joined_at = ?, updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                return {"action": "grant", "needs_grant": True, "role_id": role_id}
            if (
                member_has_role
                and int(mr["confirmed"]) == 0
                and mr["pending_action"] is None
            ):
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET confirmed = 1, joined_at = COALESCE(?, joined_at), updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                return {"action": "confirmed", "needs_grant": False, "role_id": role_id}
        return {"action": "updated_kinds", "needs_grant": False, "role_id": role_id}

    if not board_eligible_for_new:
        return {"action": "noop", "needs_grant": False, "role_id": role_id}

    mr = conn.execute(
        "SELECT ownership, confirmed, pending_action FROM reaction_role_member_roles "
        "WHERE member_id = ? AND role_id = ?",
        (member_id, role_id),
    ).fetchone()

    needs_grant = False
    action = "recorded"

    if mr is None:
        if member_has_role:
            conn.execute(
                "INSERT INTO reaction_role_member_roles "
                "(guild_id, member_id, role_id, ownership, confirmed, joined_at, "
                "pending_action, pending_joined_at, updated_at) "
                "VALUES (?, ?, ?, 'preexisting', 1, ?, NULL, NULL, ?)",
                (guild_id, member_id, role_id, member_joined_at, ts),
            )
            action = "recorded_preexisting"
        else:
            conn.execute(
                "INSERT INTO reaction_role_member_roles "
                "(guild_id, member_id, role_id, ownership, confirmed, joined_at, "
                "pending_action, pending_joined_at, updated_at) "
                "VALUES (?, ?, ?, 'module', 0, ?, 'add', ?, ?)",
                (guild_id, member_id, role_id, member_joined_at, member_joined_at, ts),
            )
            needs_grant = True
            action = "grant"
    else:
        if mr["pending_action"] == "remove":
            if member_has_role or str(mr["ownership"]) != "module":
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET confirmed = CASE WHEN ownership = 'module' THEN 1 ELSE confirmed END, "
                    "pending_action = NULL, pending_joined_at = NULL, "
                    "joined_at = COALESCE(?, joined_at), updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                action = "cancelled_remove"
            else:
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET pending_action = 'add', pending_joined_at = ?, updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                needs_grant = True
                action = "grant"
        elif str(mr["ownership"]) == "module":
            if not member_has_role:
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET pending_action = 'add', pending_joined_at = ?, updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                needs_grant = True
                action = "grant"
            elif int(mr["confirmed"]) == 0 and mr["pending_action"] is None:
                conn.execute(
                    "UPDATE reaction_role_member_roles "
                    "SET confirmed = 1, joined_at = COALESCE(?, joined_at), updated_at = ? "
                    "WHERE member_id = ? AND role_id = ?",
                    (member_joined_at, ts, member_id, role_id),
                )
                action = "confirmed"

    conn.execute(
        "INSERT INTO reaction_role_sources "
        "(binding_id, member_id, role_id, kinds, created_at, last_seen_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (binding_id, member_id, role_id, kind_bit, ts, ts),
    )
    return {"action": action, "needs_grant": needs_grant, "role_id": role_id}


def record_reaction_add(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    binding_id: int,
    member_id: int | str,
    kind_bit: int,
    member_has_role: bool,
    member_joined_at: str | None,
    board_eligible_for_new: bool,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Record a tracked reaction add, deriving ``role_id`` from the binding inside the transaction."""
    if kind_bit not in (KIND_NORMAL, KIND_BURST, KIND_BOTH):
        raise ValueError(f"invalid reaction kind mask: {kind_bit}")
    norm_guild = _normalize_id(guild_id)
    norm_member = _normalize_id(member_id)
    if norm_guild is None or norm_member is None:
        return {"action": "noop", "needs_grant": False, "role_id": None}

    ts = _utc_iso(now)
    with transaction(conn):
        b_row = conn.execute(
            "SELECT role_id FROM reaction_role_bindings WHERE id = ?",
            (int(binding_id),),
        ).fetchone()
        if b_row is None:
            return {"action": "noop", "needs_grant": False, "role_id": None}
        role_id = str(b_row["role_id"])
        return _record_add_in_tx(
            conn,
            guild_id=norm_guild,
            binding_id=int(binding_id),
            role_id=role_id,
            member_id=norm_member,
            kind_bit=kind_bit,
            member_has_role=member_has_role,
            member_joined_at=member_joined_at,
            board_eligible_for_new=board_eligible_for_new,
            ts=ts,
        )


def record_reaction_remove(
    conn: sqlite3.Connection,
    *,
    binding_id: int,
    member_id: int | str,
    kind_bit: int,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Clear the matching kind bit and retire the source when its mask reaches zero."""
    if kind_bit not in (KIND_NORMAL, KIND_BURST, KIND_BOTH):
        raise ValueError(f"invalid reaction kind mask: {kind_bit}")
    norm_member = _normalize_id(member_id)
    if norm_member is None:
        return {"action": "noop", "needs_remove": False, "role_id": None}

    ts = _utc_iso(now)
    with transaction(conn):
        src = conn.execute(
            "SELECT role_id, kinds FROM reaction_role_sources "
            "WHERE binding_id = ? AND member_id = ?",
            (int(binding_id), norm_member),
        ).fetchone()
        if src is None:
            return {"action": "noop", "needs_remove": False, "role_id": None}

        role_id = str(src["role_id"])
        new_kinds = int(src["kinds"]) & ~kind_bit
        if new_kinds > 0:
            conn.execute(
                "UPDATE reaction_role_sources SET kinds = ?, last_seen_at = ? "
                "WHERE binding_id = ? AND member_id = ?",
                (new_kinds, ts, int(binding_id), norm_member),
            )
            return {"action": "kind_cleared", "needs_remove": False, "role_id": role_id}

        conn.execute(
            "DELETE FROM reaction_role_sources WHERE binding_id = ? AND member_id = ?",
            (int(binding_id), norm_member),
        )
        queued = _apply_last_source_opt_out(
            conn,
            member_id=norm_member,
            role_id=role_id,
            ts=ts,
        )
        return {
            "action": "remove" if queued else "source_retired",
            "needs_remove": queued,
            "role_id": role_id,
        }


def list_source_member_roles_for_board(
    conn: sqlite3.Connection,
    board_id: int,
    *,
    emoji_key: str | None = None,
) -> list[tuple[str, str]]:
    """Return sorted distinct ``(member_id, role_id)`` pairs holding sources on a board."""
    if emoji_key is not None:
        rows = conn.execute(
            "SELECT DISTINCT s.member_id, s.role_id "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            "WHERE b.board_id = ? AND b.emoji_key = ? "
            "ORDER BY s.member_id ASC, s.role_id ASC",
            (int(board_id), emoji_key),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT s.member_id, s.role_id "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            "WHERE b.board_id = ? "
            "ORDER BY s.member_id ASC, s.role_id ASC",
            (int(board_id),),
        ).fetchall()
    return [(str(r["member_id"]), str(r["role_id"])) for r in rows]


def record_reaction_clear(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    emoji_key: str | None = None,
    member_id: int | str | None = None,
    role_id: int | str | None = None,
    now: datetime | str | None = None,
) -> list[tuple[str, str]]:
    """Bulk opt-out for known sources on one emoji or the whole board, in any state."""
    ts = _utc_iso(now)
    queued: list[tuple[str, str]] = []
    norm_member = _normalize_id(member_id) if member_id is not None else None
    norm_role = _normalize_id(role_id) if role_id is not None else None
    if (member_id is not None and norm_member is None) or (
        role_id is not None and norm_role is None
    ):
        return []

    clauses = ["b.board_id = ?"]
    params: list[Any] = [int(board_id)]
    if emoji_key is not None:
        clauses.append("b.emoji_key = ?")
        params.append(emoji_key)
    if norm_member is not None:
        clauses.append("s.member_id = ?")
        params.append(norm_member)
    if norm_role is not None:
        clauses.append("s.role_id = ?")
        params.append(norm_role)
    where_sql = " AND ".join(clauses)

    with transaction(conn):
        rows = conn.execute(
            "SELECT s.binding_id, s.member_id, s.role_id "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            f"WHERE {where_sql}",
            tuple(params),
        ).fetchall()

        if not rows:
            return []

        affected_pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for r in rows:
            conn.execute(
                "DELETE FROM reaction_role_sources WHERE binding_id = ? AND member_id = ?",
                (int(r["binding_id"]), str(r["member_id"])),
            )
            pair = (str(r["member_id"]), str(r["role_id"]))
            if pair not in seen:
                seen.add(pair)
                affected_pairs.append(pair)

        for pair_member_id, pair_role_id in affected_pairs:
            if _apply_last_source_opt_out(
                conn,
                member_id=pair_member_id,
                role_id=pair_role_id,
                ts=ts,
            ):
                queued.append((pair_member_id, pair_role_id))

    return queued


def check_or_drop_pending_add(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    member_id: int | str,
    role_id: int | str,
    now: datetime | str | None = None,
) -> str:
    """Check whether a pending add still has an eligible surviving source.

    Returns ``"proceed"`` when an eligible source remains, ``"remove"`` when an
    unconfirmed module-owned add lost all eligible sources (retiring only
    ordinary non-fresh-add sources for the missed-opt-in path while preserving
    accepted fresh-add sources, and converting to a pending removal so any
    landed grant is removed and a later resume can re-grant cleanly), or
    ``"dropped"`` otherwise.
    """
    norm_guild = _normalize_id(guild_id)
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_guild is None or norm_member is None or norm_role is None:
        return "dropped"

    ts = _utc_iso(now)
    with transaction(conn):
        mr = conn.execute(
            "SELECT ownership, confirmed, pending_action FROM reaction_role_member_roles "
            "WHERE guild_id = ? AND member_id = ? AND role_id = ?",
            (norm_guild, norm_member, norm_role),
        ).fetchone()
        if mr is None or mr["pending_action"] != "add":
            return "dropped"

        surviving = conn.execute(
            "SELECT 1 "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            "JOIN reaction_role_boards bd ON bd.id = b.board_id "
            "WHERE s.member_id = ? AND s.role_id = ? "
            "AND bd.guild_id = ? "
            "AND bd.enabled = 1 "
            "AND bd.delete_requested = 0 "
            "AND bd.message_id IS NOT NULL "
            "AND (bd.state IN ('active', 'syncing') "
            "  OR (bd.state = 'error' AND bd.applied_revision > 0)) "
            "LIMIT 1",
            (norm_member, norm_role, norm_guild),
        ).fetchone()
        if surviving is not None:
            return "proceed"

        if str(mr["ownership"]) == "module" and int(mr["confirmed"]) == 0:
            conn.execute(
                "DELETE FROM reaction_role_sources "
                "WHERE member_id = ? AND role_id = ? "
                "AND binding_id IN ("
                "  SELECT id FROM reaction_role_bindings WHERE require_fresh_add = 0"
                ")",
                (norm_member, norm_role),
            )
            conn.execute(
                "UPDATE reaction_role_member_roles "
                "SET pending_action = 'remove', pending_joined_at = NULL, updated_at = ? "
                "WHERE guild_id = ? AND member_id = ? AND role_id = ?",
                (ts, norm_guild, norm_member, norm_role),
            )
            return "remove"

        any_source = conn.execute(
            "SELECT 1 FROM reaction_role_sources "
            "WHERE member_id = ? AND role_id = ? LIMIT 1",
            (norm_member, norm_role),
        ).fetchone()
        if any_source is None:
            conn.execute(
                "DELETE FROM reaction_role_member_roles "
                "WHERE guild_id = ? AND member_id = ? AND role_id = ?",
                (norm_guild, norm_member, norm_role),
            )
        else:
            conn.execute(
                "UPDATE reaction_role_member_roles "
                "SET pending_action = NULL, pending_joined_at = NULL, updated_at = ? "
                "WHERE guild_id = ? AND member_id = ? AND role_id = ?",
                (ts, norm_guild, norm_member, norm_role),
            )
        return "dropped"


def finalize_role_grant(
    conn: sqlite3.Connection,
    *,
    member_id: int | str,
    role_id: int | str,
    joined_at: str | None = None,
    now: datetime | str | None = None,
) -> bool:
    """Confirm a completed module-owned grant and clear its pending action."""
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_member is None or norm_role is None:
        return False
    ts = _utc_iso(now)
    with transaction(conn):
        cur = conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET confirmed = 1, "
            "joined_at = COALESCE(?, pending_joined_at, joined_at), "
            "pending_action = NULL, pending_joined_at = NULL, updated_at = ? "
            "WHERE member_id = ? AND role_id = ? AND pending_action = 'add'",
            (joined_at, ts, norm_member, norm_role),
        )
        return cur.rowcount > 0


def finalize_role_remove(
    conn: sqlite3.Connection,
    *,
    member_id: int | str,
    role_id: int | str,
    now: datetime | str | None = None,
) -> bool:
    """Complete a pending removal and clean up the member-role row if no sources remain."""
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_member is None or norm_role is None:
        return False
    ts = _utc_iso(now)
    with transaction(conn):
        remaining = conn.execute(
            "SELECT 1 FROM reaction_role_sources WHERE member_id = ? AND role_id = ? LIMIT 1",
            (norm_member, norm_role),
        ).fetchone()
        if remaining is None:
            cur = conn.execute(
                "DELETE FROM reaction_role_member_roles "
                "WHERE member_id = ? AND role_id = ? AND pending_action = 'remove'",
                (norm_member, norm_role),
            )
            return cur.rowcount > 0
        cur = conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET pending_action = NULL, pending_joined_at = NULL, updated_at = ? "
            "WHERE member_id = ? AND role_id = ? AND pending_action = 'remove'",
            (ts, norm_member, norm_role),
        )
        return cur.rowcount > 0


def end_pending_action_missing_member(
    conn: sqlite3.Connection,
    *,
    member_id: int | str,
    role_id: int | str,
    now: datetime | str | None = None,
) -> str:
    """End a pending role write on a confirmed member 404.

    If a first grant was still provisional (``confirmed = 0``), delete the member-role
    row and cascade all its sources so a later join performs no restore.
    """
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_member is None or norm_role is None:
        return "noop"
    ts = _utc_iso(now)
    with transaction(conn):
        row = conn.execute(
            "SELECT ownership, confirmed, pending_action "
            "FROM reaction_role_member_roles WHERE member_id = ? AND role_id = ?",
            (norm_member, norm_role),
        ).fetchone()
        if row is None:
            return "noop"

        pending = row["pending_action"]
        confirmed = bool(row["confirmed"])
        if pending == "add" and not confirmed:
            conn.execute(
                "DELETE FROM reaction_role_member_roles WHERE member_id = ? AND role_id = ?",
                (norm_member, norm_role),
            )
            return "dropped_provisional"

        if pending == "remove":
            remaining = conn.execute(
                "SELECT 1 FROM reaction_role_sources WHERE member_id = ? AND role_id = ? LIMIT 1",
                (norm_member, norm_role),
            ).fetchone()
            if remaining is None:
                conn.execute(
                    "DELETE FROM reaction_role_member_roles "
                    "WHERE member_id = ? AND role_id = ?",
                    (norm_member, norm_role),
                )
                return "ended_remove"

        conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET pending_action = NULL, pending_joined_at = NULL, updated_at = ? "
            "WHERE member_id = ? AND role_id = ?",
            (ts, norm_member, norm_role),
        )
        return "cleared_pending"


def end_pending_action_missing_role(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    role_id: int | str,
    now: datetime | str | None = None,
) -> int:
    """Invalidate bindings for a confirmed missing role and retire obsolete assignments."""
    norm_guild = _normalize_id(guild_id)
    norm_role = _normalize_id(role_id)
    if norm_guild is None or norm_role is None:
        return 0
    ts = _utc_iso(now)
    with transaction(conn):
        conn.execute(
            "UPDATE reaction_role_bindings "
            "SET warning_code = 'role_missing', "
            "warning_detail = 'Role no longer exists in Discord.', "
            "updated_at = ? "
            "WHERE role_id = ? AND board_id IN ("
            "  SELECT id FROM reaction_role_boards WHERE guild_id = ?"
            ")",
            (ts, norm_role, norm_guild),
        )
        cur = conn.execute(
            "DELETE FROM reaction_role_member_roles WHERE guild_id = ? AND role_id = ?",
            (norm_guild, norm_role),
        )
        return cur.rowcount


def apply_catchup_observations(
    conn: sqlite3.Connection,
    *,
    board_id: int,
    expected_revision: int,
    expected_message_id: str,
    scan_started_at: str,
    observed_by_binding: dict[int, dict[str, int]],
    complete_binding_ids: set[int],
    eligible_binding_ids: set[int],
    touched_pairs: set[tuple[int, str]],
    live_members: dict[str, tuple[set[str], str | None]],
    all_complete_binding_ids: set[int] | None = None,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Commit catch-up scan observations for a board under serialization."""
    ts = _utc_iso(now)
    queued_grants: list[tuple[str, str]] = []
    queued_removals: list[tuple[str, str]] = []
    cancelled_removals: list[tuple[str, str]] = []
    board_completed = False

    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM reaction_role_boards WHERE id = ?",
            (int(board_id),),
        ).fetchone()
        if row is None:
            return {
                "applied": False,
                "board_completed": False,
                "queued_grants": [],
                "queued_removals": [],
                "cancelled_removals": [],
            }
        board = _row_to_board(row)
        if (
            board.revision != int(expected_revision)
            or board.message_id != expected_message_id
            or board.delete_requested
        ):
            return {
                "applied": False,
                "board_completed": False,
                "queued_grants": [],
                "queued_removals": [],
                "cancelled_removals": [],
            }

        bindings = [
            _row_to_binding(r)
            for r in conn.execute(
                "SELECT * FROM reaction_role_bindings WHERE board_id = ? ORDER BY position ASC",
                (board.id,),
            ).fetchall()
        ]
        all_binding_ids = {b.id for b in bindings}

        for binding in bindings:
            if binding.id not in complete_binding_ids:
                continue
            observed = observed_by_binding.get(binding.id, {})

            # 1. Reconcile existing recorded sources.
            existing_sources = [
                _row_to_source(r)
                for r in conn.execute(
                    "SELECT * FROM reaction_role_sources WHERE binding_id = ?",
                    (binding.id,),
                ).fetchall()
            ]
            existing_member_ids = {s.member_id for s in existing_sources}

            for src in existing_sources:
                if (binding.id, src.member_id) in touched_pairs:
                    continue
                if src.last_seen_at >= scan_started_at:
                    continue

                seen_mask = observed.get(src.member_id, 0)
                if binding.require_fresh_add:
                    new_mask = src.kinds & seen_mask
                else:
                    new_mask = seen_mask

                if new_mask == 0:
                    conn.execute(
                        "DELETE FROM reaction_role_sources "
                        "WHERE binding_id = ? AND member_id = ?",
                        (binding.id, src.member_id),
                    )
                    if _apply_last_source_opt_out(
                        conn,
                        member_id=src.member_id,
                        role_id=src.role_id,
                        ts=ts,
                    ):
                        queued_removals.append((src.member_id, src.role_id))
                else:
                    if new_mask != src.kinds:
                        conn.execute(
                            "UPDATE reaction_role_sources SET kinds = ? "
                            "WHERE binding_id = ? AND member_id = ?",
                            (new_mask, binding.id, src.member_id),
                        )
                    if board.enabled and binding.id in eligible_binding_ids:
                        live_info = live_members.get(src.member_id)
                        if live_info is not None:
                            member_role_ids, joined_at = live_info
                            member_has_role = binding.role_id in member_role_ids
                            mr = conn.execute(
                                "SELECT ownership, confirmed, pending_action "
                                "FROM reaction_role_member_roles "
                                "WHERE member_id = ? AND role_id = ?",
                                (src.member_id, src.role_id),
                            ).fetchone()
                            if mr is not None and str(mr["ownership"]) == "module":
                                if mr["pending_action"] == "remove":
                                    cancelled_removals.append((src.member_id, src.role_id))
                                    if member_has_role:
                                        conn.execute(
                                            "UPDATE reaction_role_member_roles "
                                            "SET confirmed = 1, pending_action = NULL, "
                                            "pending_joined_at = NULL, "
                                            "joined_at = COALESCE(?, joined_at), updated_at = ? "
                                            "WHERE member_id = ? AND role_id = ?",
                                            (joined_at, ts, src.member_id, src.role_id),
                                        )
                                    else:
                                        conn.execute(
                                            "UPDATE reaction_role_member_roles "
                                            "SET pending_action = 'add', pending_joined_at = ?, "
                                            "updated_at = ? "
                                            "WHERE member_id = ? AND role_id = ?",
                                            (joined_at, ts, src.member_id, src.role_id),
                                        )
                                        queued_grants.append((src.member_id, src.role_id))
                                elif int(mr["confirmed"]) == 0:
                                    if member_has_role:
                                        conn.execute(
                                            "UPDATE reaction_role_member_roles "
                                            "SET confirmed = 1, pending_action = NULL, "
                                            "pending_joined_at = NULL, "
                                            "joined_at = COALESCE(?, joined_at), updated_at = ? "
                                            "WHERE member_id = ? AND role_id = ?",
                                            (joined_at, ts, src.member_id, src.role_id),
                                        )
                                    elif mr["pending_action"] is None:
                                        conn.execute(
                                            "UPDATE reaction_role_member_roles "
                                            "SET pending_action = 'add', pending_joined_at = ?, "
                                            "updated_at = ? "
                                            "WHERE member_id = ? AND role_id = ?",
                                            (joined_at, ts, src.member_id, src.role_id),
                                        )
                                        queued_grants.append((src.member_id, src.role_id))

            # 2. Grant missed opt-ins on enabled, eligible ordinary bindings.
            if (
                board.enabled
                and binding.id in eligible_binding_ids
                and not binding.require_fresh_add
            ):
                for member_id, seen_mask in observed.items():
                    if seen_mask <= 0 or member_id in existing_member_ids:
                        continue
                    if (binding.id, member_id) in touched_pairs:
                        continue
                    live_info = live_members.get(member_id)
                    if live_info is None:
                        continue
                    member_role_ids, joined_at = live_info
                    prev_mr = conn.execute(
                        "SELECT pending_action FROM reaction_role_member_roles "
                        "WHERE member_id = ? AND role_id = ?",
                        (member_id, binding.role_id),
                    ).fetchone()
                    was_remove = prev_mr is not None and prev_mr["pending_action"] == "remove"
                    res = _record_add_in_tx(
                        conn,
                        guild_id=board.guild_id,
                        binding_id=binding.id,
                        role_id=binding.role_id,
                        member_id=member_id,
                        kind_bit=seen_mask,
                        member_has_role=binding.role_id in member_role_ids,
                        member_joined_at=joined_at,
                        board_eligible_for_new=True,
                        ts=ts,
                    )
                    if was_remove and (res["action"] == "cancelled_remove" or res["needs_grant"]):
                        cancelled_removals.append((member_id, binding.role_id))
                    if res["needs_grant"]:
                        queued_grants.append((member_id, binding.role_id))

        effective_complete = (
            complete_binding_ids
            if all_complete_binding_ids is None
            else (all_complete_binding_ids | complete_binding_ids)
        )
        if all_binding_ids.issubset(effective_complete):
            board_completed = True
            conn.execute(
                "UPDATE reaction_role_boards "
                "SET needs_catchup = 0, catchup_revision = ?, updated_at = ? "
                "WHERE id = ?",
                (expected_revision, ts, board.id),
            )

    return {
        "applied": True,
        "board_completed": board_completed,
        "queued_grants": queued_grants,
        "queued_removals": queued_removals,
        "cancelled_removals": cancelled_removals,
    }


def list_rejoin_candidates(
    conn: sqlite3.Connection,
    guild_id: int | str,
    *,
    member_id: int | str | None = None,
) -> list[MemberRoleRecord]:
    """List confirmed module-owned assignments that have at least one eligible surviving source."""
    norm_guild = _normalize_id(guild_id)
    if norm_guild is None:
        return []

    params: list[Any] = [norm_guild]
    member_clause = ""
    if member_id is not None:
        norm_member = _normalize_id(member_id)
        if norm_member is None:
            return []
        member_clause = "AND mr.member_id = ? "
        params.append(norm_member)

    rows = conn.execute(
        "SELECT DISTINCT mr.* "
        "FROM reaction_role_member_roles mr "
        "JOIN reaction_role_sources s "
        "  ON s.member_id = mr.member_id AND s.role_id = mr.role_id "
        "JOIN reaction_role_bindings b ON b.id = s.binding_id "
        "JOIN reaction_role_boards bd ON bd.id = b.board_id "
        "WHERE mr.guild_id = ? "
        + member_clause
        + "AND mr.ownership = 'module' "
        "AND mr.confirmed = 1 "
        "AND mr.pending_action IS NULL "
        "AND bd.guild_id = mr.guild_id "
        "AND bd.enabled = 1 "
        "AND bd.delete_requested = 0 "
        "AND (bd.state IN ('active', 'syncing') "
        "  OR (bd.state = 'error' AND bd.applied_revision > 0)) "
        "AND bd.message_id IS NOT NULL "
        "AND bd.needs_catchup = 0 "
        "ORDER BY mr.member_id ASC, mr.role_id ASC",
        tuple(params),
    ).fetchall()
    return [_row_to_member_role(r) for r in rows]


def member_has_uncaught_sources(
    conn: sqlite3.Connection,
    guild_id: int | str,
    member_id: int | str,
) -> bool:
    """Return True if any board holding sources for ``member_id`` still awaits catch-up."""
    norm_guild = _normalize_id(guild_id)
    norm_member = _normalize_id(member_id)
    if norm_guild is None or norm_member is None:
        return False
    row = conn.execute(
        "SELECT 1 "
        "FROM reaction_role_sources s "
        "JOIN reaction_role_bindings b ON b.id = s.binding_id "
        "JOIN reaction_role_boards bd ON bd.id = b.board_id "
        "WHERE bd.guild_id = ? AND s.member_id = ? "
        "AND bd.enabled = 1 AND bd.delete_requested = 0 "
        "AND bd.message_id IS NOT NULL AND bd.needs_catchup = 1 "
        "LIMIT 1",
        (norm_guild, norm_member),
    ).fetchone()
    return row is not None


def record_rejoin_membership_observed(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    member_id: int | str,
    role_id: int | str,
    joined_at: str | None,
    now: datetime | str | None = None,
) -> bool:
    """Record the member's current membership when a confirmed module role is already held."""
    norm_guild = _normalize_id(guild_id)
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_guild is None or norm_member is None or norm_role is None or not joined_at:
        return False
    ts = _utc_iso(now)
    with transaction(conn):
        cur = conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET joined_at = ?, updated_at = ? "
            "WHERE guild_id = ? AND member_id = ? AND role_id = ? "
            "AND ownership = 'module' AND confirmed = 1 AND pending_action IS NULL "
            "AND (joined_at IS NULL OR joined_at != ?)",
            (joined_at, ts, norm_guild, norm_member, norm_role, joined_at),
        )
        return cur.rowcount > 0


def queue_rejoin_restore(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    member_id: int | str,
    role_id: int | str,
    new_joined_at: str | None,
    now: datetime | str | None = None,
) -> bool:
    """Queue a restore add if membership changed and an eligible caught-up source exists."""
    norm_guild = _normalize_id(guild_id)
    norm_member = _normalize_id(member_id)
    norm_role = _normalize_id(role_id)
    if norm_guild is None or norm_member is None or norm_role is None or not new_joined_at:
        return False

    ts = _utc_iso(now)
    with transaction(conn):
        mr = conn.execute(
            "SELECT ownership, confirmed, joined_at, pending_action "
            "FROM reaction_role_member_roles "
            "WHERE guild_id = ? AND member_id = ? AND role_id = ?",
            (norm_guild, norm_member, norm_role),
        ).fetchone()
        if mr is None:
            return False
        if (
            str(mr["ownership"]) != "module"
            or int(mr["confirmed"]) != 1
            or mr["pending_action"] is not None
        ):
            return False
        if mr["joined_at"] is not None and str(mr["joined_at"]) == new_joined_at:
            return False

        surviving = conn.execute(
            "SELECT 1 "
            "FROM reaction_role_sources s "
            "JOIN reaction_role_bindings b ON b.id = s.binding_id "
            "JOIN reaction_role_boards bd ON bd.id = b.board_id "
            "WHERE s.member_id = ? AND s.role_id = ? "
            "AND bd.guild_id = ? AND bd.enabled = 1 AND bd.delete_requested = 0 "
            "AND (bd.state IN ('active', 'syncing') "
            "  OR (bd.state = 'error' AND bd.applied_revision > 0)) "
            "AND bd.message_id IS NOT NULL "
            "AND bd.needs_catchup = 0 "
            "LIMIT 1",
            (norm_member, norm_role, norm_guild),
        ).fetchone()
        if surviving is None:
            return False

        conn.execute(
            "UPDATE reaction_role_member_roles "
            "SET pending_action = 'add', pending_joined_at = ?, updated_at = ? "
            "WHERE member_id = ? AND role_id = ?",
            (new_joined_at, ts, norm_member, norm_role),
        )
        return True
