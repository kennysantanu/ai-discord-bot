"""Reaction roles Discord cog: board reconciliation, event handling, catch-up, and rejoin restore."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any

import aiohttp
import discord
from discord.enums import ReactionType
from discord.ext import commands

from aibot import __version__
from aibot.bot.channels import publish_guild_channels
from aibot.core.logging import get_logger
from aibot.core.reaction_roles import (
    KIND_BURST,
    KIND_NORMAL,
    MAX_EMBED_TOTAL_LENGTH,
    BindingRecord,
    BoardRecord,
    StagedBinding,
    acknowledge_board_toggle,
    apply_catchup_observations,
    check_or_drop_pending_add,
    claim_board_for_apply,
    complete_board_deletion,
    emoji_key_from_discord,
    end_pending_action_missing_member,
    end_pending_action_missing_role,
    finalize_role_grant,
    finalize_role_remove,
    get_binding_by_emoji_key,
    get_board,
    get_board_by_message,
    get_member_role,
    invalidate_board,
    list_bindings,
    list_boards,
    list_pending_member_roles,
    list_rejoin_candidates,
    list_source_member_roles_for_board,
    list_sources_for_binding,
    member_has_uncaught_sources,
    parse_custom_emoji_value,
    promote_board_bindings,
    queue_rejoin_restore,
    record_confirmed_post_message,
    record_post_attempt_pre_dispatch,
    record_post_lookup_empty,
    record_reaction_add,
    record_reaction_clear,
    record_reaction_remove,
    record_rejoin_membership_observed,
    set_catalog_readiness,
    sync_guild_emojis_only,
    sync_guild_roles_and_emojis,
    update_binding_emoji_value,
    update_binding_warning,
    update_board_status,
)
from modules.reaction_roles.discord_ops import (
    ChannelAccessError,
    build_board_embed,
    build_board_embed_dict,
    check_added_bindings_nonbot_reactions,
    check_channel_permissions,
    classify_not_found,
    collect_guild_emoji_records,
    collect_guild_role_records,
    compute_history_after_snowflake,
    compute_live_board_embed_length,
    create_board_message_with_nonce,
    evaluate_role_eligibility,
    find_board_message_in_history,
    generate_nonce,
    resolve_emoji_for_discord,
)

logger = get_logger(__name__)

WORKER_INTERVAL_SECONDS = 2.0
CATALOG_REFRESH_INTERVAL_SECONDS = 60.0
DEFAULT_CATCHUP_PAGE_BUDGET = 20
DEFAULT_CATCHUP_PAGE_SIZE = 100
DEFAULT_ROLE_WRITE_BATCH_LIMIT = 10
RETRY_BACKOFF_BASE_SECONDS = 2.0
RETRY_BACKOFF_MAX_SECONDS = 60.0
BOARD_RETRY_BACKOFF_BASE_SECONDS = 4.0
BOARD_RETRY_BACKOFF_MAX_SECONDS = 60.0


@dataclass
class _ActiveScan:
    board_id: int
    scan_started_at: str
    touched_pairs: set[tuple[int, str]] = field(default_factory=set)
    removed_member_roles: set[tuple[str, str]] = field(default_factory=set)
    invalidated_bindings: set[int] = field(default_factory=set)
    invalidated_all: bool = False


@dataclass
class _BindingScanCursor:
    scan_started_at: str
    pending_groups: list[tuple[Any, int]] = field(default_factory=list)
    after_user_id: int | None = None
    observed: dict[str, int] = field(default_factory=dict)
    touched_pairs: set[tuple[int, str]] = field(default_factory=set)


@dataclass
class _CatchupProgress:
    revision: int
    message_id: str
    completed_binding_ids: set[int] = field(default_factory=set)
    in_progress_bindings: dict[int, _BindingScanCursor] = field(default_factory=dict)


def _board_allows_applied_opt_in(board: BoardRecord) -> bool:
    return board.state in ("active", "syncing") or (
        board.state == "error" and board.applied_revision > 0
    )


def _board_allows_catchup(board: BoardRecord) -> bool:
    return board.state in ("active", "paused", "syncing") or (
        board.state == "error" and board.applied_revision > 0
    )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    val = _utc_now() if dt is None else dt
    if val.tzinfo is None:
        val = val.replace(tzinfo=timezone.utc)
    else:
        val = val.astimezone(timezone.utc)
    return val.isoformat(timespec="microseconds")


def _member_joined_at_iso(member: Any) -> str | None:
    joined = getattr(member, "joined_at", None)
    if joined is None:
        return None
    if isinstance(joined, datetime):
        return _utc_iso(joined)
    return str(joined)


def _member_role_ids(member: Any) -> set[str]:
    roles = getattr(member, "roles", ()) or ()
    return {str(getattr(r, "id", "")) for r in roles if getattr(r, "id", None) is not None}


def _reaction_kind_from_payload(payload: Any) -> int:
    if bool(getattr(payload, "burst", False)):
        return KIND_BURST
    raw_type = getattr(payload, "type", None)
    if raw_type is not None:
        type_name = getattr(raw_type, "name", None)
        if type_name == "burst" or raw_type == 1 or raw_type == ReactionType.burst:
            return KIND_BURST
    return KIND_NORMAL


def _emoji_key_from_reaction(reaction: Any) -> str | None:
    emoji = getattr(reaction, "emoji", None)
    if isinstance(emoji, str):
        return emoji_key_from_discord(emoji, None)
    return emoji_key_from_discord(
        getattr(emoji, "name", None),
        getattr(emoji, "id", None),
    )


class ReactionRoles(commands.Cog):
    """Cog for managing reaction-role boards, catalogs, catch-up, and rejoin restores."""

    def __init__(
        self,
        bot: Any,
        *,
        worker_interval: float = WORKER_INTERVAL_SECONDS,
        catalog_interval: float = CATALOG_REFRESH_INTERVAL_SECONDS,
        catchup_page_budget: int = DEFAULT_CATCHUP_PAGE_BUDGET,
        catchup_page_size: int = DEFAULT_CATCHUP_PAGE_SIZE,
        role_write_batch_limit: int = DEFAULT_ROLE_WRITE_BATCH_LIMIT,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.bot = bot
        self.worker_interval = worker_interval
        self.catalog_interval = catalog_interval
        self.catchup_page_budget = catchup_page_budget
        self.catchup_page_size = catchup_page_size
        self.role_write_batch_limit = role_write_batch_limit
        self._monotonic = monotonic

        self._stop_event = asyncio.Event()
        self._worker_task: asyncio.Task[None] | None = None
        self._gateway_connected: bool = False
        self._lifecycle_sync_pending: bool = False
        self._rejoin_sweep_pending: bool = False
        self._rejoin_sweep_checked_members: set[str] = set()
        self._deferred_rejoin_members: set[str] = set()
        self._last_catalog_refresh: float = 0.0

        self._board_locks: dict[int, asyncio.Lock] = {}
        self._member_role_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._active_scans: dict[int, _ActiveScan] = {}
        self._catchup_progress: dict[int, _CatchupProgress] = {}
        self._role_write_backoff: dict[tuple[str, str], tuple[int, float]] = {}
        self._board_op_backoff: dict[tuple[int, str], tuple[int, float, int]] = {}
        self._recently_removed: set[tuple[str, str]] = set()
        self._board_error_revision: dict[int, int] = {}

    @property
    def conn(self) -> Any:
        return self.bot.conn

    @property
    def guild_id(self) -> int | None:
        cfg = getattr(self.bot, "config", None)
        gid = getattr(cfg, "guild_id", None) if cfg is not None else None
        return int(gid) if gid is not None else None

    def _board_lock(self, board_id: int) -> asyncio.Lock:
        lock = self._board_locks.get(board_id)
        if lock is None:
            lock = asyncio.Lock()
            self._board_locks[board_id] = lock
        return lock

    def _member_role_lock(self, member_id: str, role_id: str) -> asyncio.Lock:
        key = (str(member_id), str(role_id))
        lock = self._member_role_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._member_role_locks[key] = lock
        return lock

    def _get_guild(self) -> Any | None:
        gid = self.guild_id
        if gid is None:
            return None
        get_guild = getattr(self.bot, "get_guild", None)
        return get_guild(gid) if callable(get_guild) else None

    def _bot_user_id(self) -> int | None:
        user = getattr(self.bot, "user", None)
        uid = getattr(user, "id", None) if user is not None else None
        return int(uid) if uid is not None else None

    def _members_intent_status(self) -> str:
        status = getattr(self.bot, "members_intent_status", None)
        if status in ("enabled", "off", "dropped"):
            return str(status)
        if getattr(self.bot, "members_intent_enabled", False):
            return "enabled"
        return "off"

    def _is_feature_enabled(self) -> bool:
        try:
            row = self.conn.execute(
                "SELECT desired FROM features WHERE key = 'reaction_roles'"
            ).fetchone()
            if row is None:
                return True
            return bool(row["desired"])
        except Exception:
            return False

    def _is_gateway_ready(self) -> bool:
        is_closed = getattr(self.bot, "is_closed", None)
        if callable(is_closed) and is_closed():
            return False
        if not self._gateway_connected:
            return False
        is_ready = getattr(self.bot, "is_ready", None)
        return bool(is_ready()) if callable(is_ready) else True

    async def cog_load(self) -> None:
        """Start the background worker without awaiting gateway readiness."""
        self._stop_event.clear()
        is_ready = getattr(self.bot, "is_ready", None)
        if callable(is_ready) and is_ready():
            self._gateway_connected = True
            self._lifecycle_sync_pending = True
        self._worker_task = asyncio.create_task(
            self._worker_loop(),
            name="aibot-reaction-roles-worker",
        )

    async def cog_unload(self) -> None:
        """Stop background scheduling and preserve persisted state."""
        self._stop_event.set()
        task = self._worker_task
        self._worker_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    # ------------------------------------------------------------------
    # Gateway lifecycle listeners
    # ------------------------------------------------------------------

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        self._gateway_connected = True
        self._lifecycle_sync_pending = True
        await self.run_lifecycle_sync()

    @commands.Cog.listener()
    async def on_disconnect(self) -> None:
        self._gateway_connected = False
        try:
            set_catalog_readiness(
                self.conn,
                ready=False,
                guild_id=self.guild_id,
                members_intent_status=self._members_intent_status(),
                started_at=getattr(self.bot, "started_at", None),
                version=__version__,
            )
        except Exception:
            logger.exception("failed to invalidate reaction-roles catalog readiness on disconnect")

    @commands.Cog.listener()
    async def on_resumed(self) -> None:
        """Restore catalog readiness and continue interrupted work without a fresh scan/sweep."""
        self._gateway_connected = True
        self.publish_catalogs()

    @commands.Cog.listener()
    async def on_guild_emojis_update(
        self,
        guild: Any,
        before: Any,
        after: Any,
    ) -> None:
        _ = before
        if self.guild_id is None or getattr(guild, "id", None) != self.guild_id:
            return
        self.refresh_emoji_catalog(guild, emojis=after)

    @commands.Cog.listener()
    async def on_guild_channel_delete(self, channel: Any) -> None:
        guild = getattr(channel, "guild", None)
        if self.guild_id is None or getattr(guild, "id", None) != self.guild_id:
            return
        cid = str(getattr(channel, "id", ""))
        for board in list_boards(self.conn, guild_id=self.guild_id):
            if board.channel_id == cid and not board.delete_requested:
                invalidate_board(
                    self.conn,
                    board.id,
                    warning_code="channel_deleted",
                    warning_detail="The tracked Discord channel was deleted.",
                )

    @commands.Cog.listener()
    async def on_raw_message_delete(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        board = get_board_by_message(
            self.conn,
            guild_id=payload.guild_id,
            channel_id=payload.channel_id,
            message_id=payload.message_id,
        )
        if board is not None and not board.delete_requested:
            invalidate_board(
                self.conn,
                board.id,
                warning_code="message_deleted",
                warning_detail="The tracked Discord message was deleted.",
            )

    @commands.Cog.listener()
    async def on_raw_bulk_message_delete(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        for mid in getattr(payload, "message_ids", ()) or ():
            board = get_board_by_message(
                self.conn,
                guild_id=payload.guild_id,
                channel_id=payload.channel_id,
                message_id=mid,
            )
            if board is not None and not board.delete_requested:
                invalidate_board(
                    self.conn,
                    board.id,
                    warning_code="message_deleted",
                    warning_detail="The tracked Discord message was deleted.",
                )

    @commands.Cog.listener()
    async def on_member_join(self, member: Any) -> None:
        guild = getattr(member, "guild", None)
        if self.guild_id is None or getattr(guild, "id", None) != self.guild_id:
            return
        if getattr(member, "bot", False):
            return
        member_id = str(member.id)
        if member_has_uncaught_sources(self.conn, self.guild_id, member_id):
            self._deferred_rejoin_members.add(member_id)
            return
        await self.reconcile_member_rejoin(member)

    # ------------------------------------------------------------------
    # Raw reaction event listeners
    # ------------------------------------------------------------------

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        bot_uid = self._bot_user_id()
        if bot_uid is not None and getattr(payload, "user_id", None) == bot_uid:
            return
        payload_member = getattr(payload, "member", None)
        if payload_member is not None and getattr(payload_member, "bot", False):
            return

        board = get_board_by_message(
            self.conn,
            guild_id=payload.guild_id,
            channel_id=payload.channel_id,
            message_id=payload.message_id,
        )
        if board is None:
            return

        emoji = getattr(payload, "emoji", None)
        emoji_key = emoji_key_from_discord(
            getattr(emoji, "name", None),
            getattr(emoji, "id", None),
        )
        if emoji_key is None:
            return

        binding = get_binding_by_emoji_key(self.conn, board.id, emoji_key)
        if binding is None:
            return

        member_id = str(payload.user_id)
        kind_bit = _reaction_kind_from_payload(payload)

        # Guard any catch-up scan in progress synchronously before awaiting.
        scan = self._active_scans.get(board.id)
        if scan is not None:
            scan.touched_pairs.add((binding.id, member_id))
        progress = self._catchup_progress.get(board.id)
        if progress is not None:
            cursor = progress.in_progress_bindings.get(binding.id)
            if cursor is not None:
                cursor.touched_pairs.add((binding.id, member_id))

        async with self._member_role_lock(member_id, binding.role_id):
            guild = self._get_guild()
            if guild is None or getattr(guild, "unavailable", False):
                return

            member = payload_member
            pair_key = (member_id, binding.role_id)
            existing_mr = get_member_role(self.conn, member_id, binding.role_id)
            if (
                member is None
                or pair_key in self._recently_removed
                or (existing_mr is not None and existing_mr.pending_action == "remove")
            ):
                self._recently_removed.discard(pair_key)
                resolved = await self._resolve_member(guild, int(member_id))
                if resolved is not None:
                    member = resolved
            if member is None:
                return
            if getattr(member, "bot", False):
                return

            # Re-check current board & feature state inside the serialized section.
            fresh_board = get_board(self.conn, board.id, guild_id=self.guild_id)
            if fresh_board is None or fresh_board.message_id != str(payload.message_id):
                return
            fresh_binding = get_binding_by_emoji_key(self.conn, board.id, emoji_key)
            if fresh_binding is None or fresh_binding.id != binding.id:
                return

            board_eligible = (
                self._is_feature_enabled()
                and fresh_board.enabled
                and not fresh_board.delete_requested
                and _board_allows_applied_opt_in(fresh_board)
            )

            role = guild.get_role(int(fresh_binding.role_id))
            if board_eligible:
                if role is None:
                    update_binding_warning(
                        self.conn,
                        fresh_binding.id,
                        warning_code="role_missing",
                        warning_detail="Role no longer exists in Discord.",
                    )
                    board_eligible = False
                else:
                    eligible, reason = evaluate_role_eligibility(guild, role)
                    if not eligible:
                        update_binding_warning(
                            self.conn,
                            fresh_binding.id,
                            warning_code="role_ineligible",
                            warning_detail=reason,
                        )
                        board_eligible = False
                    elif fresh_binding.warning_code in ("role_ineligible", "role_missing"):
                        update_binding_warning(self.conn, fresh_binding.id, warning_code=None)

            has_role = fresh_binding.role_id in _member_role_ids(member)
            joined_at = _member_joined_at_iso(member)

            result = record_reaction_add(
                self.conn,
                guild_id=self.guild_id,
                binding_id=fresh_binding.id,
                member_id=member_id,
                kind_bit=kind_bit,
                member_has_role=has_role,
                member_joined_at=joined_at,
                board_eligible_for_new=board_eligible,
            )
            if result["action"] == "cancelled_remove":
                self._clear_role_backoff(member_id, fresh_binding.role_id)
            if result["needs_grant"]:
                await self._execute_pending_role_action_locked(
                    member_id=member_id,
                    role_id=fresh_binding.role_id,
                    member_hint=member,
                )

    @commands.Cog.listener()
    async def on_raw_reaction_remove(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        bot_uid = self._bot_user_id()
        if bot_uid is not None and getattr(payload, "user_id", None) == bot_uid:
            return

        board = get_board_by_message(
            self.conn,
            guild_id=payload.guild_id,
            channel_id=payload.channel_id,
            message_id=payload.message_id,
        )
        if board is None:
            return

        emoji = getattr(payload, "emoji", None)
        emoji_key = emoji_key_from_discord(
            getattr(emoji, "name", None),
            getattr(emoji, "id", None),
        )
        if emoji_key is None:
            return

        binding = get_binding_by_emoji_key(self.conn, board.id, emoji_key)
        if binding is None:
            return

        member_id = str(payload.user_id)
        kind_bit = _reaction_kind_from_payload(payload)

        # Record even if member currently has no source so an in-progress scan cannot resurrect it.
        scan = self._active_scans.get(board.id)
        if scan is not None:
            scan.touched_pairs.add((binding.id, member_id))
        progress = self._catchup_progress.get(board.id)
        if progress is not None:
            cursor = progress.in_progress_bindings.get(binding.id)
            if cursor is not None:
                cursor.touched_pairs.add((binding.id, member_id))

        async with self._member_role_lock(member_id, binding.role_id):
            result = record_reaction_remove(
                self.conn,
                binding_id=binding.id,
                member_id=member_id,
                kind_bit=kind_bit,
            )
            if result["needs_remove"]:
                await self._execute_pending_role_action_locked(
                    member_id=member_id,
                    role_id=binding.role_id,
                )

    @commands.Cog.listener()
    async def on_raw_reaction_clear_emoji(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        board = get_board_by_message(
            self.conn,
            guild_id=payload.guild_id,
            channel_id=payload.channel_id,
            message_id=payload.message_id,
        )
        if board is None:
            return

        emoji = getattr(payload, "emoji", None)
        emoji_key = emoji_key_from_discord(
            getattr(emoji, "name", None),
            getattr(emoji, "id", None),
        )
        if emoji_key is None:
            return

        binding = get_binding_by_emoji_key(self.conn, board.id, emoji_key)
        if binding is None:
            return

        # Invalidate any in-progress scan observations for this binding synchronously.
        scan = self._active_scans.get(board.id)
        if scan is not None:
            scan.invalidated_bindings.add(binding.id)
        progress = self._catchup_progress.get(board.id)
        if progress is not None:
            progress.completed_binding_ids.discard(binding.id)
            progress.in_progress_bindings.pop(binding.id, None)

        pairs = list_source_member_roles_for_board(
            self.conn,
            board.id,
            emoji_key=emoji_key,
        )
        queued: list[tuple[str, str]] = []
        for member_id, role_id in pairs:
            async with self._member_role_lock(member_id, role_id):
                queued.extend(
                    record_reaction_clear(
                        self.conn,
                        board_id=board.id,
                        emoji_key=emoji_key,
                        member_id=member_id,
                        role_id=role_id,
                    )
                )

        if board.enabled and not board.delete_requested and _board_allows_applied_opt_in(board):
            update_board_status(self.conn, board.id, needs_seed_repair=True)

        if queued:
            await self.drain_pending_role_writes(limit=self.role_write_batch_limit)
        if board.enabled and not board.delete_requested and _board_allows_applied_opt_in(board):
            await self._repair_board_seeds(board.id)

    @commands.Cog.listener()
    async def on_raw_reaction_clear(self, payload: Any) -> None:
        if self.guild_id is None or getattr(payload, "guild_id", None) != self.guild_id:
            return
        board = get_board_by_message(
            self.conn,
            guild_id=payload.guild_id,
            channel_id=payload.channel_id,
            message_id=payload.message_id,
        )
        if board is None:
            return

        # Invalidate all in-progress scan observations for this board synchronously.
        scan = self._active_scans.get(board.id)
        if scan is not None:
            scan.invalidated_all = True
        self._catchup_progress.pop(board.id, None)

        pairs = list_source_member_roles_for_board(self.conn, board.id)
        queued: list[tuple[str, str]] = []
        for member_id, role_id in pairs:
            async with self._member_role_lock(member_id, role_id):
                queued.extend(
                    record_reaction_clear(
                        self.conn,
                        board_id=board.id,
                        emoji_key=None,
                        member_id=member_id,
                        role_id=role_id,
                    )
                )

        if board.enabled and not board.delete_requested and _board_allows_applied_opt_in(board):
            update_board_status(self.conn, board.id, needs_seed_repair=True)

        if queued:
            await self.drain_pending_role_writes(limit=self.role_write_batch_limit)
        if board.enabled and not board.delete_requested and _board_allows_applied_opt_in(board):
            await self._repair_board_seeds(board.id)

    # ------------------------------------------------------------------
    # Catalog publishing
    # ------------------------------------------------------------------

    def publish_catalogs(self) -> bool:
        """Publish guild channels, roles, emojis, and readiness metadata."""
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return False
        roles = collect_guild_role_records(guild)
        emojis = collect_guild_emoji_records(guild)
        if roles is None or emojis is None:
            return False
        try:
            publish_guild_channels(self.conn, self.bot)
        except Exception:
            logger.exception("channel catalog publish failed during reaction-roles catalog refresh")
        sync_guild_roles_and_emojis(
            self.conn,
            guild.id,
            roles,
            emojis,
            members_intent_status=self._members_intent_status(),
            ready=True,
            started_at=getattr(self.bot, "started_at", None),
            version=__version__,
        )
        self._last_catalog_refresh = self._monotonic()
        self._sync_custom_emoji_binding_metadata(guild)
        return True

    def refresh_emoji_catalog(self, guild: Any, *, emojis: Any = None) -> None:
        """Refresh ``guild_emojis`` and update custom emoji binding display metadata/warnings."""
        if emojis is not None:
            emoji_list = list(emojis)
        else:
            emoji_list = list(getattr(guild, "emojis", ()) or ())
        records = collect_guild_emoji_records(
            type("_GuildSlice", (), {"unavailable": False, "emojis": emoji_list})()
        )
        if records is None:
            return
        sync_guild_emojis_only(self.conn, guild.id, records)
        self._sync_custom_emoji_binding_metadata(guild, emoji_list=emoji_list)

    def _sync_custom_emoji_binding_metadata(
        self,
        guild: Any,
        *,
        emoji_list: list[Any] | None = None,
    ) -> None:
        gid = self.guild_id
        if gid is None:
            return
        live_emojis = (
            emoji_list if emoji_list is not None else list(getattr(guild, "emojis", ()) or ())
        )
        by_id = {str(e.id): e for e in live_emojis if getattr(e, "id", None) is not None}
        for board in list_boards(self.conn, guild_id=gid):
            for binding in list_bindings(self.conn, board.id):
                parsed = parse_custom_emoji_value(binding.emoji_value)
                if parsed is None:
                    continue
                _stored_name, eid = parsed
                live = by_id.get(eid)
                if live is None:
                    update_binding_warning(
                        self.conn,
                        binding.id,
                        warning_code="emoji_unavailable",
                        warning_detail="Custom emoji was deleted from this server.",
                    )
                    continue
                available = bool(getattr(live, "available", True))
                is_usable_fn = getattr(live, "is_usable", None)
                usable = bool(is_usable_fn()) if callable(is_usable_fn) else available
                new_val = f"{live.name}:{eid}"
                if new_val != binding.emoji_value:
                    update_binding_emoji_value(self.conn, binding.id, emoji_value=new_val)
                if not available or not usable:
                    update_binding_warning(
                        self.conn,
                        binding.id,
                        warning_code="emoji_unavailable",
                        warning_detail="Custom emoji is unavailable or restricted.",
                    )
                elif binding.warning_code == "emoji_unavailable":
                    update_binding_warning(self.conn, binding.id, warning_code=None)

    # ------------------------------------------------------------------
    # Periodic worker & lifecycle orchestration
    # ------------------------------------------------------------------

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._is_gateway_ready() and self._is_feature_enabled():
                    if self._lifecycle_sync_pending:
                        await self.run_lifecycle_sync()
                    else:
                        await self.run_worker_pass()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("reaction-roles worker iteration failed")

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.worker_interval)
                return
            except asyncio.TimeoutError:
                continue

    async def run_lifecycle_sync(self) -> None:
        """Run READY / module-enable catalog refresh, board catch-up, and rejoin sweep."""
        if not self._is_gateway_ready() or not self._is_feature_enabled():
            return
        self._lifecycle_sync_pending = False
        self._board_op_backoff.clear()
        self._catchup_progress.clear()
        self.publish_catalogs()

        gid = self.guild_id
        if gid is None:
            return
        for board in list_boards(self.conn, guild_id=gid):
            if (
                board.message_id is not None
                and not board.delete_requested
                and _board_allows_catchup(board)
            ):
                update_board_status(self.conn, board.id, needs_catchup=True)

        self._rejoin_sweep_pending = True
        self._rejoin_sweep_checked_members.clear()
        await self.run_worker_pass()

    async def run_worker_pass(self) -> None:
        """Execute one bounded worker pass: catalog refresh, boards, catch-up, role writes, sweep."""
        if not self._is_gateway_ready() or not self._is_feature_enabled():
            return
        gid = self.guild_id
        if gid is None:
            return

        now_mono = self._monotonic()
        if now_mono - self._last_catalog_refresh >= self.catalog_interval:
            self.publish_catalogs()

        boards = list_boards(self.conn, guild_id=gid)
        for board in boards:
            if not self._is_gateway_ready():
                return
            await self.reconcile_board(board.id)

        await self.drain_pending_role_writes(limit=self.role_write_batch_limit)

        # Drain deferred on_member_join restores whose sources are now caught up.
        if self._deferred_rejoin_members:
            guild = self._get_guild()
            if guild is not None and not getattr(guild, "unavailable", False):
                for mid in list(self._deferred_rejoin_members):
                    if member_has_uncaught_sources(self.conn, gid, mid):
                        continue
                    self._deferred_rejoin_members.discard(mid)
                    member = await self._resolve_member(guild, int(mid))
                    if member is not None:
                        await self.reconcile_member_rejoin(member)

        # Run recorded-candidate rejoin sweep per member as each member's boards catch up.
        if self._rejoin_sweep_pending:
            await self.run_rejoin_sweep(checked_members=self._rejoin_sweep_checked_members)
            still_catching_up = any(
                b.needs_catchup
                and not b.delete_requested
                and b.message_id is not None
                and _board_allows_catchup(b)
                for b in list_boards(self.conn, guild_id=gid)
            )
            if not still_catching_up:
                self._rejoin_sweep_pending = False
                self._rejoin_sweep_checked_members.clear()

    # ------------------------------------------------------------------
    # Board reconciliation (post, recovery, edit, toggle, seed, delete)
    # ------------------------------------------------------------------

    async def _resolve_channel(self, guild: Any, channel_id: str) -> tuple[Any | None, str | None]:
        """Return ``(channel, error_kind)`` where ``error_kind`` is ``'deleted'`` or ``'error'``."""
        cid = int(channel_id)
        ch = guild.get_channel(cid) if hasattr(guild, "get_channel") else None
        if ch is not None:
            return (ch, None)
        fetch_ch = getattr(guild, "fetch_channel", None)
        if callable(fetch_ch):
            try:
                ch = await fetch_ch(cid)
                return (ch, None)
            except discord.NotFound as exc:
                if classify_not_found(exc) == "channel":
                    return (None, "deleted")
                return (None, "error")
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                return (None, "error")
        return (None, "error")

    async def _resolve_member(self, guild: Any, user_id: int) -> Any | None:
        member = guild.get_member(user_id) if hasattr(guild, "get_member") else None
        if member is not None:
            return member
        fetch_member = getattr(guild, "fetch_member", None)
        if callable(fetch_member):
            try:
                return await fetch_member(user_id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                return None
        return None

    async def _resolve_role(self, guild: Any, role_id: int) -> tuple[Any | None, bool]:
        """Return ``(role, confirmed_missing)`` without ever fabricating an unchecked role."""
        role = guild.get_role(role_id) if hasattr(guild, "get_role") else None
        if role is not None:
            return (role, False)
        fetch_roles = getattr(guild, "fetch_roles", None)
        if callable(fetch_roles):
            try:
                roles = await fetch_roles()
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                return (None, False)
            for fetched in roles or ():
                if getattr(fetched, "id", None) == role_id:
                    return (fetched, False)
            return (None, True)
        return (None, False)

    def _is_board_op_backed_off(
        self,
        board_id: int,
        op: str,
        *,
        revision: int,
        has_pending_retry: bool = False,
    ) -> bool:
        if has_pending_retry:
            return False
        entry = self._board_op_backoff.get((board_id, op))
        if entry is None:
            return False
        _attempts, retry_after, recorded_rev = entry
        if recorded_rev != revision:
            self._board_op_backoff.pop((board_id, op), None)
            return False
        return self._monotonic() < retry_after

    def _record_board_op_backoff(self, board_id: int, op: str, *, revision: int) -> None:
        key = (board_id, op)
        prev = self._board_op_backoff.get(key)
        attempts = (prev[0] + 1) if (prev is not None and prev[2] == revision) else 1
        delay = min(
            BOARD_RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)),
            BOARD_RETRY_BACKOFF_MAX_SECONDS,
        )
        self._board_op_backoff[key] = (attempts, self._monotonic() + delay, revision)

    def _clear_board_op_backoff(self, board_id: int, op: str | None = None) -> None:
        if op is None:
            for key in [k for k in self._board_op_backoff if k[0] == board_id]:
                self._board_op_backoff.pop(key, None)
        else:
            self._board_op_backoff.pop((board_id, op), None)

    def _validate_live_staged_bindings(
        self,
        guild: Any,
        bindings: tuple[StagedBinding, ...],
    ) -> tuple[bool, str | None]:
        for item in bindings:
            role = guild.get_role(int(item.role_id))
            if role is None:
                return (False, f"Role {item.role_id} was not found in this server.")
            eligible, reason = evaluate_role_eligibility(guild, role)
            if not eligible:
                return (False, reason or f"Role {role.name} is not eligible.")
            parsed = parse_custom_emoji_value(item.emoji_value)
            if parsed is not None:
                _name, eid = parsed
                live = next(
                    (e for e in (getattr(guild, "emojis", ()) or ()) if str(e.id) == eid),
                    None,
                )
                if live is None:
                    return (False, f"Custom emoji {item.emoji_value} was not found in this server.")
                available = bool(getattr(live, "available", True))
                is_usable_fn = getattr(live, "is_usable", None)
                usable = bool(is_usable_fn()) if callable(is_usable_fn) else available
                if not available or not usable:
                    return (False, f"Custom emoji {live.name} is unavailable or restricted.")
        return (True, None)

    def _validate_live_staged_embed_length(
        self,
        guild: Any,
        board: BoardRecord,
    ) -> tuple[bool, str | None]:
        if board.staged_edit is None:
            return (True, None)
        embed_total = compute_live_board_embed_length(
            title=board.staged_edit.title,
            description=board.staged_edit.description,
            bindings=board.staged_edit.bindings,
            guild=guild,
            create_key=board.create_key,
        )
        if embed_total > MAX_EMBED_TOTAL_LENGTH:
            return (
                False,
                f"Total embed length ({embed_total} characters) exceeds Discord's "
                f"{MAX_EMBED_TOTAL_LENGTH}-character limit. Shorten the title or description.",
            )
        return (True, None)

    async def reconcile_board(self, board_id: int) -> None:
        """Reconcile desired state, message lifecycle, seeds, and catch-up for one board."""
        async with self._board_lock(board_id):
            board = get_board(self.conn, board_id, guild_id=self.guild_id)
            if board is None:
                return

            if board.delete_requested:
                await self._reconcile_board_delete(board)
                return

            if board.message_id is None:
                await self._reconcile_board_post(board)
                return

            if board.has_pending_edit:
                promoted = await self._reconcile_board_edit(board)
                if promoted:
                    return
                board = get_board(self.conn, board_id, guild_id=self.guild_id)
                if board is None or board.delete_requested or board.state == "invalid":
                    return
            elif board.revision != board.applied_revision:
                was_enabled = board.enabled
                acked = acknowledge_board_toggle(
                    self.conn,
                    board.id,
                    board.revision,
                    schedule_catchup=was_enabled,
                    retry_acked_id=board.retry_request_id,
                )
                if acked and was_enabled:
                    self._rejoin_sweep_pending = True
                    self._rejoin_sweep_checked_members.clear()
                board = get_board(self.conn, board_id, guild_id=self.guild_id)
                if board is None:
                    return
            elif board.has_pending_retry and board.state == "error":
                # Explicit retry on an existing-message board with no pending edit (e.g. seed repair).
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=board.revision,
                    state="active" if board.enabled else "paused",
                    warning_code=None,
                    warning_detail=None,
                    retry_acked_id=board.retry_request_id,
                )
                self._clear_board_op_backoff(board.id)
                board = get_board(self.conn, board_id, guild_id=self.guild_id)
                if board is None:
                    return

            if (
                board.needs_seed_repair
                and board.state not in ("invalid", "deleting")
                and board.applied_revision > 0
            ):
                await self._repair_board_seeds_locked(board)
                board = get_board(self.conn, board_id, guild_id=self.guild_id)
                if board is None:
                    return

            if board.needs_catchup and _board_allows_catchup(board):
                await self.run_board_catchup(board.id)

    async def _reconcile_board_delete(self, board: BoardRecord) -> None:
        if board.state == "error" and not board.has_pending_retry:
            return
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return
        bot_uid = self._bot_user_id()
        if bot_uid is None:
            return

        if not claim_board_for_apply(
            self.conn,
            board.id,
            board.revision,
            new_state="deleting",
            for_deletion=True,
        ):
            return

        try:
            message_id = board.message_id
            # Resolve any uncertain create through history first.
            if message_id is None and board.post_attempt_state == "uncertain" and board.post_history_after:
                channel, ch_err = await self._resolve_channel(guild, board.channel_id)
                if ch_err == "deleted":
                    complete_board_deletion(self.conn, board.id)
                    return
                if channel is None:
                    update_board_status(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        state="error",
                        warning_code="delete_channel_unavailable",
                        warning_detail="Channel is currently inaccessible; retry deletion once access is restored.",
                        retry_acked_id=board.retry_request_id,
                    )
                    return
                try:
                    found = await find_board_message_in_history(
                        channel,
                        bot_member=guild.me,
                        bot_user_id=bot_uid,
                        create_key=board.create_key,
                        history_after=board.post_history_after,
                    )
                except (ChannelAccessError, discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                    update_board_status(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        state="error",
                        warning_code="delete_history_unavailable",
                        warning_detail=f"Cannot verify prior post in channel history before deleting: {exc}",
                        retry_acked_id=board.retry_request_id,
                    )
                    return
                if found is None:
                    complete_board_deletion(self.conn, board.id)
                    return
                record_confirmed_post_message(self.conn, board.id, message_id=found.id)
                message_id = str(found.id)

            if message_id is None:
                complete_board_deletion(self.conn, board.id)
                return

            channel, ch_err = await self._resolve_channel(guild, board.channel_id)
            if ch_err == "deleted":
                complete_board_deletion(self.conn, board.id)
                return
            if channel is None:
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=board.revision,
                    state="error",
                    warning_code="delete_channel_unavailable",
                    warning_detail="Channel is currently inaccessible; retry deletion once access is restored.",
                    retry_acked_id=board.retry_request_id,
                )
                return

            try:
                msg = await channel.fetch_message(int(message_id))
            except discord.NotFound as exc:
                if classify_not_found(exc) in ("message", "channel"):
                    complete_board_deletion(self.conn, board.id)
                    return
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=board.revision,
                    state="error",
                    warning_code="delete_failed",
                    warning_detail="Could not confirm message deletion.",
                    retry_acked_id=board.retry_request_id,
                )
                return
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=board.revision,
                    state="error",
                    warning_code="delete_failed",
                    warning_detail=f"Failed to fetch board message for deletion: {exc}",
                    retry_acked_id=board.retry_request_id,
                )
                return

            author = getattr(msg, "author", None)
            if author is not None and getattr(author, "id", None) == bot_uid:
                try:
                    await msg.delete()
                except discord.NotFound as exc:
                    if classify_not_found(exc) not in ("message", "channel"):
                        update_board_status(
                            self.conn,
                            board.id,
                            expected_revision=board.revision,
                            state="error",
                            warning_code="delete_failed",
                            warning_detail="Unexpected 404 deleting board message.",
                            retry_acked_id=board.retry_request_id,
                        )
                        return
                except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                    update_board_status(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        state="error",
                        warning_code="delete_failed",
                        warning_detail=f"Could not delete Discord message: {exc}",
                        retry_acked_id=board.retry_request_id,
                    )
                    return

            complete_board_deletion(self.conn, board.id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            update_board_status(
                self.conn,
                board.id,
                expected_revision=board.revision,
                state="error",
                warning_code="delete_unexpected_error",
                warning_detail=f"Unexpected error while deleting board: {exc}",
                retry_acked_id=board.retry_request_id,
            )
            raise

    async def _reconcile_board_post(self, board: BoardRecord) -> None:
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return
        bot_uid = self._bot_user_id()
        if bot_uid is None or board.staged_edit is None:
            return

        # Handle uncertain prior post via history recovery BEFORE any re-post.
        if board.post_attempt_state == "uncertain" and board.post_history_after:
            if self._is_board_op_backed_off(
                board.id,
                "post_recovery",
                revision=board.revision,
                has_pending_retry=board.has_pending_retry,
            ):
                return
            promoted = False
            try:
                channel, ch_err = await self._resolve_channel(guild, board.channel_id)
                if ch_err == "deleted":
                    self._clear_board_op_backoff(board.id, "post_recovery")
                    invalidate_board(
                        self.conn,
                        board.id,
                        warning_code="channel_deleted",
                        warning_detail="The target Discord channel was deleted.",
                    )
                    return
                if channel is None:
                    self._record_board_op_backoff(board.id, "post_recovery", revision=board.revision)
                    update_board_status(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        state="error",
                        warning_code="history_unavailable",
                        warning_detail="Channel is inaccessible for post recovery.",
                        retry_acked_id=board.retry_request_id,
                    )
                    return

                try:
                    found = await find_board_message_in_history(
                        channel,
                        bot_member=guild.me,
                        bot_user_id=bot_uid,
                        create_key=board.create_key,
                        history_after=board.post_history_after,
                    )
                except (ChannelAccessError, discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                    self._record_board_op_backoff(board.id, "post_recovery", revision=board.revision)
                    update_board_status(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        state="error",
                        warning_code="history_unavailable",
                        warning_detail=f"Cannot verify prior post in channel history: {exc}",
                        retry_acked_id=board.retry_request_id,
                    )
                    return

                self._clear_board_op_backoff(board.id, "post_recovery")
                if found is not None:
                    record_confirmed_post_message(self.conn, board.id, message_id=found.id)
                    refreshed = get_board(self.conn, board.id, guild_id=self.guild_id)
                    if refreshed is None or refreshed.delete_requested:
                        return
                    if refreshed.revision == board.revision and refreshed.staged_edit is not None:
                        promoted, _ = promote_board_bindings(
                            self.conn,
                            refreshed.id,
                            refreshed.revision,
                            staged_bindings=refreshed.staged_edit.bindings,
                            existing_nonbot_emoji_keys=(),
                            retry_acked_id=refreshed.retry_request_id,
                        )
                else:
                    # Authorized complete lookup found no match -> mark lookup_empty and stop.
                    # Explicit Retry is required to dispatch a new POST with a new nonce.
                    record_post_lookup_empty(
                        self.conn,
                        board.id,
                        expected_revision=board.revision,
                        retry_acked_id=board.retry_request_id,
                    )
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_board_op_backoff(board.id, "post_recovery", revision=board.revision)
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=board.revision,
                    state="error",
                    warning_code="post_unexpected_error",
                    warning_detail=f"Unexpected error during post recovery: {exc}",
                    retry_acked_id=board.retry_request_id,
                )
                raise

            if promoted:
                updated = get_board(self.conn, board.id, guild_id=self.guild_id)
                if updated is not None:
                    await self._repair_board_seeds_locked(updated)
                    await self.run_board_catchup(updated.id)
            return

        # After lookup_empty, only explicit Retry authorizes a new POST.
        if board.post_attempt_state == "lookup_empty" and not board.has_pending_retry:
            return
        # After pre-dispatch error, wait for explicit Retry or newer revision.
        if (
            board.post_attempt_state is None
            and board.state == "error"
            and not board.has_pending_retry
            and self._board_error_revision.get(board.id) == board.revision
        ):
            return

        expected_revision = board.revision
        dispatched = False
        promoted = False
        try:
            # Validate live channel, permissions, roles, emoji, and embed length BEFORE persisting post attempt.
            channel, ch_err = await self._resolve_channel(guild, board.channel_id)
            if ch_err == "deleted":
                invalidate_board(
                    self.conn,
                    board.id,
                    warning_code="channel_deleted",
                    warning_detail="The target Discord channel was deleted.",
                )
                return
            if channel is None:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="channel_unavailable",
                    warning_detail="Channel is currently inaccessible.",
                    retry_acked_id=board.retry_request_id,
                )
                return

            missing_perms = check_channel_permissions(
                channel,
                guild.me,
                ("view_channel", "send_messages", "embed_links"),
            )
            if missing_perms:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="missing_permissions",
                    warning_detail=f"Missing channel permission(s): {', '.join(missing_perms)}.",
                    retry_acked_id=board.retry_request_id,
                )
                return

            valid_bindings, binding_err = self._validate_live_staged_bindings(
                guild, board.staged_edit.bindings
            )
            if not valid_bindings:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="invalid_bindings",
                    warning_detail=binding_err,
                    retry_acked_id=board.retry_request_id,
                )
                return

            valid_len, len_err = self._validate_live_staged_embed_length(guild, board)
            if not valid_len:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="embed_too_long",
                    warning_detail=len_err,
                    retry_acked_id=board.retry_request_id,
                )
                return

            self._board_error_revision.pop(board.id, None)

            history_after = compute_history_after_snowflake()
            nonce = generate_nonce()
            if not record_post_attempt_pre_dispatch(
                self.conn,
                board.id,
                expected_revision,
                history_after=history_after,
                nonce=nonce,
                retry_acked_id=board.retry_request_id,
            ):
                return
            dispatched = True

            embed_dict = build_board_embed_dict(
                title=board.staged_edit.title,
                description=board.staged_edit.description,
                bindings=board.staged_edit.bindings,
                guild=guild,
                create_key=board.create_key,
            )
            try:
                message_id = await create_board_message_with_nonce(
                    self.bot,
                    board.channel_id,
                    embed_dict=embed_dict,
                    nonce=nonce,
                )
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="post_uncertain",
                    warning_detail=f"Message post did not complete cleanly: {exc}",
                )
                return

            # Record confirmed message ID even if desired revision changed in flight.
            record_confirmed_post_message(self.conn, board.id, message_id=message_id)

            refreshed = get_board(self.conn, board.id, guild_id=self.guild_id)
            if refreshed is None or refreshed.delete_requested:
                return
            if refreshed.revision != expected_revision:
                # Desired revision changed during POST; let the next pass reconcile cleanly.
                return

            promoted, _ = promote_board_bindings(
                self.conn,
                board.id,
                expected_revision,
                staged_bindings=board.staged_edit.bindings,
                existing_nonbot_emoji_keys=(),
                needs_seed_repair=True,
                retry_acked_id=board.retry_request_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if dispatched:
                self._record_board_op_backoff(board.id, "post_recovery", revision=expected_revision)
            else:
                self._board_error_revision[board.id] = expected_revision
            update_board_status(
                self.conn,
                board.id,
                expected_revision=expected_revision,
                state="error",
                warning_code="post_unexpected_error",
                warning_detail=f"Unexpected error while posting board: {exc}",
                retry_acked_id=board.retry_request_id,
            )
            raise

        if promoted:
            updated = get_board(self.conn, board.id, guild_id=self.guild_id)
            if updated is not None:
                await self._repair_board_seeds_locked(updated)
                await self.run_board_catchup(updated.id)

    async def _reconcile_board_edit(self, board: BoardRecord) -> bool:
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return False
        bot_uid = self._bot_user_id()
        if bot_uid is None or board.staged_edit is None or board.message_id is None:
            return False

        if (
            board.state == "error"
            and not board.has_pending_retry
            and self._board_error_revision.get(board.id) == board.revision
        ):
            return False

        expected_revision = board.revision
        if not claim_board_for_apply(
            self.conn,
            board.id,
            expected_revision,
            new_state="syncing",
            for_deletion=False,
        ):
            return False

        try:
            channel, ch_err = await self._resolve_channel(guild, board.channel_id)
            if ch_err == "deleted":
                invalidate_board(
                    self.conn,
                    board.id,
                    warning_code="channel_deleted",
                    warning_detail="The tracked Discord channel was deleted.",
                )
                return False
            if channel is None:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="channel_unavailable",
                    warning_detail="Channel is currently inaccessible.",
                    retry_acked_id=board.retry_request_id,
                )
                return False

            missing_perms = check_channel_permissions(
                channel,
                guild.me,
                ("view_channel", "send_messages", "embed_links"),
            )
            if missing_perms:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="missing_permissions",
                    warning_detail=f"Missing channel permission(s): {', '.join(missing_perms)}.",
                    retry_acked_id=board.retry_request_id,
                )
                return False

            valid_bindings, binding_err = self._validate_live_staged_bindings(
                guild, board.staged_edit.bindings
            )
            if not valid_bindings:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="invalid_bindings",
                    warning_detail=binding_err,
                    retry_acked_id=board.retry_request_id,
                )
                return False

            valid_len, len_err = self._validate_live_staged_embed_length(guild, board)
            if not valid_len:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="embed_too_long",
                    warning_detail=len_err,
                    retry_acked_id=board.retry_request_id,
                )
                return False

            try:
                message = await channel.fetch_message(int(board.message_id))
            except discord.NotFound as exc:
                if classify_not_found(exc) in ("message", "channel"):
                    invalidate_board(
                        self.conn,
                        board.id,
                        warning_code="message_deleted",
                        warning_detail="The tracked Discord message was deleted.",
                    )
                    return False
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="edit_failed",
                    warning_detail="Could not fetch tracked message.",
                    retry_acked_id=board.retry_request_id,
                )
                return False
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="edit_failed",
                    warning_detail=f"Could not fetch tracked message: {exc}",
                    retry_acked_id=board.retry_request_id,
                )
                return False

            # Identify newly added bindings (not currently bound) and check existing non-bot reactions.
            current_keys = {b.emoji_key for b in list_bindings(self.conn, board.id)}
            added_keys = {
                b.emoji_key for b in board.staged_edit.bindings if b.emoji_key not in current_keys
            }
            try:
                existing_nonbot_keys = await check_added_bindings_nonbot_reactions(
                    message,
                    bot_user_id=bot_uid,
                    added_emoji_keys=added_keys,
                )
            except (
                discord.Forbidden,
                discord.HTTPException,
                asyncio.TimeoutError,
                OSError,
                aiohttp.ClientError,
            ) as exc:
                # Treat incomplete promotion-time check as a retryable failure before promotion.
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="reaction_check_failed",
                    warning_detail=f"Could not verify existing reactions before updating bindings: {exc}",
                    retry_acked_id=board.retry_request_id,
                )
                return False

            embed = build_board_embed(
                title=board.staged_edit.title,
                description=board.staged_edit.description,
                bindings=board.staged_edit.bindings,
                guild=guild,
                create_key=board.create_key,
            )
            try:
                await message.edit(embed=embed, allowed_mentions=discord.AllowedMentions.none())
            except discord.NotFound as exc:
                if classify_not_found(exc) in ("message", "channel"):
                    invalidate_board(
                        self.conn,
                        board.id,
                        warning_code="message_deleted",
                        warning_detail="The tracked Discord message was deleted.",
                    )
                    return False
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="edit_failed",
                    warning_detail="Failed to edit tracked message.",
                    retry_acked_id=board.retry_request_id,
                )
                return False
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                self._board_error_revision[board.id] = expected_revision
                update_board_status(
                    self.conn,
                    board.id,
                    expected_revision=expected_revision,
                    state="error",
                    warning_code="edit_failed",
                    warning_detail=f"Failed to edit tracked message: {exc}",
                    retry_acked_id=board.retry_request_id,
                )
                return False

            # Re-check revision atomically inside promote_board_bindings.
            promoted, _obsolete = promote_board_bindings(
                self.conn,
                board.id,
                expected_revision,
                staged_bindings=board.staged_edit.bindings,
                existing_nonbot_emoji_keys=existing_nonbot_keys,
                needs_seed_repair=True,
                retry_acked_id=board.retry_request_id,
            )
            if not promoted:
                # Superseded by a newer Save, Pause, or Delete while edit was in flight.
                return False
            self._board_error_revision.pop(board.id, None)
            self._clear_board_op_backoff(board.id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._board_error_revision[board.id] = expected_revision
            update_board_status(
                self.conn,
                board.id,
                expected_revision=expected_revision,
                state="error",
                warning_code="edit_unexpected_error",
                warning_detail=f"Unexpected error while applying board edit: {exc}",
                retry_acked_id=board.retry_request_id,
            )
            raise

        updated = get_board(self.conn, board.id, guild_id=self.guild_id)
        if updated is not None:
            await self._repair_board_seeds_locked(updated, message_hint=message)
            # Run catch-up for every applied revision even if seeding needs repair.
            await self.run_board_catchup(updated.id)
        return True

    async def _repair_board_seeds(self, board_id: int) -> None:
        async with self._board_lock(board_id):
            board = get_board(self.conn, board_id, guild_id=self.guild_id)
            if board is None or board.delete_requested or board.message_id is None:
                return
            await self._repair_board_seeds_locked(board)

    async def _repair_board_seeds_locked(
        self,
        board: BoardRecord,
        *,
        message_hint: Any | None = None,
    ) -> bool:
        if self._is_board_op_backed_off(
            board.id,
            "seed_repair",
            revision=board.revision,
            has_pending_retry=board.has_pending_retry,
        ):
            return False

        guild = self._get_guild()
        bot_uid = self._bot_user_id()
        if guild is None or bot_uid is None or board.message_id is None:
            return False

        channel, ch_err = await self._resolve_channel(guild, board.channel_id)
        if ch_err == "deleted":
            self._clear_board_op_backoff(board.id, "seed_repair")
            invalidate_board(
                self.conn,
                board.id,
                warning_code="channel_deleted",
                warning_detail="The tracked Discord channel was deleted.",
            )
            return False
        if channel is None:
            self._record_board_op_backoff(board.id, "seed_repair", revision=board.revision)
            update_board_status(
                self.conn,
                board.id,
                needs_seed_repair=True,
                warning_code="seed_repair_pending",
                warning_detail="Channel is inaccessible; reaction seeding will retry.",
                retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
            )
            return False

        message = message_hint
        if message is None:
            try:
                message = await channel.fetch_message(int(board.message_id))
            except discord.NotFound as exc:
                if classify_not_found(exc) in ("message", "channel"):
                    self._clear_board_op_backoff(board.id, "seed_repair")
                    invalidate_board(
                        self.conn,
                        board.id,
                        warning_code="message_deleted",
                        warning_detail="The tracked Discord message was deleted.",
                    )
                else:
                    self._record_board_op_backoff(board.id, "seed_repair", revision=board.revision)
                return False
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                self._record_board_op_backoff(board.id, "seed_repair", revision=board.revision)
                update_board_status(
                    self.conn,
                    board.id,
                    needs_seed_repair=True,
                    warning_code="seed_repair_pending",
                    warning_detail="Could not fetch message to verify reaction seeds.",
                    retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
                )
                return False

        # 1. Remove obsolete bot seeds only (preserving member reactions).
        remaining_obsolete: list[str] = []
        had_failure = False
        failure_detail: str | None = None
        for emoji_val in board.obsolete_seeds:
            target_emoji = resolve_emoji_for_discord(emoji_val, guild)
            try:
                await message.remove_reaction(target_emoji, guild.me)
            except discord.NotFound:
                pass
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                remaining_obsolete.append(emoji_val)
                had_failure = True
                failure_detail = f"Failed to remove obsolete reaction seed: {exc}"

        # 2. Add missing bot seeds in binding order.
        existing_bot_keys: set[str] = set()
        for reaction in getattr(message, "reactions", ()) or ():
            if getattr(reaction, "me", False):
                rk = _emoji_key_from_reaction(reaction)
                if rk is not None:
                    existing_bot_keys.add(rk)

        missing_seed_perms = check_channel_permissions(
            channel,
            guild.me,
            ("view_channel", "read_message_history", "add_reactions"),
        )
        bindings = list_bindings(self.conn, board.id)
        if missing_seed_perms:
            had_failure = True
            failure_detail = f"Missing permission(s) to seed reactions: {', '.join(missing_seed_perms)}."
        else:
            for binding in bindings:
                if binding.emoji_key in existing_bot_keys:
                    continue
                target_emoji = resolve_emoji_for_discord(binding.emoji_value, guild)
                try:
                    await message.add_reaction(target_emoji)
                except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError) as exc:
                    had_failure = True
                    failure_detail = f"Failed to seed reaction {binding.emoji_value}: {exc}"

        if had_failure:
            self._record_board_op_backoff(board.id, "seed_repair", revision=board.revision)
            update_board_status(
                self.conn,
                board.id,
                obsolete_seeds=remaining_obsolete,
                needs_seed_repair=True,
                warning_code="seed_repair_pending",
                warning_detail=failure_detail,
                retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
            )
            return False

        self._clear_board_op_backoff(board.id, "seed_repair")
        update_board_status(
            self.conn,
            board.id,
            obsolete_seeds=[],
            needs_seed_repair=False,
            warning_code=None if board.warning_code == "seed_repair_pending" else board.warning_code,
            warning_detail=(
                None if board.warning_code == "seed_repair_pending" else board.warning_detail
            ),
            retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
        )
        return True

    # ------------------------------------------------------------------
    # Catch-up scan
    # ------------------------------------------------------------------

    async def run_board_catchup(self, board_id: int) -> bool:
        """Scan tracked message reactions (normal + burst) and reconcile sources/opt-ins."""
        board = get_board(self.conn, board_id, guild_id=self.guild_id)
        if (
            board is None
            or board.message_id is None
            or board.delete_requested
            or not _board_allows_catchup(board)
        ):
            return False

        if self._is_board_op_backed_off(
            board.id,
            "catchup",
            revision=board.revision,
            has_pending_retry=board.has_pending_retry,
        ):
            return False

        guild = self._get_guild()
        bot_uid = self._bot_user_id()
        if guild is None or getattr(guild, "unavailable", False) or bot_uid is None:
            return False

        channel, ch_err = await self._resolve_channel(guild, board.channel_id)
        if ch_err == "deleted":
            self._clear_board_op_backoff(board.id, "catchup")
            self._catchup_progress.pop(board.id, None)
            invalidate_board(
                self.conn,
                board.id,
                warning_code="channel_deleted",
                warning_detail="The tracked Discord channel was deleted.",
            )
            return False
        if channel is None:
            self._record_board_op_backoff(board.id, "catchup", revision=board.revision)
            if board.has_pending_retry:
                update_board_status(
                    self.conn,
                    board.id,
                    retry_acked_id=board.retry_request_id,
                )
            return False

        missing_perms = check_channel_permissions(
            channel, guild.me, ("view_channel", "read_message_history")
        )
        if missing_perms:
            self._record_board_op_backoff(board.id, "catchup", revision=board.revision)
            update_board_status(
                self.conn,
                board.id,
                warning_code="catchup_missing_permissions",
                warning_detail=f"Missing permission(s) for reaction catch-up: {', '.join(missing_perms)}.",
                retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
            )
            return False

        progress = self._catchup_progress.get(board.id)
        if (
            progress is None
            or progress.revision != board.revision
            or progress.message_id != board.message_id
        ):
            progress = _CatchupProgress(
                revision=board.revision,
                message_id=board.message_id,
            )
            self._catchup_progress[board.id] = progress

        # Stamp scan start BEFORE fetching the message!
        scan_started_at = _utc_iso()
        scan = _ActiveScan(board_id=board.id, scan_started_at=scan_started_at)
        self._active_scans[board.id] = scan

        try:
            try:
                message = await channel.fetch_message(int(board.message_id))
            except discord.NotFound as exc:
                if classify_not_found(exc) in ("message", "channel"):
                    self._clear_board_op_backoff(board.id, "catchup")
                    self._catchup_progress.pop(board.id, None)
                    invalidate_board(
                        self.conn,
                        board.id,
                        warning_code="message_deleted",
                        warning_detail="The tracked Discord message was deleted.",
                    )
                else:
                    self._record_board_op_backoff(board.id, "catchup", revision=board.revision)
                return False
            except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                self._record_board_op_backoff(board.id, "catchup", revision=board.revision)
                if board.has_pending_retry:
                    update_board_status(
                        self.conn,
                        board.id,
                        retry_acked_id=board.retry_request_id,
                    )
                return False

            bindings = list_bindings(self.conn, board.id)
            reactions_by_key: dict[str, Any] = {}
            for reaction in getattr(message, "reactions", ()) or ():
                rk = _emoji_key_from_reaction(reaction)
                if rk is not None:
                    reactions_by_key[rk] = reaction

            observed_by_binding: dict[int, dict[str, int]] = {}
            complete_binding_ids: set[int] = set()
            eligible_binding_ids: set[int] = set()
            completed_touched_pairs: set[tuple[int, str]] = set()
            effective_scan_started_at = scan_started_at
            page_budget = max(1, int(self.catchup_page_budget))
            page_size = max(1, int(self.catchup_page_size))
            pages_used = 0
            had_binding_error = False

            for binding in bindings:
                if scan.invalidated_all:
                    self._catchup_progress.pop(board.id, None)
                    return False

                if binding.id in progress.completed_binding_ids:
                    continue

                role = guild.get_role(int(binding.role_id))
                if board.enabled and role is not None:
                    elig, reason = evaluate_role_eligibility(guild, role)
                    if elig:
                        eligible_binding_ids.add(binding.id)
                    else:
                        update_binding_warning(
                            self.conn,
                            binding.id,
                            warning_code="role_ineligible",
                            warning_detail=reason,
                        )

                existing_sources = list_sources_for_binding(self.conn, binding.id)
                # Fresh-add-only binding with zero recorded sources needs no user pages.
                if binding.require_fresh_add and not existing_sources:
                    progress.in_progress_bindings.pop(binding.id, None)
                    observed_by_binding[binding.id] = {}
                    complete_binding_ids.add(binding.id)
                    continue

                reaction = reactions_by_key.get(binding.emoji_key)
                if reaction is None:
                    # Fresh message proves the reaction group is absent.
                    progress.in_progress_bindings.pop(binding.id, None)
                    observed_by_binding[binding.id] = {}
                    complete_binding_ids.add(binding.id)
                    continue

                cursor = progress.in_progress_bindings.get(binding.id)
                if cursor is None:
                    groups_to_scan: list[tuple[Any, int]] = []
                    for r_type, kind_bit in (
                        (ReactionType.normal, KIND_NORMAL),
                        (ReactionType.burst, KIND_BURST),
                    ):
                        count_attr = "normal_count" if kind_bit == KIND_NORMAL else "burst_count"
                        raw_count = getattr(reaction, count_attr, None)
                        if raw_count is not None and int(raw_count) == 0:
                            continue
                        groups_to_scan.append((r_type, kind_bit))

                    if not groups_to_scan:
                        observed_by_binding[binding.id] = {}
                        complete_binding_ids.add(binding.id)
                        continue

                    if pages_used >= page_budget:
                        break

                    cursor = _BindingScanCursor(
                        scan_started_at=scan_started_at,
                        pending_groups=groups_to_scan,
                    )
                    progress.in_progress_bindings[binding.id] = cursor
                elif pages_used >= page_budget:
                    break

                while cursor.pending_groups and pages_used < page_budget:
                    r_type, kind_bit = cursor.pending_groups[0]
                    if cursor.after_user_id is None:
                        count_attr = "normal_count" if kind_bit == KIND_NORMAL else "burst_count"
                        raw_count = getattr(reaction, count_attr, None)
                        if raw_count is not None and int(raw_count) == 0:
                            cursor.pending_groups.pop(0)
                            continue

                    after_obj = (
                        discord.Object(id=cursor.after_user_id)
                        if cursor.after_user_id is not None
                        else None
                    )
                    page_count = 0
                    page_max_uid: int | None = None
                    page_obs: list[tuple[str, int]] = []
                    try:
                        # Count each fetched page toward the pass budget; discord.py may issue
                        # one trailing empty request after a partial page.
                        pages_used += 1
                        async for user in reaction.users(
                            limit=page_size,
                            after=after_obj,
                            type=r_type,
                        ):
                            page_count += 1
                            uid = getattr(user, "id", None)
                            if uid is None:
                                continue
                            uid_int = int(uid)
                            if page_max_uid is None or uid_int > page_max_uid:
                                page_max_uid = uid_int
                            if uid_int == bot_uid or getattr(user, "bot", False):
                                continue
                            page_obs.append((str(uid_int), kind_bit))
                    except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                        had_binding_error = True
                        break

                    if scan.invalidated_all or binding.id in scan.invalidated_bindings:
                        progress.in_progress_bindings.pop(binding.id, None)
                        break

                    for uid_str, kb in page_obs:
                        cursor.observed[uid_str] = cursor.observed.get(uid_str, 0) | kb

                    if (
                        page_count < page_size
                        or page_max_uid is None
                        or (cursor.after_user_id is not None and page_max_uid <= cursor.after_user_id)
                    ):
                        cursor.pending_groups.pop(0)
                        cursor.after_user_id = None
                    else:
                        cursor.after_user_id = page_max_uid

                if binding.id in scan.invalidated_bindings:
                    progress.in_progress_bindings.pop(binding.id, None)
                elif not cursor.pending_groups:
                    progress.in_progress_bindings.pop(binding.id, None)
                    observed_by_binding[binding.id] = cursor.observed
                    complete_binding_ids.add(binding.id)
                    completed_touched_pairs |= cursor.touched_pairs
                    if cursor.scan_started_at < effective_scan_started_at:
                        effective_scan_started_at = cursor.scan_started_at

                if pages_used >= page_budget:
                    break

            if scan.invalidated_all:
                self._catchup_progress.pop(board.id, None)
                return False

            for inv_bid in scan.invalidated_bindings:
                progress.in_progress_bindings.pop(inv_bid, None)
            for touched_bid, touched_mid in scan.touched_pairs:
                in_prog = progress.in_progress_bindings.get(touched_bid)
                if in_prog is not None:
                    in_prog.touched_pairs.add((touched_bid, touched_mid))

            complete_binding_ids -= scan.invalidated_bindings
            progress.completed_binding_ids -= scan.invalidated_bindings
            all_touched_pairs = set(scan.touched_pairs) | completed_touched_pairs

            # Resolve live guild members for newly discovered reactors on eligible ordinary
            # bindings and surviving unconfirmed / pending-remove sources on eligible bindings.
            candidate_member_ids: set[str] = set()
            pre_fetch_pending_removes: set[tuple[str, str]] = set()
            existing_pairs_by_binding: dict[int, set[tuple[str, str]]] = {}
            for binding in bindings:
                if binding.id not in complete_binding_ids:
                    continue
                sources = list_sources_for_binding(self.conn, binding.id)
                existing_pairs_by_binding[binding.id] = {
                    (s.member_id, s.role_id) for s in sources
                }
                if board.enabled and binding.id in eligible_binding_ids:
                    observed_for_binding = observed_by_binding.get(binding.id, {})
                    for src in sources:
                        if (binding.id, src.member_id) in all_touched_pairs:
                            continue
                        seen_mask = observed_for_binding.get(src.member_id, 0)
                        effective_mask = (
                            (src.kinds & seen_mask) if binding.require_fresh_add else seen_mask
                        )
                        if effective_mask <= 0:
                            continue
                        mr = get_member_role(self.conn, src.member_id, src.role_id)
                        if (
                            mr is not None
                            and mr.ownership == "module"
                            and (not mr.confirmed or mr.pending_action == "remove")
                        ):
                            candidate_member_ids.add(src.member_id)
                    if not binding.require_fresh_add:
                        existing_mids = {s.member_id for s in sources}
                        for mid in observed_for_binding:
                            if mid not in existing_mids and (binding.id, mid) not in all_touched_pairs:
                                candidate_member_ids.add(mid)
                                mr = get_member_role(self.conn, mid, binding.role_id)
                                if mr is not None and mr.pending_action == "remove":
                                    pre_fetch_pending_removes.add((mid, binding.role_id))

            live_members: dict[str, tuple[set[str], str | None]] = {}
            for mid in candidate_member_ids:
                member = await self._resolve_member(guild, int(mid))
                if member is None or getattr(member, "bot", False):
                    continue
                live_members[mid] = (_member_role_ids(member), _member_joined_at_iso(member))

            pairs_to_lock: set[tuple[str, str]] = set()
            for binding in bindings:
                if binding.id not in complete_binding_ids:
                    continue
                pairs_to_lock |= existing_pairs_by_binding.get(binding.id, set())
                for mid in observed_by_binding.get(binding.id, ()):
                    if mid in live_members:
                        pairs_to_lock.add((mid, binding.role_id))

            async with AsyncExitStack() as lock_stack:
                for member_id, role_id in sorted(pairs_to_lock):
                    await lock_stack.enter_async_context(
                        self._member_role_lock(member_id, role_id)
                    )

                if scan.invalidated_all:
                    self._catchup_progress.pop(board.id, None)
                    return False
                for inv_bid in scan.invalidated_bindings:
                    progress.in_progress_bindings.pop(inv_bid, None)
                complete_binding_ids -= scan.invalidated_bindings
                progress.completed_binding_ids -= scan.invalidated_bindings
                all_touched_pairs = set(scan.touched_pairs) | completed_touched_pairs

                # Refresh cached members under the per-pair locks and invalidate roles
                # whose pending removal completed while fetching so Step 2 cannot treat
                # a removed module role as preexisting.
                for mid in list(live_members):
                    cached = (
                        guild.get_member(int(mid))
                        if hasattr(guild, "get_member")
                        else None
                    )
                    if cached is not None:
                        live_members[mid] = (
                            _member_role_ids(cached),
                            _member_joined_at_iso(cached),
                        )
                for mid, role_id in pairs_to_lock:
                    live_info = live_members.get(mid)
                    if live_info is None:
                        continue
                    if (mid, role_id) in scan.removed_member_roles or (
                        (mid, role_id) in pre_fetch_pending_removes
                        and get_member_role(self.conn, mid, role_id) is None
                    ):
                        live_info[0].discard(role_id)

                outcome = apply_catchup_observations(
                    self.conn,
                    board_id=board.id,
                    expected_revision=board.revision,
                    expected_message_id=board.message_id,
                    scan_started_at=effective_scan_started_at,
                    observed_by_binding=observed_by_binding,
                    complete_binding_ids=complete_binding_ids,
                    eligible_binding_ids=eligible_binding_ids,
                    touched_pairs=all_touched_pairs,
                    live_members=live_members,
                    all_complete_binding_ids=set(progress.completed_binding_ids),
                )
            if not outcome["applied"]:
                self._catchup_progress.pop(board.id, None)
                return False

            progress.completed_binding_ids |= complete_binding_ids
            if outcome["board_completed"]:
                self._catchup_progress.pop(board.id, None)

            if had_binding_error:
                self._record_board_op_backoff(board.id, "catchup", revision=board.revision)
            else:
                self._clear_board_op_backoff(board.id, "catchup")
                if board.warning_code == "catchup_missing_permissions":
                    update_board_status(
                        self.conn,
                        board.id,
                        warning_code=None,
                        warning_detail=None,
                        retry_acked_id=board.retry_request_id if board.has_pending_retry else None,
                    )
                elif board.has_pending_retry:
                    update_board_status(
                        self.conn,
                        board.id,
                        retry_acked_id=board.retry_request_id,
                    )
        finally:
            self._active_scans.pop(board.id, None)

        for member_id, role_id in outcome.get("cancelled_removals", ()):
            self._clear_role_backoff(member_id, role_id)
        if outcome["queued_grants"] or outcome["queued_removals"]:
            await self.drain_pending_role_writes(limit=self.role_write_batch_limit)
        return not had_binding_error

    # ------------------------------------------------------------------
    # Role write execution & draining
    # ------------------------------------------------------------------

    async def drain_pending_role_writes(self, *, limit: int | None = None) -> int:
        """Drain pending role grants and removals in bounded batches with backoff."""
        gid = self.guild_id
        if gid is None or not self._is_feature_enabled():
            return 0
        batch_limit = self.role_write_batch_limit if limit is None else limit
        pending = list_pending_member_roles(self.conn, gid, limit=batch_limit)
        processed = 0
        now_mono = self._monotonic()

        for record in pending:
            key = (record.member_id, record.role_id)
            bo = self._role_write_backoff.get(key)
            if bo is not None and now_mono < bo[1]:
                continue
            async with self._member_role_lock(record.member_id, record.role_id):
                await self._execute_pending_role_action_locked(
                    member_id=record.member_id,
                    role_id=record.role_id,
                )
            processed += 1
        return processed

    def _record_role_backoff(self, member_id: str, role_id: str) -> None:
        key = (member_id, role_id)
        prev = self._role_write_backoff.get(key)
        attempts = (prev[0] + 1) if prev is not None else 1
        delay = min(RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)), RETRY_BACKOFF_MAX_SECONDS)
        self._role_write_backoff[key] = (attempts, self._monotonic() + delay)

    def _clear_role_backoff(self, member_id: str, role_id: str) -> None:
        self._role_write_backoff.pop((member_id, role_id), None)

    def _warn_bindings_for_role(self, role_id: str, warning_code: str, detail: str) -> None:
        gid = self.guild_id
        if gid is None:
            return
        for board in list_boards(self.conn, guild_id=gid):
            for binding in list_bindings(self.conn, board.id):
                if binding.role_id == role_id:
                    update_binding_warning(
                        self.conn,
                        binding.id,
                        warning_code=warning_code,
                        warning_detail=detail,
                    )

    async def _execute_pending_role_action_locked(
        self,
        *,
        member_id: str,
        role_id: str,
        member_hint: Any | None = None,
    ) -> None:
        """Execute one pending add or remove under ``_member_role_lock(member_id, role_id)``."""
        record = get_member_role(self.conn, member_id, role_id)
        if record is None or record.pending_action is None:
            self._clear_role_backoff(member_id, role_id)
            return

        if not self._is_feature_enabled():
            return

        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return
        me = getattr(guild, "me", None)
        if me is None:
            return

        pending_action = record.pending_action
        if pending_action == "add":
            add_status = check_or_drop_pending_add(
                self.conn,
                guild_id=guild.id,
                member_id=member_id,
                role_id=role_id,
            )
            if add_status == "dropped":
                self._clear_role_backoff(member_id, role_id)
                return
            if add_status == "remove":
                pending_action = "remove"

        if pending_action == "add":
            role, role_missing = await self._resolve_role(guild, int(role_id))
            if role_missing:
                end_pending_action_missing_role(
                    self.conn, guild_id=guild.id, role_id=role_id
                )
                self._clear_role_backoff(member_id, role_id)
                return
            if role is None:
                self._record_role_backoff(member_id, role_id)
                return

            eligible, reason = evaluate_role_eligibility(guild, role)
            if not eligible:
                self._warn_bindings_for_role(
                    role_id,
                    "role_ineligible",
                    reason or "Role is not eligible for self-assignment.",
                )
                self._record_role_backoff(member_id, role_id)
                return

            member = member_hint
            if member is None:
                member = guild.get_member(int(member_id))
            if member is None and hasattr(guild, "fetch_member"):
                try:
                    member = await guild.fetch_member(int(member_id))
                except discord.NotFound as exc:
                    if classify_not_found(exc) == "member":
                        end_pending_action_missing_member(
                            self.conn, member_id=member_id, role_id=role_id
                        )
                        self._clear_role_backoff(member_id, role_id)
                    else:
                        self._record_role_backoff(member_id, role_id)
                    return
                except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                    self._record_role_backoff(member_id, role_id)
                    return
            if member is None:
                self._record_role_backoff(member_id, role_id)
                return

            add_status = check_or_drop_pending_add(
                self.conn,
                guild_id=guild.id,
                member_id=member_id,
                role_id=role_id,
            )
            if add_status == "dropped":
                self._clear_role_backoff(member_id, role_id)
                return
            if add_status == "remove":
                member_hint = member
                pending_action = "remove"

        if pending_action == "add":
            joined_at = _member_joined_at_iso(member)
            if role_id in _member_role_ids(member):
                finalize_role_grant(
                    self.conn, member_id=member_id, role_id=role_id, joined_at=joined_at
                )
                self._clear_role_backoff(member_id, role_id)
                return

            try:
                await member.add_roles(role, reason="Reaction role opt-in")
            except discord.NotFound as exc:
                kind = classify_not_found(exc)
                if kind == "member":
                    end_pending_action_missing_member(
                        self.conn, member_id=member_id, role_id=role_id
                    )
                    self._clear_role_backoff(member_id, role_id)
                elif kind == "role":
                    end_pending_action_missing_role(
                        self.conn, guild_id=guild.id, role_id=role_id
                    )
                    self._clear_role_backoff(member_id, role_id)
                else:
                    self._record_role_backoff(member_id, role_id)
                return
            except discord.Forbidden:
                self._warn_bindings_for_role(
                    role_id,
                    "role_forbidden",
                    "Discord denied permission to assign this role.",
                )
                self._record_role_backoff(member_id, role_id)
                return
            except (discord.HTTPException, asyncio.TimeoutError):
                self._record_role_backoff(member_id, role_id)
                return

            finalize_role_grant(
                self.conn, member_id=member_id, role_id=role_id, joined_at=joined_at
            )
            self._clear_role_backoff(member_id, role_id)
            return

        if pending_action == "remove":
            member = member_hint
            if member is None:
                member = guild.get_member(int(member_id))
            if member is None and hasattr(guild, "fetch_member"):
                try:
                    member = await guild.fetch_member(int(member_id))
                except discord.NotFound as exc:
                    if classify_not_found(exc) == "member":
                        end_pending_action_missing_member(
                            self.conn, member_id=member_id, role_id=role_id
                        )
                        self._clear_role_backoff(member_id, role_id)
                    else:
                        self._record_role_backoff(member_id, role_id)
                    return
                except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
                    self._record_role_backoff(member_id, role_id)
                    return
            if member is None:
                self._record_role_backoff(member_id, role_id)
                return

            if role_id not in _member_role_ids(member):
                finalize_role_remove(self.conn, member_id=member_id, role_id=role_id)
                self._clear_role_backoff(member_id, role_id)
                for active_scan in self._active_scans.values():
                    active_scan.removed_member_roles.add((member_id, role_id))
                return

            role = guild.get_role(int(role_id))
            # Opt-out removal checks bot permission & hierarchy to remove the role.
            guild_perms = getattr(me, "guild_permissions", None)
            if not bool(getattr(guild_perms, "manage_roles", False)):
                self._record_role_backoff(member_id, role_id)
                return
            if role is not None:
                top_role = getattr(me, "top_role", None)
                if top_role is None or int(top_role.position) <= int(role.position):
                    self._record_role_backoff(member_id, role_id)
                    return

            target_role = role if role is not None else discord.Object(id=int(role_id))
            self._recently_removed.add((member_id, role_id))
            for active_scan in self._active_scans.values():
                active_scan.removed_member_roles.add((member_id, role_id))
            try:
                await member.remove_roles(target_role, reason="Reaction role opt-out")
            except discord.NotFound as exc:
                kind = classify_not_found(exc)
                if kind == "member":
                    end_pending_action_missing_member(
                        self.conn, member_id=member_id, role_id=role_id
                    )
                    self._clear_role_backoff(member_id, role_id)
                elif kind == "role":
                    end_pending_action_missing_role(
                        self.conn, guild_id=guild.id, role_id=role_id
                    )
                    self._clear_role_backoff(member_id, role_id)
                else:
                    self._record_role_backoff(member_id, role_id)
                return
            except discord.Forbidden:
                self._record_role_backoff(member_id, role_id)
                return
            except (discord.HTTPException, asyncio.TimeoutError):
                self._record_role_backoff(member_id, role_id)
                return

            finalize_role_remove(self.conn, member_id=member_id, role_id=role_id)
            self._clear_role_backoff(member_id, role_id)

    # ------------------------------------------------------------------
    # Rejoin restore
    # ------------------------------------------------------------------

    async def reconcile_member_rejoin(self, member: Any) -> int:
        """Restore eligible confirmed module-owned roles for one rejoined member."""
        gid = self.guild_id
        if gid is None or not self._is_feature_enabled():
            return 0
        member_id = str(member.id)
        new_joined_at = _member_joined_at_iso(member)
        if not new_joined_at:
            return 0

        candidates = list_rejoin_candidates(self.conn, gid, member_id=member_id)
        restored = 0
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return 0

        for cand in candidates:
            async with self._member_role_lock(member_id, cand.role_id):
                if cand.role_id in _member_role_ids(member):
                    record_rejoin_membership_observed(
                        self.conn,
                        guild_id=gid,
                        member_id=member_id,
                        role_id=cand.role_id,
                        joined_at=new_joined_at,
                    )
                    continue

                role = guild.get_role(int(cand.role_id))
                if role is None:
                    continue
                eligible, reason = evaluate_role_eligibility(guild, role)
                if not eligible:
                    self._warn_bindings_for_role(
                        cand.role_id,
                        "role_ineligible",
                        reason or "Role is not eligible for self-assignment.",
                    )
                    continue

                queued = queue_rejoin_restore(
                    self.conn,
                    guild_id=gid,
                    member_id=member_id,
                    role_id=cand.role_id,
                    new_joined_at=new_joined_at,
                )
                if queued:
                    await self._execute_pending_role_action_locked(
                        member_id=member_id,
                        role_id=cand.role_id,
                        member_hint=member,
                    )
                    restored += 1
        return restored

    async def run_rejoin_sweep(
        self,
        *,
        checked_members: set[str] | None = None,
    ) -> int:
        """Check recorded restore candidates once per member per sweep after their catch-up."""
        gid = self.guild_id
        if gid is None or not self._is_feature_enabled():
            return 0
        guild = self._get_guild()
        if guild is None or getattr(guild, "unavailable", False):
            return 0

        candidates = list_rejoin_candidates(self.conn, gid)
        member_ids = list(dict.fromkeys(c.member_id for c in candidates))
        restored = 0
        for mid in member_ids:
            if not self._is_gateway_ready():
                break
            if checked_members is not None and mid in checked_members:
                continue
            if member_has_uncaught_sources(self.conn, gid, mid):
                continue
            if checked_members is not None:
                checked_members.add(mid)
            member = await self._resolve_member(guild, int(mid))
            if member is None or getattr(member, "bot", False):
                continue
            restored += await self.reconcile_member_rejoin(member)
        return restored


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionRoles(bot))
