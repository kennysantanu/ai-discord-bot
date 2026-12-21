"""Feature reconciliation loop between SQLite desired state and Discord extensions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import sqlite3
import time
from typing import Any
import weakref

from aibot import __version__
from aibot.core.config import Config
from aibot.core.db import transaction
from aibot.core.logging import get_logger
from aibot.core.registry import (
    REQUIRED_INTENTS,
    Capabilities,
    FeatureManifest,
    FeatureState,
    ToggleError,
    list_features,
    mark_applied,
    validate_toggle,
)

try:
    import discord
except ModuleNotFoundError:  # pragma: no cover - host tests may run without discord.py
    discord = None  # type: ignore[assignment]

logger = get_logger(__name__)

BACKOFF_BASE_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 30.0
LOAD_FAILURE_REASON = "Feature failed to load"
UNLOAD_FAILURE_REASON = "Feature failed to unload"
SYNC_FAILURE_REASON = "Command sync failed"


@dataclass(frozen=True)
class ReconcileResult:
    applied: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _GuildObject:
    id: int


@dataclass
class _BackoffEntry:
    revision: int
    attempts: int
    next_retry_at: float


_BOT_BACKOFFS: weakref.WeakKeyDictionary[Any, dict[str, _BackoffEntry]] = (
    weakref.WeakKeyDictionary()
)


def _get_backoff_store(bot: Any) -> dict[str, _BackoffEntry]:
    try:
        store = _BOT_BACKOFFS.get(bot)
        if store is None:
            store = {}
            _BOT_BACKOFFS[bot] = store
        return store
    except TypeError:
        store = getattr(bot, "_reconcile_backoff", None)
        if store is None:
            store = {}
            setattr(bot, "_reconcile_backoff", store)
        return store


def _make_guild_object(guild_id: int) -> Any:
    if discord is not None:
        return discord.Object(id=guild_id)
    return _GuildObject(id=guild_id)


def _get_bot_guild_id(bot: Any) -> int | None:
    cfg = getattr(bot, "config", None)
    if cfg is not None and getattr(cfg, "guild_id", None) is not None:
        return int(cfg.guild_id)
    raw = getattr(bot, "guild_id", None)
    return int(raw) if raw is not None else None


def _is_extension_loaded(bot: Any, extension: str) -> bool:
    extensions = getattr(bot, "extensions", None)
    if extensions is not None:
        return extension in extensions
    loaded = getattr(bot, "loaded_extensions", None)
    if loaded is not None:
        return extension in loaded
    return False


def _is_pending(
    state: FeatureState,
    bot: Any,
    manifest: FeatureManifest | None,
) -> bool:
    if state.desired:
        if state.status != "applied" or state.applied_revision != state.revision:
            return True
        if (
            manifest is not None
            and manifest.extension is not None
            and not _is_extension_loaded(bot, manifest.extension)
        ):
            return True
        return False
    if state.status != "disabled" or state.applied_revision != state.revision:
        return True
    if (
        manifest is not None
        and manifest.extension is not None
        and _is_extension_loaded(bot, manifest.extension)
    ):
        return True
    return False


def _fetch_feature_state(conn: sqlite3.Connection, key: str) -> FeatureState | None:
    row = conn.execute(
        "SELECT key, desired, revision, applied_revision, status, reason "
        "FROM features WHERE key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    return FeatureState(
        key=row["key"],
        desired=bool(row["desired"]),
        revision=int(row["revision"]),
        applied_revision=int(row["applied_revision"]),
        status=row["status"],
        reason=row["reason"],
    )


def _dependency_depth(
    key: str,
    by_key: dict[str, FeatureManifest],
    cache: dict[str, int],
    visiting: set[str] | None = None,
) -> int:
    if key in cache:
        return cache[key]
    manifest = by_key.get(key)
    if manifest is None or not manifest.depends_on:
        cache[key] = 0
        return 0
    seen = set() if visiting is None else set(visiting)
    if key in seen:
        return 0
    seen.add(key)
    depth = 1 + max(
        (_dependency_depth(dep, by_key, cache, seen) for dep in manifest.depends_on),
        default=0,
    )
    cache[key] = depth
    return depth


def _record_backoff(
    backoff: dict[str, _BackoffEntry],
    key: str,
    revision: int,
    now: float,
) -> float:
    existing = backoff.get(key)
    if existing is not None and existing.revision == revision:
        attempts = existing.attempts + 1
    else:
        attempts = 1
    delay = min(BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)), BACKOFF_MAX_SECONDS)
    backoff[key] = _BackoffEntry(
        revision=revision,
        attempts=attempts,
        next_retry_at=now + delay,
    )
    return delay


async def _sync_guild_tree(bot: Any) -> int:
    guild_id = _get_bot_guild_id(bot)
    if guild_id is None:
        raise ValueError("bot has no configured guild_id for guild-scoped tree sync")

    guild = _make_guild_object(guild_id)
    tree = bot.tree
    if hasattr(tree, "clear_commands") and hasattr(tree, "copy_global_to"):
        tree.clear_commands(guild=guild)
        tree.copy_global_to(guild=guild)

    synced = await tree.sync(guild=guild)
    if synced is not None:
        return len(synced)
    if hasattr(tree, "get_commands"):
        return len(tree.get_commands(guild=guild))
    return 0


def _record_reconcile_status(
    conn: sqlite3.Connection,
    bot: Any,
    command_count: int | None = None,
    *,
    now: str | None = None,
) -> None:
    guild_id = _get_bot_guild_id(bot)
    guild_id_str = str(guild_id) if guild_id is not None else None
    started_at = getattr(bot, "started_at", None) or datetime.now(timezone.utc).isoformat()
    reconciled_at = datetime.now(timezone.utc).isoformat() if now is None else now
    with transaction(conn):
        if command_count is not None:
            conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected, last_reconcile_at) "
                "VALUES (1, ?, NULL, ?, ?, ?, 0, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "command_count = excluded.command_count, "
                "last_reconcile_at = excluded.last_reconcile_at, "
                "guild_id = COALESCE(excluded.guild_id, bot_status.guild_id)",
                (started_at, guild_id_str, int(command_count), __version__, reconciled_at),
            )
        else:
            conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected, last_reconcile_at) "
                "VALUES (1, ?, NULL, ?, 0, ?, 0, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "last_reconcile_at = excluded.last_reconcile_at, "
                "guild_id = COALESCE(excluded.guild_id, bot_status.guild_id)",
                (started_at, guild_id_str, __version__, reconciled_at),
            )


def default_capabilities(
    config: Config,
    manifests: Iterable[FeatureManifest],
    *,
    intents: Iterable[str] | None = None,
) -> Capabilities:
    """Build runtime capabilities from config, active intents, and importable manifest extensions."""
    _ = config
    available: set[str] = set()
    for manifest in manifests:
        if manifest.extension is None:
            continue
        try:
            spec = importlib.util.find_spec(manifest.extension)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None:
            available.add(manifest.extension)

    active_intents = REQUIRED_INTENTS if intents is None else frozenset(intents)
    return Capabilities(
        has_llm=False,
        intents=active_intents,
        available_extensions=frozenset(available),
    )


async def reconcile_once(
    bot: Any,
    conn: sqlite3.Connection,
    manifests: Iterable[FeatureManifest],
    capabilities: Capabilities,
    *,
    backoff: dict[str, _BackoffEntry] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> ReconcileResult:
    """Reconcile pending feature rows one at a time in revision order."""
    manifest_tuple = tuple(manifests)
    by_key = {m.key: m for m in manifest_tuple}
    backoff_store = _get_backoff_store(bot) if backoff is None else backoff

    states = list_features(conn)
    depth_cache: dict[str, int] = {}

    def _sort_key(state: FeatureState) -> tuple[int, int, str]:
        depth = _dependency_depth(state.key, by_key, depth_cache)
        ordered_depth = depth if state.desired else -depth
        return (state.revision, ordered_depth, state.key)

    pending_states = sorted(
        (state for state in states if _is_pending(state, bot, by_key.get(state.key))),
        key=_sort_key,
    )

    applied: list[str] = []
    failed: list[tuple[str, str]] = []
    independent_marks: list[tuple[str, int, str]] = []
    sync_marks: list[tuple[str, int, str]] = []

    for snapshot in pending_states:
        current = _fetch_feature_state(conn, snapshot.key)
        manifest = by_key.get(snapshot.key)
        if (
            current is None
            or current.revision != snapshot.revision
            or not _is_pending(current, bot, manifest)
        ):
            continue

        now = monotonic()
        entry = backoff_store.get(current.key)
        if entry is not None:
            if entry.revision != current.revision:
                del backoff_store[current.key]
            elif now < entry.next_retry_at:
                continue

        if current.desired:
            try:
                validate_toggle(
                    conn,
                    current.key,
                    True,
                    capabilities,
                    manifests=manifest_tuple,
                )
            except ToggleError as exc:
                reason = str(exc)
                mark_applied(conn, current.key, current.revision, "failed", reason)
                delay = _record_backoff(backoff_store, current.key, current.revision, now)
                failed.append((current.key, reason))
                logger.warning(
                    "feature validation failed",
                    extra={
                        "feature": current.key,
                        "revision": current.revision,
                        "reason": reason,
                        "retry_in_s": delay,
                    },
                )
                continue

            assert manifest is not None
            row_needs_sync = manifest.extension is not None and bool(manifest.commands)
            if manifest.extension is not None and not _is_extension_loaded(
                bot, manifest.extension
            ):
                try:
                    await bot.load_extension(manifest.extension)
                except Exception as exc:
                    reason = LOAD_FAILURE_REASON
                    detail = f"{type(exc).__name__}: {exc}"
                    mark_applied(conn, current.key, current.revision, "failed", reason)
                    delay = _record_backoff(
                        backoff_store, current.key, current.revision, monotonic()
                    )
                    failed.append((current.key, reason))
                    logger.error(
                        "feature extension load failed",
                        extra={
                            "feature": current.key,
                            "revision": current.revision,
                            "extension": manifest.extension,
                            "reason": reason,
                            "error": detail,
                            "retry_in_s": delay,
                        },
                    )
                    continue

            mark = (current.key, current.revision, "applied")
            if row_needs_sync:
                sync_marks.append(mark)
            else:
                independent_marks.append(mark)
        else:
            if manifest is not None:
                try:
                    validate_toggle(
                        conn,
                        current.key,
                        False,
                        capabilities,
                        manifests=manifest_tuple,
                    )
                except ToggleError as exc:
                    reason = str(exc)
                    mark_applied(conn, current.key, current.revision, "failed", reason)
                    delay = _record_backoff(backoff_store, current.key, current.revision, now)
                    failed.append((current.key, reason))
                    logger.warning(
                        "feature disable validation failed",
                        extra={
                            "feature": current.key,
                            "revision": current.revision,
                            "reason": reason,
                            "retry_in_s": delay,
                        },
                    )
                    continue

            row_needs_sync = (
                manifest is not None
                and manifest.extension is not None
                and bool(manifest.commands)
            )
            if (
                manifest is not None
                and manifest.extension is not None
                and _is_extension_loaded(bot, manifest.extension)
            ):
                try:
                    await bot.unload_extension(manifest.extension)
                except Exception as exc:
                    reason = UNLOAD_FAILURE_REASON
                    detail = f"{type(exc).__name__}: {exc}"
                    mark_applied(conn, current.key, current.revision, "failed", reason)
                    delay = _record_backoff(
                        backoff_store, current.key, current.revision, monotonic()
                    )
                    failed.append((current.key, reason))
                    logger.error(
                        "feature extension unload failed",
                        extra={
                            "feature": current.key,
                            "revision": current.revision,
                            "extension": manifest.extension,
                            "reason": reason,
                            "error": detail,
                            "retry_in_s": delay,
                        },
                    )
                    continue

            mark = (current.key, current.revision, "disabled")
            if row_needs_sync:
                sync_marks.append(mark)
            else:
                independent_marks.append(mark)

    independent_applied = False
    for key, revision, target_status in independent_marks:
        if mark_applied(conn, key, revision, target_status):
            backoff_store.pop(key, None)
            applied.append(key)
            independent_applied = True
            logger.info(
                "feature reconciled",
                extra={"feature": key, "revision": revision, "status": target_status},
            )
        else:
            logger.info(
                "skipped stale feature revision",
                extra={"feature": key, "revision": revision, "status": target_status},
            )

    if independent_applied:
        _record_reconcile_status(conn, bot, command_count=None)

    if sync_marks:
        try:
            command_count = await _sync_guild_tree(bot)
            _record_reconcile_status(conn, bot, command_count)
        except Exception as exc:
            reason = SYNC_FAILURE_REASON
            detail = f"{type(exc).__name__}: {exc}"
            now = monotonic()
            for key, revision, _target_status in sync_marks:
                mark_applied(conn, key, revision, "failed", reason)
                _record_backoff(backoff_store, key, revision, now)
                failed.append((key, reason))
            logger.error(
                "guild command tree sync failed",
                extra={"reason": reason, "error": detail, "pending_count": len(sync_marks)},
            )
            return ReconcileResult(applied=tuple(applied), failed=tuple(failed))

        for key, revision, target_status in sync_marks:
            if mark_applied(conn, key, revision, target_status):
                backoff_store.pop(key, None)
                applied.append(key)
                logger.info(
                    "feature reconciled",
                    extra={"feature": key, "revision": revision, "status": target_status},
                )
            else:
                logger.info(
                    "skipped stale feature revision",
                    extra={"feature": key, "revision": revision, "status": target_status},
                )

    return ReconcileResult(applied=tuple(applied), failed=tuple(failed))


async def reconcile_loop(
    bot: Any,
    conn: sqlite3.Connection,
    manifests: Iterable[FeatureManifest],
    capabilities: Capabilities,
    *,
    interval: float = 2.0,
    stop: asyncio.Event | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> None:
    """Periodically reconcile desired feature state until ``stop`` is set or cancelled."""
    backoff = _get_backoff_store(bot)
    while True:
        if stop is not None and stop.is_set():
            return
        try:
            await reconcile_once(
                bot,
                conn,
                manifests,
                capabilities,
                backoff=backoff,
                monotonic=monotonic,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reconcile loop iteration failed")

        if stop is None:
            await asyncio.sleep(interval)
        else:
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                continue
