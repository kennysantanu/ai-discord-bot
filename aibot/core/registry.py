"""Feature registry contract, seeding, and toggle validation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3

from aibot.core.db import transaction
from aibot.core.manifest import FeatureManifest
from modules.chat.manifest import MANIFEST as _CHAT_MANIFEST
from modules.deadlock.manifest import MANIFEST as _DEADLOCK_MANIFEST
from modules.reaction_roles.manifest import MANIFEST as _REACTION_ROLES_MANIFEST


MAX_KEY_LENGTH = 64
MAX_ACTOR_LENGTH = 128
BASE_INTENTS: frozenset[str] = frozenset(
    {"guilds", "guild_messages", "guild_reactions", "emojis_and_stickers"}
)
REQUIRED_INTENTS: frozenset[str] = BASE_INTENTS | frozenset({"message_content"})
_APPLIED_STATUSES = frozenset({"applied", "disabled", "failed"})


class RegistryError(ValueError):
    """Raised when feature manifest definitions are invalid."""


class ToggleError(ValueError):
    """Raised when a requested feature toggle violates registry or capability rules."""


class UnknownFeatureError(ToggleError):
    """Raised when a requested feature key does not exist in the registry or database."""


@dataclass(frozen=True)
class Capabilities:
    has_llm: bool
    intents: frozenset[str]
    available_extensions: frozenset[str]


@dataclass(frozen=True)
class FeatureState:
    key: str
    desired: bool
    revision: int
    applied_revision: int
    status: str
    reason: str | None


MANIFESTS: tuple[FeatureManifest, ...] = (
    _DEADLOCK_MANIFEST,
    _REACTION_ROLES_MANIFEST,
    _CHAT_MANIFEST,
)


def validate_registry(manifests: Iterable[FeatureManifest]) -> None:
    """Validate manifest metadata, command ownership, and dependency graph."""
    items = tuple(manifests)
    by_key: dict[str, FeatureManifest] = {}
    command_owners: dict[str, str] = {}

    for manifest in items:
        if not manifest.key or not manifest.key.strip():
            raise RegistryError("feature manifest has empty key")
        if len(manifest.key) > MAX_KEY_LENGTH:
            raise RegistryError(
                f"feature key '{manifest.key}' exceeds {MAX_KEY_LENGTH} characters"
            )
        if not manifest.name or not manifest.name.strip():
            raise RegistryError(f"feature '{manifest.key}' has empty name")
        if not manifest.description or not manifest.description.strip():
            raise RegistryError(f"feature '{manifest.key}' has empty description")

        if manifest.key in by_key:
            raise RegistryError(f"duplicate feature key: '{manifest.key}'")
        by_key[manifest.key] = manifest

        has_extension = manifest.extension is not None and bool(manifest.extension.strip())
        if manifest.extension is not None and not manifest.extension.strip():
            raise RegistryError(f"feature '{manifest.key}' has empty extension path")

        has_commands = bool(manifest.commands)
        if has_commands and not has_extension:
            raise RegistryError(
                f"feature '{manifest.key}' declares commands without an extension"
            )

        for command in manifest.commands:
            if not command or not command.strip():
                raise RegistryError(f"feature '{manifest.key}' declares an empty command root")
            owner = command_owners.get(command)
            if owner is not None:
                raise RegistryError(
                    f"duplicate command root '{command}' declared by '{owner}' and '{manifest.key}'"
                )
            command_owners[command] = manifest.key

    for manifest in items:
        for dep in manifest.depends_on:
            if dep == manifest.key:
                raise RegistryError(f"feature '{manifest.key}' cannot depend on itself")
            if dep not in by_key:
                raise RegistryError(
                    f"feature '{manifest.key}' depends on unknown feature '{dep}'"
                )

    # 0 = unvisited, 1 = visiting, 2 = visited
    state: dict[str, int] = {}

    def dfs(key: str, path: list[str]) -> None:
        state[key] = 1
        for dep in by_key[key].depends_on:
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                cycle = " -> ".join(path[path.index(dep) :] + [dep])
                raise RegistryError(f"dependency cycle detected: {cycle}")
            if dep_state == 0:
                dfs(dep, path + [dep])
        state[key] = 2

    for key in by_key:
        if state.get(key, 0) == 0:
            dfs(key, [key])


def seed_features(conn: sqlite3.Connection, manifests: Iterable[FeatureManifest]) -> int:
    """Insert missing feature rows using ``INSERT OR IGNORE`` without modifying existing rows."""
    inserted = 0
    with transaction(conn):
        for manifest in manifests:
            desired = 1 if manifest.default_enabled else 0
            status = "pending" if manifest.default_enabled else "disabled"
            cursor = conn.execute(
                "INSERT OR IGNORE INTO features "
                "(key, desired, revision, applied_revision, status, reason) "
                "VALUES (?, ?, 0, 0, ?, NULL)",
                (manifest.key, desired, status),
            )
            inserted += cursor.rowcount
    return inserted


def list_features(conn: sqlite3.Connection) -> list[FeatureState]:
    """Return all feature rows ordered by key."""
    rows = conn.execute(
        "SELECT key, desired, revision, applied_revision, status, reason "
        "FROM features ORDER BY key"
    ).fetchall()
    return [
        FeatureState(
            key=row["key"],
            desired=bool(row["desired"]),
            revision=int(row["revision"]),
            applied_revision=int(row["applied_revision"]),
            status=row["status"],
            reason=row["reason"],
        )
        for row in rows
    ]


def _is_reconciled_disabled(state: FeatureState) -> bool:
    return (
        not state.desired
        and state.applied_revision == state.revision
        and state.status == "disabled"
    )


def validate_toggle(
    conn: sqlite3.Connection,
    key: str,
    desired: bool,
    capabilities: Capabilities,
    *,
    manifests: Iterable[FeatureManifest] = MANIFESTS,
) -> None:
    """Validate whether ``key`` may be toggled to ``desired`` under current state and capabilities."""
    if len(key) > MAX_KEY_LENGTH:
        raise ToggleError(f"feature key exceeds {MAX_KEY_LENGTH} characters")

    by_key = {m.key: m for m in manifests}
    states = {s.key: s for s in list_features(conn)}

    if key not in by_key or key not in states:
        raise UnknownFeatureError(f"unknown feature: '{key}'")

    manifest = by_key[key]

    if desired:
        if (
            manifest.extension is not None
            and manifest.extension not in capabilities.available_extensions
        ):
            raise ToggleError(
                f"cannot enable '{key}': extension '{manifest.extension}' is not available"
            )
        if manifest.requires_llm and not capabilities.has_llm:
            raise ToggleError(f"cannot enable '{key}': LLM capability is required")
        missing_intents = [
            intent for intent in manifest.requires_intents if intent not in capabilities.intents
        ]
        if missing_intents:
            joined = ", ".join(missing_intents)
            raise ToggleError(f"cannot enable '{key}': missing required intent(s): {joined}")
        for dep in manifest.depends_on:
            dep_state = states.get(dep)
            if dep_state is None or not (
                dep_state.desired
                and dep_state.status == "applied"
                and dep_state.applied_revision == dep_state.revision
            ):
                raise ToggleError(
                    f"cannot enable '{key}': dependency '{dep}' must be desired and applied"
                )
    else:
        blocking_enabled: list[str] = []
        blocking_unreconciled: list[str] = []
        for other in sorted(by_key.values(), key=lambda m: m.key):
            if key not in other.depends_on or other.key not in states:
                continue
            other_state = states[other.key]
            if other_state.desired:
                blocking_enabled.append(other.key)
            elif not _is_reconciled_disabled(other_state):
                blocking_unreconciled.append(other.key)

        if blocking_enabled:
            joined = ", ".join(blocking_enabled)
            raise ToggleError(
                f"cannot disable '{key}': dependent feature(s) still enabled: {joined}"
            )
        if blocking_unreconciled:
            joined = ", ".join(blocking_unreconciled)
            raise ToggleError(
                f"cannot disable '{key}': dependent feature(s) not yet disabled: {joined}"
            )


def set_desired(
    conn: sqlite3.Connection,
    key: str,
    desired: bool,
    *,
    actor: str,
    manifests: Iterable[FeatureManifest] = MANIFESTS,
) -> int:
    """Atomically update a feature's desired state, bump revision, and write an audit entry."""
    if len(key) > MAX_KEY_LENGTH:
        raise ToggleError(f"feature key exceeds {MAX_KEY_LENGTH} characters")

    clean_actor = actor.strip()
    if not clean_actor:
        raise ToggleError("actor must not be empty")
    if len(actor) > MAX_ACTOR_LENGTH:
        raise ToggleError(f"actor exceeds {MAX_ACTOR_LENGTH} characters")

    by_key = {m.key: m for m in manifests}
    if key not in by_key:
        raise UnknownFeatureError(f"unknown feature: '{key}'")

    with transaction(conn):
        row = conn.execute(
            "SELECT desired, revision FROM features WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            raise UnknownFeatureError(f"unknown feature: '{key}'")

        old_desired = bool(row["desired"])
        new_desired = bool(desired)
        current_revision = int(row["revision"])
        if old_desired == new_desired:
            return current_revision

        new_revision = current_revision + 1

        conn.execute(
            "UPDATE features SET desired = ?, revision = ?, status = 'pending', reason = NULL "
            "WHERE key = ?",
            (1 if new_desired else 0, new_revision, key),
        )
        change = {
            "from": old_desired,
            "to": new_desired,
            "revision": new_revision,
        }
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                clean_actor,
                "feature.set",
                key,
                json.dumps(change, sort_keys=True),
            ),
        )
        return new_revision


def toggle(
    conn: sqlite3.Connection,
    key: str,
    desired: bool,
    capabilities: Capabilities,
    *,
    actor: str,
    manifests: Iterable[FeatureManifest] = MANIFESTS,
) -> int:
    """Validate and update a feature toggle inside a single ``BEGIN IMMEDIATE`` transaction."""
    if len(key) > MAX_KEY_LENGTH:
        raise ToggleError(f"feature key exceeds {MAX_KEY_LENGTH} characters")

    clean_actor = actor.strip()
    if not clean_actor:
        raise ToggleError("actor must not be empty")
    if len(actor) > MAX_ACTOR_LENGTH:
        raise ToggleError(f"actor exceeds {MAX_ACTOR_LENGTH} characters")

    manifest_tuple = tuple(manifests)
    by_key = {m.key: m for m in manifest_tuple}
    if key not in by_key:
        raise UnknownFeatureError(f"unknown feature: '{key}'")

    with transaction(conn):
        row = conn.execute(
            "SELECT desired, revision FROM features WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            raise UnknownFeatureError(f"unknown feature: '{key}'")
        if bool(row["desired"]) == bool(desired):
            return int(row["revision"])

        validate_toggle(conn, key, desired, capabilities, manifests=manifest_tuple)
        return set_desired(conn, key, desired, actor=actor, manifests=manifest_tuple)


def mark_applied(
    conn: sqlite3.Connection,
    key: str,
    revision: int,
    status: str,
    reason: str | None = None,
) -> bool:
    """Update reconciliation status only if ``revision`` still matches the stored revision."""
    if status not in _APPLIED_STATUSES:
        allowed = ", ".join(sorted(_APPLIED_STATUSES))
        raise ValueError(f"invalid status {status!r}; expected one of ({allowed})")

    with transaction(conn):
        if status == "failed":
            cursor = conn.execute(
                "UPDATE features "
                "SET status = ?, reason = ? "
                "WHERE key = ? AND revision = ?",
                (status, reason, key, revision),
            )
        else:
            cursor = conn.execute(
                "UPDATE features "
                "SET applied_revision = ?, status = ?, reason = ? "
                "WHERE key = ? AND revision = ?",
                (revision, status, reason, key, revision),
            )
        return cursor.rowcount > 0
