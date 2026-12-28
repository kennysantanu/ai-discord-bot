"""Tests for aibot.core.registry."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from aibot.core.db import connect, transaction
from aibot.core.migrate import default_migrations_dir, migrate
from aibot.core.registry import (
    MANIFESTS,
    MAX_ACTOR_LENGTH,
    MAX_KEY_LENGTH,
    Capabilities,
    FeatureManifest,
    FeatureState,
    RegistryError,
    ToggleError,
    list_features,
    mark_applied,
    seed_features,
    set_desired,
    toggle,
    validate_registry,
    validate_toggle,
)

class TestValidateRegistry(unittest.TestCase):
    def test_default_manifests_valid(self) -> None:
        validate_registry(MANIFESTS)

    def test_empty_key_name_or_description_rejected(self) -> None:
        cases = [
            FeatureManifest(key="", name="A", description="Desc", extension=None),
            FeatureManifest(key="a", name="  ", description="Desc", extension=None),
            FeatureManifest(key="a", name="A", description="", extension=None),
        ]
        for manifest in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(RegistryError):
                    validate_registry((manifest,))

    def test_duplicate_key_rejected(self) -> None:
        manifests = (
            FeatureManifest(key="a", name="A", description="First", extension=None),
            FeatureManifest(key="a", name="A2", description="Second", extension=None),
        )
        with self.assertRaises(RegistryError):
            validate_registry(manifests)

    def test_duplicate_command_root_rejected(self) -> None:
        manifests = (
            FeatureManifest(
                key="a",
                name="A",
                description="First",
                extension="modules.a.cog",
                commands=("dl",),
            ),
            FeatureManifest(
                key="b",
                name="B",
                description="Second",
                extension="modules.b.cog",
                commands=("dl",),
            ),
        )
        with self.assertRaises(RegistryError):
            validate_registry(manifests)

    def test_commands_without_extension_rejected(self) -> None:
        manifest = FeatureManifest(
            key="a",
            name="A",
            description="No extension",
            extension=None,
            commands=("foo",),
        )
        with self.assertRaises(RegistryError):
            validate_registry((manifest,))

    def test_listener_only_extension_accepted(self) -> None:
        manifest = FeatureManifest(
            key="a",
            name="A",
            description="No commands",
            extension="modules.a.cog",
            commands=(),
        )
        validate_registry((manifest,))

    def test_default_manifests_include_reaction_roles_default_off(self) -> None:
        by_key = {m.key: m for m in MANIFESTS}
        self.assertEqual(set(by_key), {"deadlock", "reaction_roles", "chat"})

        dl = by_key["deadlock"]
        self.assertFalse(dl.default_enabled)
        self.assertEqual(dl.commands, ("dl",))
        self.assertEqual(dl.extension, "modules.deadlock.cog")

        rr = by_key["reaction_roles"]
        self.assertFalse(rr.default_enabled)
        self.assertEqual(rr.commands, ())
        self.assertEqual(rr.extension, "modules.reaction_roles.cog")
        self.assertEqual(rr.requires_intents, ("guild_reactions", "guild_messages"))

        chat = by_key["chat"]
        self.assertEqual(chat.name, "Chat")
        self.assertEqual(
            chat.description,
            "Respond to Discord mentions and replies, with optional tools and web search.",
        )
        self.assertEqual(chat.extension, "modules.chat.cog")
        self.assertEqual(chat.commands, ())
        self.assertEqual(chat.requires_intents, ())
        self.assertFalse(chat.requires_llm)
        self.assertEqual(chat.depends_on, ())
        self.assertFalse(chat.default_enabled)

    def test_unknown_dependency_rejected(self) -> None:
        manifest = FeatureManifest(
            key="a",
            name="A",
            description="Missing dep",
            extension=None,
            depends_on=("missing",),
        )
        with self.assertRaises(RegistryError):
            validate_registry((manifest,))

    def test_self_dependency_rejected(self) -> None:
        manifest = FeatureManifest(
            key="a",
            name="A",
            description="Self dep",
            extension=None,
            depends_on=("a",),
        )
        with self.assertRaises(RegistryError):
            validate_registry((manifest,))

    def test_dependency_cycle_rejected(self) -> None:
        manifests = (
            FeatureManifest(key="a", name="A", description="A", extension=None, depends_on=("b",)),
            FeatureManifest(key="b", name="B", description="B", extension=None, depends_on=("c",)),
            FeatureManifest(key="c", name="C", description="C", extension=None, depends_on=("a",)),
        )
        with self.assertRaises(RegistryError):
            validate_registry(manifests)


class TestRegistryDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmpdir.name) / "registry.db")
        with default_migrations_dir() as migrations_dir:
            migrate(self.conn, migrations_dir)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_seed_is_idempotent_and_preserves_edited_rows(self) -> None:
        # Fresh database: all three production features seed disabled at rev 0.
        inserted = seed_features(self.conn, MANIFESTS)
        self.assertEqual(inserted, 3)

        states = {s.key: s for s in list_features(self.conn)}
        self.assertEqual(set(states), {"deadlock", "reaction_roles", "chat"})
        for key in ("deadlock", "reaction_roles", "chat"):
            self.assertEqual(
                states[key],
                FeatureState(
                    key=key,
                    desired=False,
                    revision=0,
                    applied_revision=0,
                    status="disabled",
                    reason=None,
                ),
            )

        # Edit deadlock row, then re-seed: existing row must be untouched.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 1, revision = 3, applied_revision = 3, "
                "status = 'applied', reason = 'manual' WHERE key = 'deadlock'"
            )

        self.assertEqual(seed_features(self.conn, MANIFESTS), 0)
        after = {s.key: s for s in list_features(self.conn)}
        self.assertEqual(after["deadlock"].desired, True)
        self.assertEqual(after["deadlock"].revision, 3)
        self.assertEqual(after["deadlock"].applied_revision, 3)
        self.assertEqual(after["deadlock"].status, "applied")
        self.assertEqual(after["deadlock"].reason, "manual")

        # Upgrade case: legacy database with only deadlock and reaction_roles rows.
        upgrade_conn = connect(Path(self._tmpdir.name) / "upgrade.db")
        try:
            with default_migrations_dir() as migrations_dir:
                migrate(upgrade_conn, migrations_dir)
            with transaction(upgrade_conn):
                upgrade_conn.execute(
                    "INSERT INTO features (key, desired, revision, applied_revision, status, reason) "
                    "VALUES ('deadlock', 1, 4, 4, 'applied', 'kept')"
                )
                upgrade_conn.execute(
                    "INSERT INTO features (key, desired, revision, applied_revision, status, reason) "
                    "VALUES ('reaction_roles', 0, 2, 2, 'disabled', 'paused')"
                )

            self.assertEqual(seed_features(upgrade_conn, MANIFESTS), 1)
            upgraded = {s.key: s for s in list_features(upgrade_conn)}
            self.assertEqual(
                upgraded["deadlock"],
                FeatureState(
                    key="deadlock",
                    desired=True,
                    revision=4,
                    applied_revision=4,
                    status="applied",
                    reason="kept",
                ),
            )
            self.assertEqual(
                upgraded["reaction_roles"],
                FeatureState(
                    key="reaction_roles",
                    desired=False,
                    revision=2,
                    applied_revision=2,
                    status="disabled",
                    reason="paused",
                ),
            )
            self.assertEqual(
                upgraded["chat"],
                FeatureState(
                    key="chat",
                    desired=False,
                    revision=0,
                    applied_revision=0,
                    status="disabled",
                    reason=None,
                ),
            )
            self.assertEqual(seed_features(upgrade_conn, MANIFESTS), 0)
        finally:
            upgrade_conn.close()

    def test_toggle_validation_matrix(self) -> None:
        manifests = (
            FeatureManifest(
                key="base",
                name="Base",
                description="Base feature",
                extension="modules.base.cog",
                commands=("base",),
                default_enabled=False,
            ),
            FeatureManifest(
                key="chat",
                name="Chat",
                description="Chat feature",
                extension="modules.chat.cog",
                commands=("chat",),
                requires_llm=True,
                requires_intents=("message_content",),
                depends_on=("base",),
                default_enabled=False,
            ),
        )
        validate_registry(manifests)
        seed_features(self.conn, manifests)

        full_caps = Capabilities(
            has_llm=True,
            intents=frozenset({"message_content"}),
            available_extensions=frozenset({"modules.base.cog", "modules.chat.cog"}),
        )

        # Unknown key.
        with self.assertRaisesRegex(ToggleError, r"unknown feature: 'nope'"):
            validate_toggle(self.conn, "nope", True, full_caps, manifests=manifests)

        # Key too long.
        long_key = "k" * (MAX_KEY_LENGTH + 1)
        with self.assertRaisesRegex(
            ToggleError, rf"feature key exceeds {MAX_KEY_LENGTH} characters"
        ):
            validate_toggle(self.conn, long_key, True, full_caps, manifests=manifests)

        # Missing extension.
        no_ext_caps = Capabilities(
            has_llm=True,
            intents=frozenset({"message_content"}),
            available_extensions=frozenset(),
        )
        with self.assertRaisesRegex(
            ToggleError, r"extension 'modules\.base\.cog' is not available"
        ):
            validate_toggle(self.conn, "base", True, no_ext_caps, manifests=manifests)

        # Unmet dependency (base is disabled).
        with self.assertRaisesRegex(
            ToggleError, r"dependency 'base' must be desired and applied"
        ):
            validate_toggle(self.conn, "chat", True, full_caps, manifests=manifests)

        # Unmet dependency (base is desired, but still pending, not applied).
        base_rev = set_desired(self.conn, "base", True, actor="admin", manifests=manifests)
        with self.assertRaisesRegex(
            ToggleError, r"dependency 'base' must be desired and applied"
        ):
            validate_toggle(self.conn, "chat", True, full_caps, manifests=manifests)

        # Mark base applied before checking chat capability requirements so the
        # dependency check cannot mask a missing LLM or intent check.
        self.assertTrue(mark_applied(self.conn, "base", base_rev, "applied"))

        # Missing LLM (dependency base is already applied).
        no_llm_caps = Capabilities(
            has_llm=False,
            intents=frozenset({"message_content"}),
            available_extensions=frozenset({"modules.base.cog", "modules.chat.cog"}),
        )
        with self.assertRaisesRegex(ToggleError, r"LLM capability is required"):
            validate_toggle(self.conn, "chat", True, no_llm_caps, manifests=manifests)

        # Missing intent (dependency base is already applied).
        no_intent_caps = Capabilities(
            has_llm=True,
            intents=frozenset(),
            available_extensions=frozenset({"modules.base.cog", "modules.chat.cog"}),
        )
        with self.assertRaisesRegex(
            ToggleError, r"missing required intent\(s\): message_content"
        ):
            validate_toggle(self.conn, "chat", True, no_intent_caps, manifests=manifests)

        # All capabilities + applied dependency -> enabling chat now passes!
        validate_toggle(self.conn, "chat", True, full_caps, manifests=manifests)

        # Enabling chat means disabling base is now blocked by desired dependent.
        set_desired(self.conn, "chat", True, actor="admin", manifests=manifests)
        with self.assertRaisesRegex(
            ToggleError, r"dependent feature\(s\) still enabled: chat"
        ):
            validate_toggle(self.conn, "base", False, full_caps, manifests=manifests)

        # Disabling chat is allowed, and once chat is reconciled disabled, disabling base is allowed.
        validate_toggle(self.conn, "chat", False, full_caps, manifests=manifests)
        chat_disable_rev = set_desired(self.conn, "chat", False, actor="admin", manifests=manifests)
        with self.assertRaisesRegex(
            ToggleError, r"dependent feature\(s\) not yet disabled: chat"
        ):
            validate_toggle(self.conn, "base", False, full_caps, manifests=manifests)
        self.assertTrue(mark_applied(self.conn, "chat", chat_disable_rev, "disabled"))
        validate_toggle(self.conn, "base", False, full_caps, manifests=manifests)

    def test_set_desired_bumps_revision_and_writes_single_audit_row(self) -> None:
        seed_features(self.conn, MANIFESTS)

        with self.assertRaisesRegex(ToggleError, r"unknown feature: 'unknown'"):
            set_desired(self.conn, "unknown", True, actor="admin")

        rev = set_desired(self.conn, "deadlock", True, actor="admin")
        self.assertEqual(rev, 1)

        state = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertEqual(state.key, "deadlock")
        self.assertTrue(state.desired)
        self.assertEqual(state.revision, 1)
        self.assertEqual(state.status, "pending")
        self.assertIsNone(state.reason)

        audit_rows = self.conn.execute("SELECT * FROM audit_log").fetchall()
        self.assertEqual(len(audit_rows), 1)
        entry = audit_rows[0]
        self.assertEqual(entry["actor"], "admin")
        self.assertEqual(entry["action"], "feature.set")
        self.assertEqual(entry["target"], "deadlock")
        self.assertEqual(
            json.loads(entry["change_json"]),
            {"from": False, "to": True, "revision": 1},
        )

    def test_toggle_happy_path(self) -> None:
        seed_features(self.conn, MANIFESTS)
        caps = Capabilities(
            has_llm=False,
            intents=frozenset(),
            available_extensions=frozenset({"modules.deadlock.cog"}),
        )

        rev = toggle(self.conn, "deadlock", True, caps, actor="admin")
        self.assertEqual(rev, 1)

        state = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertEqual(state.key, "deadlock")
        self.assertTrue(state.desired)
        self.assertEqual(state.revision, 1)
        self.assertEqual(state.status, "pending")
        self.assertIsNone(state.reason)

        audit_rows = self.conn.execute("SELECT * FROM audit_log").fetchall()
        self.assertEqual(len(audit_rows), 1)
        self.assertEqual(audit_rows[0]["actor"], "admin")
        self.assertEqual(audit_rows[0]["action"], "feature.set")
        self.assertEqual(audit_rows[0]["target"], "deadlock")
        self.assertEqual(
            json.loads(audit_rows[0]["change_json"]),
            {"from": False, "to": True, "revision": 1},
        )

    def test_toggle_noop_returns_current_revision_even_when_capability_missing(self) -> None:
        manifests = (
            FeatureManifest(
                key="chat",
                name="Chat",
                description="Chat feature",
                extension="modules.chat.cog",
                commands=("chat",),
                requires_llm=True,
                requires_intents=("message_content",),
                default_enabled=False,
            ),
        )
        seed_features(self.conn, manifests)

        full_caps = Capabilities(
            has_llm=True,
            intents=frozenset({"message_content"}),
            available_extensions=frozenset({"modules.chat.cog"}),
        )
        enabled_rev = toggle(
            self.conn,
            "chat",
            True,
            full_caps,
            actor="admin",
            manifests=manifests,
        )
        self.assertEqual(enabled_rev, 1)

        missing_caps = Capabilities(
            has_llm=False,
            intents=frozenset(),
            available_extensions=frozenset(),
        )
        rev = toggle(
            self.conn,
            "chat",
            True,
            missing_caps,
            actor="admin",
            manifests=manifests,
        )
        self.assertEqual(rev, 1)

        state = list_features(self.conn)[0]
        self.assertTrue(state.desired)
        self.assertEqual(state.revision, 1)
        audit_count = self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        self.assertEqual(audit_count, 1)

    def test_mark_applied_current_vs_stale_revision(self) -> None:
        seed_features(self.conn, MANIFESTS)
        caps = Capabilities(
            has_llm=False,
            intents=frozenset(),
            available_extensions=frozenset({"modules.deadlock.cog"}),
        )
        rev = toggle(self.conn, "deadlock", True, caps, actor="admin")
        self.assertEqual(rev, 1)

        # Stale revision returns False and leaves row untouched.
        self.assertFalse(mark_applied(self.conn, "deadlock", 0, "applied", reason="stale"))
        unchanged = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertEqual(unchanged.applied_revision, 0)
        self.assertEqual(unchanged.status, "pending")
        self.assertIsNone(unchanged.reason)

        # Current revision returns True and updates status/applied_revision/reason.
        self.assertTrue(mark_applied(self.conn, "deadlock", 1, "applied", reason="applied"))
        updated = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertEqual(updated.applied_revision, 1)
        self.assertEqual(updated.status, "applied")
        self.assertEqual(updated.reason, "applied")

    def test_mark_applied_failed_leaves_applied_revision_untouched(self) -> None:
        seed_features(self.conn, MANIFESTS)
        rev1 = set_desired(self.conn, "deadlock", True, actor="admin")
        self.assertEqual(rev1, 1)
        self.assertTrue(mark_applied(self.conn, "deadlock", 1, "applied"))

        rev2 = set_desired(self.conn, "deadlock", False, actor="admin")
        self.assertEqual(rev2, 2)
        self.assertTrue(mark_applied(self.conn, "deadlock", 2, "failed", reason="unload boom"))

        state = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertEqual(state.revision, 2)
        self.assertEqual(state.applied_revision, 1)
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.reason, "unload boom")

    def test_toggle_rolls_back_when_audit_insert_fails(self) -> None:
        seed_features(self.conn, MANIFESTS)
        caps = Capabilities(
            has_llm=False,
            intents=frozenset(),
            available_extensions=frozenset({"modules.deadlock.cog"}),
        )

        with transaction(self.conn):
            self.conn.execute("DROP TABLE audit_log")

        with self.assertRaises(sqlite3.OperationalError):
            toggle(self.conn, "deadlock", True, caps, actor="admin")

        state = {s.key: s for s in list_features(self.conn)}["deadlock"]
        self.assertFalse(state.desired)
        self.assertEqual(state.revision, 0)

    def test_toggle_and_set_desired_reject_key_and_actor_limits(self) -> None:
        seed_features(self.conn, MANIFESTS)
        caps = Capabilities(
            has_llm=False,
            intents=frozenset(),
            available_extensions=frozenset({"modules.deadlock.cog"}),
        )
        long_key = "k" * (MAX_KEY_LENGTH + 1)
        long_actor = "a" * (MAX_ACTOR_LENGTH + 1)

        with self.assertRaisesRegex(
            ToggleError, rf"feature key exceeds {MAX_KEY_LENGTH} characters"
        ):
            toggle(self.conn, long_key, False, caps, actor="admin")
        with self.assertRaisesRegex(
            ToggleError, rf"feature key exceeds {MAX_KEY_LENGTH} characters"
        ):
            set_desired(self.conn, long_key, False, actor="admin")

        with self.assertRaisesRegex(
            ToggleError, rf"actor exceeds {MAX_ACTOR_LENGTH} characters"
        ):
            toggle(self.conn, "deadlock", False, caps, actor=long_actor)
        with self.assertRaisesRegex(
            ToggleError, rf"actor exceeds {MAX_ACTOR_LENGTH} characters"
        ):
            set_desired(self.conn, "deadlock", False, actor=long_actor)

        for empty_actor in ("", "   "):
            with self.subTest(actor=empty_actor):
                with self.assertRaisesRegex(ToggleError, r"actor must not be empty"):
                    toggle(self.conn, "deadlock", False, caps, actor=empty_actor)
                with self.assertRaisesRegex(ToggleError, r"actor must not be empty"):
                    set_desired(self.conn, "deadlock", False, actor=empty_actor)

    def test_key_without_manifest_rejected(self) -> None:
        seed_features(self.conn, MANIFESTS)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO features (key, desired, revision, applied_revision, status, reason) "
                "VALUES ('orphan', 0, 0, 0, 'disabled', NULL)"
            )
        caps = Capabilities(
            has_llm=True,
            intents=frozenset(),
            available_extensions=frozenset({"modules.deadlock.cog"}),
        )

        with self.assertRaisesRegex(ToggleError, r"unknown feature: 'orphan'"):
            validate_toggle(self.conn, "orphan", True, caps)
        with self.assertRaisesRegex(ToggleError, r"unknown feature: 'orphan'"):
            set_desired(self.conn, "orphan", True, actor="admin")
        with self.assertRaisesRegex(ToggleError, r"unknown feature: 'orphan'"):
            toggle(self.conn, "orphan", True, caps, actor="admin")


if __name__ == "__main__":
    unittest.main()
