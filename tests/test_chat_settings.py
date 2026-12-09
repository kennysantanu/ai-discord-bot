"""Focused SQLite storage tests for aibot.core.chat_settings and 006_chat_settings.sql."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

import aibot.core.chat_settings as chat_settings_mod
from aibot.core.chat_emoji import normalize_ack_emoji
from aibot.core.character_cards import (
    CharacterCardConflictError,
    count_card_assignments,
    delete_character_card,
    import_character_card,
)
from aibot.core.chat_settings import (
    CHAT_BEHAVIOR_TOGGLES,
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_FALLBACK_REPLY,
    HAS_CRYPTOGRAPHY,
    MAX_CONTEXT_TOKENS,
    MIN_CONTEXT_TOKENS,
    PRIVACY_FIELDS,
    ChannelOverrideChange,
    ChatKeyOriginMismatchError,
    ChatKeyUnreadableError,
    ChatProfilesUpdate,
    ChatSettingsConflictError,
    ChatSettingsMissingError,
    ChatSettingsUpdate,
    ChatSettingsValidationError,
    KeyAction,
    PrivacySettings,
    StoredKeyStatus,
    canonical_origin,
    canonicalize_base_url,
    capture_mention_snapshot,
    commit_chat_settings_update,
    decrypt_api_key,
    disable_chat_settings,
    ensure_default_chat_key,
    get_chat_settings_revision,
    list_channel_chat_overrides,
    load_channel_chat_override,
    load_chat_settings_row,
    load_chat_settings_view,
    load_runtime_chat_settings,
    prepare_chat_settings_update,
    update_chat_behavior,
    update_chat_privacy,
    update_chat_profiles,
    update_chat_settings,
)
from aibot.core.config import Secret
from aibot.core.db import connect, transaction
from aibot.core.migrate import current_version, default_migrations_dir, latest_migration_version, migrate


class TestChatSettingsStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.conn = connect(self.tmp / "chat.db")
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def _write_key_file(self, name: str = "chat.key") -> Path:
        assert chat_settings_mod.Fernet is not None
        path = self.tmp / name
        path.write_bytes(chat_settings_mod.Fernet.generate_key())
        return path

    def test_migration_006_seeds_singleton_and_enforces_constraints(self) -> None:
        row = load_chat_settings_row(self.conn)
        self.assertEqual(row.revision, 0)
        self.assertFalse(row.enabled)
        self.assertEqual(row.fallback_reply, DEFAULT_FALLBACK_REPLY)
        self.assertIsNone(row.base_url)
        self.assertIsNone(row.model)
        self.assertIsNone(row.api_key_ciphertext)
        self.assertFalse(row.has_api_key)
        self.assertEqual(row.updated_at, "1970-01-01T00:00:00+00:00")
        self.assertEqual(get_chat_settings_revision(self.conn), 0)

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute(
                    "INSERT INTO chat_settings (id, updated_at) "
                    "VALUES (2, '2026-12-07T00:00:00+00:00')"
                )

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute("UPDATE chat_settings SET revision = -1 WHERE id = 1")

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute("UPDATE chat_settings SET enabled = 2 WHERE id = 1")

    def test_upgrade_from_005_preserves_data_and_seeds_chat_settings(self) -> None:
        upgrade_db = self.tmp / "upgrade_005.db"
        mig_005_dir = self.tmp / "mig_005"
        mig_005_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
                "005_channels.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_005_dir / name)

        uconn = connect(upgrade_db)
        try:
            self.assertEqual(migrate(uconn, mig_005_dir), [1, 2, 3, 4, 5])
            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO config (key, value_json) VALUES ('keep_me', '\"yes\"')"
                )
            latest = latest_migration_version()
            self.assertEqual(migrate(uconn), list(range(6, latest + 1)))
            self.assertEqual(current_version(uconn), latest)

            kept = uconn.execute(
                "SELECT value_json FROM config WHERE key = 'keep_me'"
            ).fetchone()
            self.assertEqual(kept["value_json"], '"yes"')

            seeded = load_chat_settings_row(uconn)
            self.assertEqual(seeded.revision, 0)
            self.assertFalse(seeded.enabled)
            self.assertEqual(seeded.fallback_reply, DEFAULT_FALLBACK_REPLY)
            self.assertIsNone(seeded.base_url)
            self.assertIsNone(seeded.model)
            self.assertIsNone(seeded.api_key_ciphertext)
            self.assertEqual(seeded.context_messages, 10)
        finally:
            uconn.close()

    def test_prompt_leakage_privacy_round_trips_to_runtime_and_snapshot(self) -> None:
        self.conn.execute(
            "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
            "VALUES ('7', '10', '2026-01-01T00:00:00+00:00', 'test')"
        )
        before = capture_mention_snapshot(self.conn, guild_id=7, channel_id=10)
        assert before is not None
        self.assertTrue(before.settings.privacy.privacy_prompt_leakage)

        updated = update_chat_privacy(
            self.conn,
            replace(before.settings.privacy, privacy_prompt_leakage=False),
            expected_revision=before.settings.revision,
            actor="admin",
        )
        after = capture_mention_snapshot(self.conn, guild_id=7, channel_id=10)
        assert after is not None
        self.assertEqual(after.settings.revision, before.settings.revision + 1)
        self.assertEqual(after.settings, updated)
        self.assertTrue(before.settings.privacy.privacy_prompt_leakage)
        self.assertFalse(after.settings.privacy.privacy_prompt_leakage)
        self.assertTrue(after.settings.privacy.core_filters_enabled)
        self.assertEqual(load_runtime_chat_settings(self.conn, key_file=None).privacy, updated.privacy)
        self.assertEqual(load_chat_settings_view(self.conn, key_file=None).privacy, updated.privacy)

        off = PrivacySettings(**dict.fromkeys(PRIVACY_FIELDS, False))
        prompt_only = replace(off, privacy_prompt_leakage=True)
        self.assertTrue(prompt_only.enabled)
        self.assertFalse(prompt_only.core_filters_enabled)

    def test_chat_behavior_round_trips_through_all_settings_reads(self) -> None:
        self.conn.execute(
            "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
            "VALUES ('7', '10', '2026-01-01T00:00:00+00:00', 'test')"
        )
        row = load_chat_settings_row(self.conn)
        self.assertTrue(all(getattr(row, name) is True for name in CHAT_BEHAVIOR_TOGGLES))
        self.assertEqual(row.ack_emoji, "👀")
        updated = update_chat_behavior(
            self.conn,
            expected_revision=row.revision,
            actor="admin",
            reply_trigger_enabled=False,
            ack_reaction_enabled=False,
            typing_indicator_enabled=False,
            ack_emoji=" <:wave_2:123> ",
        )
        self.assertEqual(updated.revision, row.revision + 1)
        self.assertEqual(updated.ack_emoji, "wave_2:123")
        self.assertEqual(load_chat_settings_row(self.conn), updated)
        snapshot = capture_mention_snapshot(self.conn, guild_id=7, channel_id=10)
        self.assertEqual(snapshot.settings, updated)
        for enabled in (False, True):
            with self.subTest(generated_replies=enabled):
                if enabled:
                    self.conn.execute(
                        "UPDATE chat_settings SET enabled = 1, base_url = ?, model = ? "
                        "WHERE id = 1", ("https://example.com/v1", "fixture")
                    )
                for settings in (
                    load_chat_settings_view(self.conn, key_file=None),
                    load_runtime_chat_settings(self.conn, key_file=None),
                ):
                    self.assertEqual(settings.ack_emoji, updated.ack_emoji)
                    for name in CHAT_BEHAVIOR_TOGGLES:
                        self.assertIs(getattr(settings, name), False)

    def test_malformed_stored_emoji_is_read_verbatim(self) -> None:
        self.conn.execute(
            "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
            "VALUES ('7', '10', '2026-01-01T00:00:00+00:00', 'test')"
        )
        malformed = " 👀👀 "
        self.conn.execute("UPDATE chat_settings SET ack_emoji = ? WHERE id = 1", (malformed,))
        snapshot = capture_mention_snapshot(self.conn, guild_id=7, channel_id=10)
        self.assertEqual(snapshot.settings.ack_emoji, malformed)
        self.assertEqual(load_chat_settings_view(self.conn, key_file=None).ack_emoji, malformed)
        self.assertEqual(load_runtime_chat_settings(self.conn, key_file=None).ack_emoji, malformed)

    def test_ack_emoji_accepts_qualified_unicode_and_normalizes_discord_emoji(self) -> None:
        for emoji in (
            "👀", "☀️", "👍🏽", "👨‍👩‍👧‍👦", "1️⃣", "🇺🇸",
            "🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
            "🧑‍🩰", "😶‍🌫",
        ):
            with self.subTest(emoji=emoji):
                self.assertEqual(normalize_ack_emoji(f" {emoji} "), emoji)
        for raw in ("ok:1", "<:ok:1>", "<a:ok:1>", " " * 60 + "ok:1"):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_ack_emoji(raw), "ok:1")
        limit = "a" * 32 + ":18446744073709551615"
        self.assertEqual(normalize_ack_emoji(limit), limit)

    def test_ack_emoji_rejects_invalid_inputs(self) -> None:
        for raw in (
            "", "   ", "text", "👀👀", "👀\n", "👀\x7f", "👀\x85", "\ud800",
            "\u200d", "\ufe0f", "\U000e0067", "\u00a0👀", "☀", "🏽",
            "a:1", "a" * 33 + ":1", "bad-name:1", "ññ:1", "ok:١",
            "ok:0", "ok:01", "ok:+1", "ok:18446744073709551616", "ok:" + "1" * 21,
            "<a:ok:1", "<b:ok:1>", " " * 64 + "👀",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_ack_emoji(raw)

    def test_missing_singleton_row_raises_missing_error(self) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM chat_settings WHERE id = 1")

        with self.assertRaises(ChatSettingsMissingError) as row_cm:
            load_chat_settings_row(self.conn)
        self.assertEqual(row_cm.exception.category, "settings_row_missing")

        with self.assertRaises(ChatSettingsMissingError):
            get_chat_settings_revision(self.conn)

        with self.assertRaises(ChatSettingsMissingError):
            disable_chat_settings(self.conn, expected_revision=0, actor="panel")

    def test_url_canonicalization_and_validation(self) -> None:
        self.assertEqual(
            canonicalize_base_url("HTTPS://Example.COM:443/v1/"),
            "https://example.com/v1",
        )
        self.assertEqual(
            canonical_origin("HTTPS://Example.COM/v1/"),
            "https://example.com:443",
        )
        self.assertEqual(
            canonicalize_base_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/v1",
        )
        self.assertEqual(
            canonical_origin("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080",
        )

        invalid_urls = [
            "https://[broken",
            "ftp://example.com/v1",
            "https://user:pass@example.com/v1",
            "https://example.com/v1?x=1",
            "https://example.com/v1#frag",
            "https://example.com/v1/../v2",
            "http://[::ffff:127.0.0.1]:8080/v1",
        ]
        for bad in invalid_urls:
            with self.subTest(url=bad):
                with self.assertRaises(ChatSettingsValidationError) as cm:
                    canonicalize_base_url(bad)
                self.assertEqual(cm.exception.category, "invalid_base_url")

    def test_keyless_update_cas_conflict_and_redacted_audit(self) -> None:
        fixed_now = datetime(2026, 12, 7, 1, 2, 3, tzinfo=timezone.utc)
        saved = update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=True,
                fallback_reply="  busy right now  ",
                base_url="HTTPS://Api.Example.com:443/v1/",
                model="  gpt-4o-mini  ",
                key_action=KeyAction.RETAIN,
            ),
            key_file=None,
            actor="panel-admin",
            now=fixed_now,
        )
        self.assertEqual(saved.revision, 1)
        self.assertTrue(saved.enabled)
        self.assertEqual(saved.fallback_reply, "busy right now")
        self.assertEqual(saved.base_url, "https://api.example.com/v1")
        self.assertEqual(saved.model, "gpt-4o-mini")
        self.assertIsNone(saved.api_key_ciphertext)
        self.assertEqual(saved.updated_at, "2026-12-07T01:02:03+00:00")

        runtime = load_runtime_chat_settings(self.conn, key_file=None)
        self.assertTrue(runtime.enabled)
        self.assertEqual(runtime.revision, 1)
        self.assertEqual(runtime.base_url, "https://api.example.com/v1")
        self.assertEqual(runtime.canonical_origin, "https://api.example.com:443")
        self.assertEqual(runtime.model, "gpt-4o-mini")
        self.assertIsNone(runtime.api_key)

        audit = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'chat.settings.update'"
        ).fetchone()
        self.assertIsNotNone(audit)
        self.assertEqual(audit["actor"], "panel-admin")
        self.assertEqual(audit["target"], "chat_settings")
        self.assertNotIn("busy right now", audit["change_json"])
        change = json.loads(audit["change_json"])
        self.assertEqual(
            change,
            {
                "base_url": "https://api.example.com/v1",
                "enabled": True,
                "fallback_changed": True,
                "fallback_length": len("busy right now"),
                "has_api_key": False,
                "key_action": "retain",
                "model": "gpt-4o-mini",
                "revision": 1,
            },
        )

        # Two updates prepared against the same revision: second commit hits CAS conflict.
        current = load_chat_settings_row(self.conn)
        first_prepared = prepare_chat_settings_update(
            current,
            ChatSettingsUpdate(
                expected_revision=1,
                enabled=True,
                fallback_reply="fallback one",
                base_url=current.base_url,
                model=current.model,
            ),
            key_file=None,
        )
        second_prepared = prepare_chat_settings_update(
            current,
            ChatSettingsUpdate(
                expected_revision=1,
                enabled=True,
                fallback_reply="fallback two",
                base_url=current.base_url,
                model=current.model,
            ),
            key_file=None,
        )
        self.assertFalse(first_prepared.requires_probe)
        self.assertTrue(first_prepared.fallback_changed)

        committed = commit_chat_settings_update(self.conn, first_prepared, actor="panel-a")
        self.assertEqual(committed.revision, 2)
        self.assertEqual(committed.fallback_reply, "fallback one")

        with self.assertRaises(ChatSettingsConflictError) as conflict_cm:
            commit_chat_settings_update(self.conn, second_prepared, actor="panel-b")
        self.assertEqual(conflict_cm.exception.category, "revision_conflict")
        self.assertEqual(conflict_cm.exception.expected_revision, 1)
        self.assertEqual(conflict_cm.exception.actual_revision, 2)

        latest = load_chat_settings_row(self.conn)
        self.assertEqual(latest.revision, 2)
        self.assertEqual(latest.fallback_reply, "fallback one")

    def test_non_ascii_hosts_rejected_without_domain_remapping(self) -> None:
        for host in ("straße.example", "ς.example", "a\u200db.example", "a\u200cb.example", "café.example", "K.example"):
            with self.subTest(host=host):
                with self.assertRaises(ChatSettingsValidationError) as cm:
                    canonicalize_base_url(f"https://{host}/v1")
                self.assertEqual(cm.exception.category, "invalid_base_url")
        self.assertEqual(
            canonicalize_base_url("HTTPS://XN--STRAE-OQA.EXAMPLE:443/v1/"),
            "https://xn--strae-oqa.example/v1",
        )

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_disable_with_provider_edits_retains_unreadable_key_without_decryption(self) -> None:
        key_file = self._write_key_file()
        saved = update_chat_settings(
            self.conn, ChatSettingsUpdate(
                0, True, "zzz", "https://provider.example/v1", "fixture-model",
                KeyAction.REPLACE, "fixture-provider-key",
            ), key_file=key_file, actor="fixture",
        )
        invalid_file = self.tmp / "invalid.key"
        invalid_file.write_text("fixture-invalid-fernet-key")
        unusable_files = (None, self.tmp / "missing.key", invalid_file, self._write_key_file("other.key"))
        for key_path in (*unusable_files, key_file):
            for base, model in (
                ("HTTPS://PROVIDER.EXAMPLE:443/v2/", "fixture-model"),
                (saved.base_url, "new-model"),
                (saved.base_url, None),
            ):
                with self.subTest(key_path=key_path, base=base, model=model):
                    prepared = prepare_chat_settings_update(
                        saved, ChatSettingsUpdate(saved.revision, False, "offline", base, model),
                        key_file=key_path,
                    )
                    self.assertFalse(prepared.requires_probe)
                    self.assertIsNone(prepared.probe_api_key)
                    self.assertEqual(prepared.api_key_ciphertext, saved.api_key_ciphertext)
        committed = commit_chat_settings_update(self.conn, prepared, actor="fixture")
        self.assertFalse(committed.enabled)
        self.assertEqual(committed.revision, saved.revision + 1)
        self.assertEqual(committed.api_key_ciphertext, saved.api_key_ciphertext)

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_disabled_provider_edits_still_require_readable_retained_key(self) -> None:
        key_file = self._write_key_file()
        saved = update_chat_settings(
            self.conn, ChatSettingsUpdate(
                0, False, "zzz", "https://provider.example/v1", "fixture-model",
                KeyAction.REPLACE, "fixture-provider-key",
            ), key_file=key_file, actor="fixture",
        )
        invalid_file = self.tmp / "invalid.key"
        invalid_file.write_text("fixture-invalid-fernet-key")
        for key_path in (None, self.tmp / "missing.key", invalid_file, self._write_key_file("other.key")):
            for model in ("changed-model", None):
                with self.subTest(key_path=key_path, model=model):
                    with self.assertRaises(ChatSettingsValidationError) as cm:
                        prepare_chat_settings_update(
                            saved, ChatSettingsUpdate(saved.revision, False, "zzz", saved.base_url, model),
                            key_file=key_path,
                        )
                    self.assertEqual(cm.exception.category, "retained_key_unreadable")
        self.assertEqual(load_chat_settings_row(self.conn), saved)
        complete = prepare_chat_settings_update(
            saved, ChatSettingsUpdate(saved.revision, False, "zzz", saved.base_url, "changed-model"),
            key_file=key_file,
        )
        self.assertTrue(complete.requires_probe)
        self.assertEqual(complete.probe_api_key, Secret("fixture-provider-key"))
        incomplete = prepare_chat_settings_update(
            saved, ChatSettingsUpdate(saved.revision, False, "zzz", saved.base_url, None),
            key_file=key_file,
        )
        self.assertFalse(incomplete.requires_probe)

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_disabling_does_not_bypass_explicit_origin_key_action(self) -> None:
        key_file = self._write_key_file()
        saved = update_chat_settings(
            self.conn, ChatSettingsUpdate(
                0, True, "zzz", "https://provider.example/v1", "fixture-model",
                KeyAction.REPLACE, "fixture-provider-key",
            ), key_file=key_file, actor="fixture",
        )
        for old_enabled in (False, True):
            current = replace(saved, enabled=old_enabled)
            for base in ("https://other.example/v1", "https://provider.example:444/v1",
                         "http://provider.example/v1", None):
                with self.subTest(old_enabled=old_enabled, base=base):
                    with self.assertRaises(ChatSettingsValidationError) as cm:
                        prepare_chat_settings_update(
                            current, ChatSettingsUpdate(saved.revision, False, "zzz", base, "fixture-model"),
                            key_file=None,
                        )
                    self.assertEqual(cm.exception.category, "origin_change_requires_key_action")
            cleared = prepare_chat_settings_update(
                current, ChatSettingsUpdate(saved.revision, False, "zzz", "https://other.example/v1",
                                            "fixture-model", KeyAction.CLEAR), key_file=None,
            )
            self.assertIsNone(cleared.api_key_ciphertext)
            self.assertIsNone(cleared.probe_api_key)
            self.assertEqual(cleared.requires_probe, not old_enabled)
            replaced = prepare_chat_settings_update(
                current, ChatSettingsUpdate(saved.revision, False, "zzz", "https://other.example/v1",
                                            "fixture-model", KeyAction.REPLACE, "fixture-new-key"),
                key_file=key_file,
            )
            self.assertEqual(replaced.requires_probe, not old_enabled)
            self.assertEqual(decrypt_api_key(replaced.api_key_ciphertext, "https://other.example:443",
                                            key_file=key_file), Secret("fixture-new-key"))
        self.assertEqual(load_chat_settings_row(self.conn), saved)

    def test_replacement_key_rejected_for_http_even_without_probe_or_key_file(self) -> None:
        initial = load_chat_settings_row(self.conn)
        for old_enabled, new_enabled, model in (
            (True, False, "fixture-model"),
            (False, False, None),
            (False, False, "fixture-model"),
            (False, True, "fixture-model"),
        ):
            with self.subTest(old_enabled=old_enabled, new_enabled=new_enabled, model=model):
                with self.assertRaises(ChatSettingsValidationError) as cm:
                    prepare_chat_settings_update(
                        replace(initial, enabled=old_enabled,
                                base_url="https://provider.example/v1", model="fixture-model"),
                        ChatSettingsUpdate(initial.revision, new_enabled, "zzz", "http://lmstudio.test:1234/v1",
                                           model, KeyAction.REPLACE, "fixture-key"),
                        key_file=None,
                    )
                self.assertEqual(cm.exception.category, "local_credentials_rejected")
        self.assertEqual(load_chat_settings_row(self.conn), initial)

    def test_validation_rejects_incomplete_enabled_provider_and_bad_inputs(self) -> None:
        with self.assertRaises(ChatSettingsValidationError) as cm:
            update_chat_settings(
                self.conn,
                ChatSettingsUpdate(
                    expected_revision=0,
                    enabled=True,
                    fallback_reply="zzz",
                    base_url="https://api.example.com/v1",
                    model=None,
                ),
                key_file=None,
                actor="panel",
            )
        self.assertEqual(cm.exception.category, "enabled_requires_provider")

        with self.assertRaises(ChatSettingsValidationError) as cm:
            update_chat_settings(
                self.conn,
                ChatSettingsUpdate(
                    expected_revision=0,
                    enabled=False,
                    fallback_reply="   ",
                    base_url=None,
                    model=None,
                ),
                key_file=None,
                actor="panel",
            )
        self.assertEqual(cm.exception.category, "invalid_fallback")

        with self.assertRaises(ChatSettingsValidationError) as cm:
            update_chat_settings(
                self.conn,
                ChatSettingsUpdate(
                    expected_revision=0,
                    enabled=False,
                    fallback_reply="zzz",
                    base_url="https://api.example.com/v1",
                    model="gpt-4o-mini",
                    key_action=KeyAction.RETAIN,
                    api_key=Secret("should-not-be-sent"),
                ),
                key_file=None,
                actor="panel",
            )
        self.assertEqual(cm.exception.category, "invalid_key_action")

    def test_disable_chat_settings_uses_cas_and_preserves_provider_fields(self) -> None:
        saved = update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=True,
                fallback_reply="offline",
                base_url="https://api.example.com/v1",
                model="gpt-4o-mini",
            ),
            key_file=None,
            actor="panel",
        )
        self.assertEqual(saved.revision, 1)

        with self.assertRaises(ChatSettingsConflictError) as cm:
            disable_chat_settings(self.conn, expected_revision=0, actor="panel")
        self.assertEqual(cm.exception.expected_revision, 0)
        self.assertEqual(cm.exception.actual_revision, 1)

        disabled = disable_chat_settings(self.conn, expected_revision=1, actor="panel")
        self.assertEqual(disabled.revision, 2)
        self.assertFalse(disabled.enabled)
        self.assertEqual(disabled.fallback_reply, "offline")
        self.assertEqual(disabled.base_url, "https://api.example.com/v1")
        self.assertEqual(disabled.model, "gpt-4o-mini")

        runtime = load_runtime_chat_settings(self.conn, key_file=None)
        self.assertFalse(runtime.enabled)
        self.assertIsNone(runtime.api_key)

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_encrypted_api_key_lifecycle_origin_binding_and_fail_closed(self) -> None:
        key_file = self._write_key_file("primary.key")
        wrong_key_file = self._write_key_file("wrong.key")
        missing_key_file = self.tmp / "does-not-exist.key"
        secret_value = "sk-live-secret-token-987654"

        saved = update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=True,
                fallback_reply="zzz",
                base_url="https://api.example.com/v1",
                model="gpt-4o-mini",
                key_action=KeyAction.REPLACE,
                api_key=Secret(secret_value),
            ),
            key_file=key_file,
            actor="panel-admin",
        )
        self.assertEqual(saved.revision, 1)
        self.assertIsNotNone(saved.api_key_ciphertext)
        assert saved.api_key_ciphertext is not None
        self.assertNotIn(secret_value, saved.api_key_ciphertext)

        # Audit log never records plaintext or ciphertext.
        audit = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.settings.update'"
        ).fetchone()
        self.assertNotIn(secret_value, audit["change_json"])
        self.assertNotIn(saved.api_key_ciphertext, audit["change_json"])
        self.assertTrue(json.loads(audit["change_json"])["has_api_key"])

        # Safe view and runtime load succeed with matching key file.
        view = load_chat_settings_view(self.conn, key_file=key_file)
        self.assertEqual(view.key_status, StoredKeyStatus.CONFIGURED)
        self.assertEqual(view.key_diagnostic, "ok")
        self.assertTrue(view.key_file_ready)
        self.assertTrue(view.has_api_key)

        runtime = load_runtime_chat_settings(self.conn, key_file=key_file)
        self.assertEqual(runtime.api_key, Secret(secret_value))

        # Changing path on the same origin retains the key and decrypts it for probing.
        same_origin = prepare_chat_settings_update(
            saved,
            ChatSettingsUpdate(
                expected_revision=1,
                enabled=True,
                fallback_reply="zzz",
                base_url="https://api.example.com/v2",
                model="gpt-4o-mini",
                key_action=KeyAction.RETAIN,
            ),
            key_file=key_file,
        )
        self.assertTrue(same_origin.requires_probe)
        self.assertEqual(same_origin.probe_api_key, Secret(secret_value))
        self.assertEqual(same_origin.api_key_ciphertext, saved.api_key_ciphertext)

        # Changing origin while retaining a stored key is rejected.
        with self.assertRaises(ChatSettingsValidationError) as origin_cm:
            prepare_chat_settings_update(
                saved,
                ChatSettingsUpdate(
                    expected_revision=1,
                    enabled=True,
                    fallback_reply="zzz",
                    base_url="https://other.example.com/v1",
                    model="gpt-4o-mini",
                    key_action=KeyAction.RETAIN,
                ),
                key_file=key_file,
            )
        self.assertEqual(origin_cm.exception.category, "origin_change_requires_key_action")

        # Direct decryption against a different origin fails closed.
        with self.assertRaises(ChatKeyOriginMismatchError) as mismatch_cm:
            decrypt_api_key(
                saved.api_key_ciphertext,
                "https://other.example.com/v1",
                key_file=key_file,
            )
        self.assertEqual(mismatch_cm.exception.category, "origin_mismatch")

        # Wrong key file marks stored key unreadable and fails runtime closed.
        bad_view = load_chat_settings_view(self.conn, key_file=wrong_key_file)
        self.assertEqual(bad_view.key_status, StoredKeyStatus.UNREADABLE)
        self.assertEqual(bad_view.key_diagnostic, "ciphertext_invalid")
        self.assertTrue(bad_view.key_file_ready)
        with self.assertRaises(ChatKeyUnreadableError):
            load_runtime_chat_settings(self.conn, key_file=wrong_key_file)

        # Missing key file still allows disabling and fallback-only edits without decrypting.
        missing_view = load_chat_settings_view(self.conn, key_file=missing_key_file)
        self.assertEqual(missing_view.key_status, StoredKeyStatus.UNREADABLE)
        self.assertEqual(missing_view.key_diagnostic, "key_file_missing")
        self.assertFalse(missing_view.key_file_ready)

        fallback_updated = update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=1,
                enabled=True,
                fallback_reply="temporarily unavailable",
                base_url=saved.base_url,
                model=saved.model,
                key_action=KeyAction.RETAIN,
            ),
            key_file=missing_key_file,
            actor="panel-admin",
        )
        self.assertEqual(fallback_updated.revision, 2)
        self.assertEqual(fallback_updated.api_key_ciphertext, saved.api_key_ciphertext)

        disabled = disable_chat_settings(self.conn, expected_revision=2, actor="panel-admin")
        self.assertEqual(disabled.revision, 3)
        self.assertFalse(disabled.enabled)
        self.assertEqual(disabled.api_key_ciphertext, saved.api_key_ciphertext)
        disabled_runtime = load_runtime_chat_settings(self.conn, key_file=missing_key_file)
        self.assertFalse(disabled_runtime.enabled)
        self.assertIsNone(disabled_runtime.api_key)

        # Clearing the stored key works even without a valid key file.
        cleared = update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=3,
                enabled=False,
                fallback_reply="temporarily unavailable",
                base_url=disabled.base_url,
                model=disabled.model,
                key_action=KeyAction.CLEAR,
            ),
            key_file=missing_key_file,
            actor="panel-admin",
        )
        self.assertEqual(cleared.revision, 4)
        self.assertIsNone(cleared.api_key_ciphertext)
        cleared_view = load_chat_settings_view(self.conn, key_file=key_file)
        self.assertEqual(cleared_view.key_status, StoredKeyStatus.NONE)
        self.assertEqual(cleared_view.key_diagnostic, "no_key_stored")
        self.assertFalse(cleared_view.has_api_key)

    def _import_card(self, name: str) -> int:
        payload = json.dumps(
            {
                "name": name,
                "description": f"{name} description.",
                "personality": "Concise.",
                "scenario": "Testing.",
                "first_mes": "Hi.",
                "mes_example": "",
            }
        ).encode("utf-8")
        return import_character_card(self.conn, payload, actor="test").card_id

    def test_chat_profiles_update_overrides_counts_conflicts_and_cascade(self) -> None:
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            get_character_card_by_catalog_key,
        )

        seed = get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY)
        assert seed is not None
        row = load_chat_settings_row(self.conn)
        self.assertEqual(row.default_character_id, seed.id)
        self.assertEqual(row.context_tokens, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(row.context_messages, 10)

        card_a = self._import_card("Archivist")
        card_b = self._import_card("Navigator")
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
            )
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '20', '2026-12-07T00:00:00+00:00', 'test')"
            )

        # Assign card_a globally and in channel 10, Built-in override in channel 20.
        updated = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=0,
                default_character_id=card_a,
                context_tokens=MIN_CONTEXT_TOKENS,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="10", inherit=False, character_id=card_a),
                    ChannelOverrideChange(guild_id="7", channel_id="20", inherit=False, character_id=None),
                ),
            ),
            actor="panel-admin",
        )
        self.assertEqual(updated.revision, 1)
        self.assertEqual(updated.default_character_id, card_a)
        self.assertEqual(updated.context_tokens, MIN_CONTEXT_TOKENS)
        self.assertEqual(count_card_assignments(self.conn, card_a), 2)
        self.assertEqual(count_card_assignments(self.conn, card_b), 0)

        # Assigned card cannot be deleted.
        with self.assertRaises(CharacterCardConflictError) as cm:
            delete_character_card(
                self.conn,
                card_a,
                expected_revision=updated.revision,
                actor="panel-admin",
            )
        self.assertEqual(cm.exception.assignment_count, 2)

        # Channel overrides snapshot matches stored state.
        ov10 = load_channel_chat_override(self.conn, guild_id="7", channel_id="10")
        ov20 = load_channel_chat_override(self.conn, guild_id="7", channel_id="20")
        assert ov10 is not None and ov20 is not None
        self.assertEqual(ov10.character_id, card_a)
        self.assertIsNone(ov20.character_id)
        self.assertEqual(len(list_channel_chat_overrides(self.conn, guild_id="7")), 2)

        # Audit metadata excludes card text.
        audit = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.profiles.update'"
        ).fetchone()
        assert audit is not None
        change = json.loads(audit["change_json"])
        self.assertEqual(
            change,
            {
                "context_messages": 10,
                "context_tokens": MIN_CONTEXT_TOKENS,
                "default_character_id": card_a,
                "override_count": 2,
                "overrides_submitted": 2,
                "revision": 1,
            },
        )

        # CAS conflict rejected without mutation.
        with self.assertRaises(ChatSettingsConflictError):
            update_chat_profiles(
                self.conn,
                ChatProfilesUpdate(expected_revision=0, default_character_id=None, context_tokens=4096),
                actor="panel-admin",
            )

        # Invalid context_tokens, unknown card, or unallowed channel rejected.
        for bad_update in (
            ChatProfilesUpdate(expected_revision=1, default_character_id=None, context_tokens=2047),
            ChatProfilesUpdate(expected_revision=1, default_character_id=None, context_tokens=32769),
            ChatProfilesUpdate(expected_revision=1, default_character_id=999999, context_tokens=4096),
            ChatProfilesUpdate(
                expected_revision=1,
                default_character_id=None,
                context_tokens=4096,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="999", inherit=False, character_id=card_b),
                ),
            ),
        ):
            with self.assertRaises(ChatSettingsValidationError):
                update_chat_profiles(self.conn, bad_update, actor="panel-admin")

        # Removing channel 10 from allowlist cascades its override; re-adding starts with Inherit.
        with transaction(self.conn):
            self.conn.execute("DELETE FROM channel_allowlist WHERE guild_id = '7' AND channel_id = '10'")
        self.assertIsNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="10"))
        self.assertEqual(count_card_assignments(self.conn, card_a), 1)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', '2026-12-07T00:01:00+00:00', 'test')"
            )
        self.assertIsNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="10"))

        # Unassigning global default brings count to 0 and enables deletion.
        cleared_default = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=1,
                default_character_id=None,
                context_tokens=MAX_CONTEXT_TOKENS,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="20", inherit=True),
                ),
            ),
            actor="panel-admin",
        )
        self.assertEqual(cleared_default.revision, 2)
        self.assertEqual(cleared_default.context_tokens, MAX_CONTEXT_TOKENS)
        self.assertEqual(count_card_assignments(self.conn, card_a), 0)
        rev_after_delete = delete_character_card(
            self.conn,
            card_a,
            expected_revision=cleared_default.revision,
            actor="panel-admin",
        )
        self.assertEqual(rev_after_delete, 3)

        # capture_mention_snapshot checks allowlist first and reads thread parent override.
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev_after_delete,
                default_character_id=None,
                context_tokens=4096,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="10", inherit=False, character_id=card_b),
                ),
            ),
            actor="panel-admin",
        )
        self.assertIsNone(capture_mention_snapshot(self.conn, guild_id=7, channel_id=999))
        thread_snap = capture_mention_snapshot(self.conn, guild_id=7, channel_id=11, parent_id=10)
        assert thread_snap is not None
        self.assertTrue(thread_snap.is_thread)
        self.assertIsNotNone(thread_snap.override)
        assert thread_snap.override is not None
        self.assertEqual(thread_snap.override.channel_id, "10")
        self.assertEqual(thread_snap.override.character_id, card_b)
        assert thread_snap.card is not None
        self.assertEqual(thread_snap.card.id, card_b)

    def test_context_messages_validation_cas_and_audit(self) -> None:
        from aibot.core.chat_settings import (
            DEFAULT_CONTEXT_MESSAGES,
            MAX_CONTEXT_MESSAGES,
            MIN_CONTEXT_MESSAGES,
            load_chat_settings_view,
            load_runtime_chat_settings,
        )

        self.assertEqual(DEFAULT_CONTEXT_MESSAGES, 10)
        self.assertEqual((MIN_CONTEXT_MESSAGES, MAX_CONTEXT_MESSAGES), (0, 25))
        initial = load_chat_settings_row(self.conn)
        self.assertEqual(initial.context_messages, DEFAULT_CONTEXT_MESSAGES)
        self.assertEqual(
            load_chat_settings_view(self.conn, key_file=None).context_messages,
            10,
        )
        self.assertEqual(
            load_runtime_chat_settings(self.conn, key_file=None).context_messages,
            10,
        )

        # Changing the count bumps revision and writes audit.
        updated = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=0,
                default_character_id=None,
                context_tokens=DEFAULT_CONTEXT_TOKENS,
                context_messages=5,
            ),
            actor="panel-admin",
        )
        self.assertEqual(updated.revision, 1)
        self.assertEqual(updated.context_messages, 5)
        self.assertEqual(
            load_chat_settings_view(self.conn, key_file=None).context_messages,
            5,
        )

        audit = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.profiles.update' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert audit is not None
        self.assertEqual(json.loads(audit["change_json"])["context_messages"], 5)

        # Boundary 25 and 0 accepted.
        at_max = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=1,
                default_character_id=None,
                context_tokens=DEFAULT_CONTEXT_TOKENS,
                context_messages=MAX_CONTEXT_MESSAGES,
            ),
            actor="panel-admin",
        )
        self.assertEqual(at_max.context_messages, 25)

        at_min = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=2,
                default_character_id=None,
                context_tokens=DEFAULT_CONTEXT_TOKENS,
                context_messages=MIN_CONTEXT_MESSAGES,
            ),
            actor="panel-admin",
        )
        self.assertEqual(at_min.context_messages, 0)

        # Out-of-range and non-int values rejected without changing revision.
        for bad_val in (-1, 26, True, False, "10"):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ChatSettingsValidationError) as cm:
                    update_chat_profiles(
                        self.conn,
                        ChatProfilesUpdate(
                            expected_revision=3,
                            default_character_id=None,
                            context_tokens=DEFAULT_CONTEXT_TOKENS,
                            context_messages=bad_val,  # type: ignore[arg-type]
                        ),
                        actor="panel-admin",
                    )
                self.assertEqual(cm.exception.category, "invalid_context_messages")
        self.assertEqual(load_chat_settings_row(self.conn).revision, 3)

        # Stale revision rejected.
        with self.assertRaises(ChatSettingsConflictError):
            update_chat_profiles(
                self.conn,
                ChatProfilesUpdate(
                    expected_revision=2,
                    default_character_id=None,
                    context_tokens=DEFAULT_CONTEXT_TOKENS,
                    context_messages=5,
                ),
                actor="panel-admin",
            )

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_creates_0600_and_is_idempotent(self) -> None:
        assert chat_settings_mod.Fernet is not None
        key_path = self.tmp / "chat.key"
        self.assertFalse(key_path.exists())

        with self.assertLogs("aibot.core.chat_settings", level="INFO") as logs:
            created = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)
        self.assertTrue(created)
        self.assertTrue(key_path.is_file())
        self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)

        first_bytes = key_path.read_bytes()
        chat_settings_mod.Fernet(first_bytes)
        self.assertNotIn(first_bytes.decode("ascii"), repr([r.__dict__ for r in logs.records]))

        # Second call leaves the existing file untouched.
        created_again = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)
        self.assertFalse(created_again)
        self.assertEqual(key_path.read_bytes(), first_bytes)
        self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_never_creates_explicit_path(self) -> None:
        explicit_path = self.tmp / "explicit.key"
        created = ensure_default_chat_key(self.conn, key_file=explicit_path, is_default=False)
        self.assertFalse(created)
        self.assertFalse(explicit_path.exists())

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_concurrent_first_start_leaves_one_valid_file(self) -> None:
        assert chat_settings_mod.Fernet is not None
        db_path = self.tmp / "concurrent.db"
        setup_conn = connect(db_path)
        try:
            migrate(setup_conn)
        finally:
            setup_conn.close()

        key_dir = self.tmp / "concurrent-dir"
        key_path = key_dir / "concurrent-chat.key"
        barrier = threading.Barrier(2)
        real_link = os.link

        def synchronized_link(src, dst, *args, **kwargs):
            if Path(dst) == key_path:
                barrier.wait(timeout=5.0)
            return real_link(src, dst, *args, **kwargs)

        results: list[bool] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker() -> None:
            wconn = connect(db_path)
            try:
                res = ensure_default_chat_key(wconn, key_file=key_path, is_default=True)
                with lock:
                    results.append(res)
            except BaseException as exc:
                with lock:
                    errors.append(exc)
            finally:
                wconn.close()

        with patch("aibot.core.chat_settings.os.link", side_effect=synchronized_link):
            threads = [threading.Thread(target=worker), threading.Thread(target=worker)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), [False, True])
        self.assertTrue(key_path.is_file())
        self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
        chat_settings_mod.Fernet(key_path.read_bytes())
        self.assertEqual(list(key_dir.iterdir()), [key_path])

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_reader_never_observes_zero_byte_published_key(self) -> None:
        assert chat_settings_mod.Fernet is not None
        key_dir = self.tmp / "reader-atomic"
        key_path = key_dir / "chat.key"

        real_open = os.open
        real_write = os.write
        real_fsync = os.fsync
        real_close = os.close
        real_link = os.link

        events: list[str] = []
        temp_fds: set[int] = set()
        dir_fds: set[int] = set()

        reader_polled_during_write = threading.Event()
        release_write = threading.Event()
        stop_reader = threading.Event()
        observed_bytes: list[bytes] = []
        reader_errors: list[BaseException] = []

        def reader() -> None:
            try:
                while not stop_reader.is_set():
                    try:
                        data = key_path.read_bytes()
                    except FileNotFoundError:
                        if "open_temp" in events:
                            reader_polled_during_write.set()
                        continue
                    observed_bytes.append(data)
            except BaseException as exc:
                reader_errors.append(exc)

        def traced_open(path, flags, mode=0o777, *args, **kwargs):
            fd = real_open(path, flags, mode, *args, **kwargs)
            p = Path(path)
            if p == key_dir:
                dir_fds.add(fd)
                events.append("open_dir")
            elif p.parent == key_dir and p != key_path:
                temp_fds.add(fd)
                events.append("open_temp")
                self.assertEqual(mode, 0o600)
            return fd

        def traced_write(fd, data):
            if fd in temp_fds:
                self.assertFalse(os.path.lexists(key_path))
                # Write half first so a reader could catch a partial file if published early.
                chunk = bytes(data[:10]) if len(data) > 10 else bytes(data)
                written = real_write(fd, chunk)
                self.assertFalse(os.path.lexists(key_path))
                reader_polled_during_write.wait(timeout=2.0)
                release_write.set()
                events.append("write_temp")
                return written
            return real_write(fd, data)

        def traced_fsync(fd):
            if fd in temp_fds:
                self.assertFalse(os.path.lexists(key_path))
                events.append("fsync_temp")
            elif fd in dir_fds:
                events.append("fsync_dir")
            return real_fsync(fd)

        def traced_close(fd):
            if fd in temp_fds:
                events.append("close_temp")
                temp_fds.discard(fd)
            elif fd in dir_fds:
                events.append("close_dir")
                dir_fds.discard(fd)
            return real_close(fd)

        def traced_link(src, dst, *args, **kwargs):
            if Path(dst) == key_path:
                events.append("link")
            return real_link(src, dst, *args, **kwargs)

        t = threading.Thread(target=reader)
        t.start()
        try:
            with (
                patch("aibot.core.chat_settings.os.open", side_effect=traced_open),
                patch("aibot.core.chat_settings.os.write", side_effect=traced_write),
                patch("aibot.core.chat_settings.os.fsync", side_effect=traced_fsync),
                patch("aibot.core.chat_settings.os.close", side_effect=traced_close),
                patch("aibot.core.chat_settings.os.link", side_effect=traced_link),
            ):
                created = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)
            # Let reader observe the published file at least once.
            for _ in range(100):
                if observed_bytes:
                    break
                threading.Event().wait(0.005)
        finally:
            stop_reader.set()
            t.join(timeout=5.0)

        self.assertTrue(created)
        self.assertEqual(reader_errors, [])
        self.assertTrue(reader_polled_during_write.is_set())
        final_bytes = key_path.read_bytes()
        chat_settings_mod.Fernet(final_bytes)
        self.assertTrue(observed_bytes)
        for seen in observed_bytes:
            self.assertNotEqual(seen, b"")
            self.assertEqual(seen, final_bytes)
        self.assertEqual(list(key_dir.iterdir()), [key_path])

        # Verify exact atomic order: write -> fsync temp -> close temp -> link -> open/fsync dir.
        self.assertLess(events.index("fsync_temp"), events.index("close_temp"))
        self.assertLess(events.index("close_temp"), events.index("link"))
        self.assertLess(events.index("link"), events.index("open_dir"))
        self.assertLess(events.index("open_dir"), events.index("fsync_dir"))

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_failed_write_cleans_temp_and_leaves_no_key(self) -> None:
        key_dir = self.tmp / "failed-write"
        key_path = key_dir / "chat.key"
        real_write = os.write
        calls = 0

        def failing_write(fd, data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_write(fd, bytes(data[:5]))
            raise OSError("simulated write failure")

        with (
            patch("aibot.core.chat_settings.os.write", side_effect=failing_write),
            self.assertLogs("aibot.core.chat_settings", level="WARNING") as logs,
        ):
            created = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)

        self.assertFalse(created)
        self.assertEqual([r.category for r in logs.records], ["key_file_create_failed"])
        self.assertFalse(os.path.lexists(key_path))
        self.assertEqual(list(key_dir.iterdir()), [])

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_replaces_zero_byte_file_only_without_ciphertext(self) -> None:
        assert chat_settings_mod.Fernet is not None
        key_dir = self.tmp / "zero-byte-recovery"
        key_dir.mkdir(parents=True, exist_ok=True)
        key_path = key_dir / "chat.key"
        key_path.write_bytes(b"")
        os.chmod(key_path, 0o600)

        created = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)
        self.assertTrue(created)
        self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
        recovered_bytes = key_path.read_bytes()
        self.assertGreater(len(recovered_bytes), 0)
        chat_settings_mod.Fernet(recovered_bytes)
        self.assertEqual(list(key_dir.iterdir()), [key_path])

        # Once ciphertext is stored, a zero-byte default key file is not replaced.
        update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=False,
                fallback_reply="zzz",
                base_url="https://provider.example/v1",
                model="fixture-model",
                key_action=KeyAction.REPLACE,
                api_key="fixture-provider-secret-value",
            ),
            key_file=key_path,
            actor="fixture",
        )
        key_path.write_bytes(b"")

        created_with_ciphertext = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)
        self.assertFalse(created_with_ciphertext)
        self.assertEqual(key_path.read_bytes(), b"")
        self.assertEqual(list(key_dir.iterdir()), [key_path])

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_never_replaces_existing_valid_key(self) -> None:
        assert chat_settings_mod.Fernet is not None
        key_dir = self.tmp / "existing-valid"
        key_dir.mkdir(parents=True, exist_ok=True)
        key_path = key_dir / "chat.key"
        existing_bytes = chat_settings_mod.Fernet.generate_key()
        key_path.write_bytes(existing_bytes)
        os.chmod(key_path, 0o600)
        original_ino = key_path.stat().st_ino

        # Fast-path check leaves the existing key file untouched.
        self.assertFalse(ensure_default_chat_key(self.conn, key_file=key_path, is_default=True))
        self.assertEqual(key_path.read_bytes(), existing_bytes)
        self.assertEqual(key_path.stat().st_ino, original_ino)
        self.assertEqual(list(key_dir.iterdir()), [key_path])

        # Even if the file appears after the initial stat check, os.link refuses to replace it
        # and the temporary file is discarded.
        real_lstat = os.lstat
        lstat_calls = 0

        def racing_lstat(path, *args, **kwargs):
            nonlocal lstat_calls
            if Path(path) == key_path:
                lstat_calls += 1
                if lstat_calls == 1:
                    raise FileNotFoundError(path)
            return real_lstat(path, *args, **kwargs)

        with patch("aibot.core.chat_settings.os.lstat", side_effect=racing_lstat):
            self.assertFalse(ensure_default_chat_key(self.conn, key_file=key_path, is_default=True))

        self.assertEqual(key_path.read_bytes(), existing_bytes)
        self.assertEqual(key_path.stat().st_ino, original_ino)
        self.assertEqual(list(key_dir.iterdir()), [key_path])

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    def test_ensure_default_chat_key_refuses_replacement_when_ciphertext_exists(self) -> None:
        key_path = self.tmp / "chat.key"
        self.assertTrue(ensure_default_chat_key(self.conn, key_file=key_path, is_default=True))
        secret = "fixture-provider-secret-value"
        update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=False,
                fallback_reply="zzz",
                base_url="https://provider.example/v1",
                model="fixture-model",
                key_action=KeyAction.REPLACE,
                api_key=secret,
            ),
            key_file=key_path,
            actor="fixture",
        )
        ciphertext = load_chat_settings_row(self.conn).api_key_ciphertext
        assert ciphertext is not None
        key_path.unlink()

        with self.assertLogs("aibot.core.chat_settings", level="WARNING") as logs:
            created = ensure_default_chat_key(self.conn, key_file=key_path, is_default=True)

        self.assertFalse(created)
        self.assertFalse(key_path.exists())
        self.assertEqual(
            [r.category for r in logs.records],
            ["default_key_missing_with_ciphertext"],
        )
        rendered = repr([r.__dict__ for r in logs.records])
        self.assertNotIn(secret, rendered)
        self.assertNotIn(ciphertext, rendered)

        view = load_chat_settings_view(self.conn, key_file=key_path)
        self.assertEqual(view.key_status, StoredKeyStatus.UNREADABLE)
        self.assertFalse(view.key_file_ready)
        self.assertEqual(view.key_diagnostic, "key_file_missing")

    def test_chat_tools_budgets_validation_snapshots_freshness_and_cas(self) -> None:
        from aibot.core.chat_settings import (
            ChannelToolChange,
            ChatToolsUpdate,
            check_tool_turn_freshness,
            derive_tool_first_round_timeout_s,
            update_chat_tools,
        )

        # Default 30/4 derives 20s first-round cap.
        row = load_chat_settings_row(self.conn)
        self.assertFalse(row.tools_enabled)
        self.assertEqual(row.tool_turn_timeout_s, 30)
        self.assertEqual(row.web_search_timeout_s, 4)
        self.assertEqual(row.tool_output_bytes, 2048)
        self.assertEqual(row.web_search_max_results, 4)
        self.assertEqual(row.web_search_requests_per_minute, 12)
        self.assertEqual(derive_tool_first_round_timeout_s(30, 4), 20)

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO guild_channels (guild_id, channel_id, name, kind, updated_at) "
                "VALUES ('7', '10', 'general', 'text', '2026-12-08T00:00:00+00:00')"
            )
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', '2026-12-08T00:00:00+00:00', 'panel'), "
                "('7', '999', '2026-12-08T00:00:00+00:00', 'panel')"
            )

        # Reject 1s and 2s search budgets, 16/3, 17/4, turns > 30s, out-of-range output/results/rpm.
        for bad_kwargs in (
            {"web_search_timeout_s": 1, "tool_turn_timeout_s": 30},
            {"web_search_timeout_s": 2, "tool_turn_timeout_s": 30},
            {"web_search_timeout_s": 5, "tool_turn_timeout_s": 30},
            {"web_search_timeout_s": 3, "tool_turn_timeout_s": 16},
            {"web_search_timeout_s": 4, "tool_turn_timeout_s": 17},
            {"web_search_timeout_s": 4, "tool_turn_timeout_s": 31},
            {"tool_output_bytes": 511},
            {"tool_output_bytes": 3073},
            {"web_search_max_results": 0},
            {"web_search_max_results": 7},
            {"web_search_requests_per_minute": 0},
            {"web_search_requests_per_minute": 31},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                params = dict(
                    expected_revision=load_chat_settings_row(self.conn).revision,
                    tools_enabled=False,
                    tool_turn_timeout_s=30,
                    web_search_timeout_s=4,
                    tool_output_bytes=2048,
                    web_search_max_results=4,
                    web_search_requests_per_minute=12,
                )
                params.update(bad_kwargs)
                with self.assertRaises(ChatSettingsValidationError):
                    update_chat_tools(
                        self.conn,
                        ChatToolsUpdate(**params),
                        registered_tools=("web_search",),
                        actor="panel",
                    )

        # Accept 17/3 and 18/4 and enable channel 10 web_search.
        rev = load_chat_settings_row(self.conn).revision
        updated = update_chat_tools(
            self.conn,
            ChatToolsUpdate(
                expected_revision=rev,
                tools_enabled=True,
                tool_turn_timeout_s=17,
                web_search_timeout_s=3,
                tool_output_bytes=2048,
                web_search_max_results=4,
                web_search_requests_per_minute=12,
                channel_tools=(ChannelToolChange("7", "10", "web_search", True),),
            ),
            registered_tools=("web_search",),
            actor="panel",
        )
        self.assertEqual(updated.tool_first_round_timeout_s, 8)
        updated2 = update_chat_tools(
            self.conn,
            ChatToolsUpdate(
                expected_revision=updated.revision,
                tools_enabled=True,
                tool_turn_timeout_s=18,
                web_search_timeout_s=4,
                tool_output_bytes=2048,
                web_search_max_results=4,
                web_search_requests_per_minute=12,
            ),
            registered_tools=("web_search",),
            actor="panel",
        )
        self.assertEqual(updated2.tool_first_round_timeout_s, 8)

        # Snapshot: ordinary channel 10 and child thread inherit web_search;
        # directly allowlisted thread 999 with unallowed parent 888 gets chat eligibility but zero tools.
        snap_ch = capture_mention_snapshot(self.conn, guild_id=7, channel_id=10, parent_id=None)
        assert snap_ch is not None
        self.assertEqual(snap_ch.enabled_tools, ("web_search",))

        snap_thread = capture_mention_snapshot(self.conn, guild_id=7, channel_id=11, parent_id=10)
        assert snap_thread is not None
        self.assertEqual(snap_thread.enabled_tools, ("web_search",))

        snap_direct_thread = capture_mention_snapshot(self.conn, guild_id=7, channel_id=999, parent_id=888)
        assert snap_direct_thread is not None
        self.assertEqual(snap_direct_thread.enabled_tools, ())

        # Freshness check requires enabled chat + tools_enabled + matching revision + tool row.
        self.assertFalse(
            check_tool_turn_freshness(
                self.conn,
                expected_revision=updated2.revision,
                guild_id=7,
                channel_id=10,
                required_tools=("web_search",),
            )
        )
        with transaction(self.conn):
            self.conn.execute("UPDATE chat_settings SET enabled = 1 WHERE id = 1")
        self.assertTrue(
            check_tool_turn_freshness(
                self.conn,
                expected_revision=updated2.revision,
                guild_id=7,
                channel_id=11,
                parent_id=10,
                required_tools=("web_search",),
            )
        )
        self.assertFalse(
            check_tool_turn_freshness(
                self.conn,
                expected_revision=updated2.revision + 1,
                guild_id=7,
                channel_id=10,
                required_tools=("web_search",),
            )
        )

        # Cross-connection CAS conflict.
        other = connect(self.tmp / "chat.db")
        try:
            with self.assertRaises(ChatSettingsConflictError):
                update_chat_tools(
                    other,
                    ChatToolsUpdate(
                        expected_revision=updated2.revision - 1,
                        tools_enabled=False,
                        tool_turn_timeout_s=30,
                        web_search_timeout_s=4,
                        tool_output_bytes=2048,
                        web_search_max_results=4,
                        web_search_requests_per_minute=12,
                    ),
                    registered_tools=("web_search",),
                    actor="other",
                )
        finally:
            other.close()


if __name__ == "__main__":
    unittest.main()
