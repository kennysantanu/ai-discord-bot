"""Tests for aibot.core.migrate and aibot/migrations/001_foundation.sql."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import unittest

from aibot.core.chat_settings import PRIVACY_FIELDS, PrivacySettings, load_chat_settings_row
from aibot.core.db import connect, transaction
from aibot.core.migrate import (
    MigrationError,
    current_version,
    default_migrations_dir,
    latest_migration_version,
    migrate,
)


def _copy_packaged_migrations(dest: Path) -> Path:
    with default_migrations_dir() as src:
        shutil.copytree(src, dest)
    return dest


class TestMigrate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.conn = connect(self.tmp / "test.db")

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_fresh_db_creates_expected_tables_and_is_idempotent(self) -> None:
        self.assertEqual(current_version(self.conn), 0)

        latest = latest_migration_version()
        expected_range = list(range(1, latest + 1))
        applied = migrate(self.conn)
        self.assertEqual(applied, expected_range)
        self.assertEqual(current_version(self.conn), latest)
        chat_settings = self.conn.execute(
            "SELECT context_messages, revision FROM chat_settings WHERE id = 1"
        ).fetchone()
        self.assertEqual(dict(chat_settings), {"context_messages": 10, "revision": 0})

        tables = {
            row["name"]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        self.assertEqual(
            tables,
            {
                "schema_migrations",
                "config",
                "features",
                "persona",
                "persona_history",
                "guild_settings",
                "audit_log",
                "bot_status",
                "admin_sessions",
                "login_failures",
                "admin_credentials",
                "guild_channels",
                "channel_allowlist",
                "chat_settings",
                "character_cards",
                "channel_chat_overrides",
                "channel_chat_tools",
                "reaction_role_boards",
                "reaction_role_bindings",
                "reaction_role_member_roles",
                "reaction_role_sources",
                "guild_roles",
                "guild_emojis",
            },
        )

        indexes = {
            row["name"]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        self.assertIn("idx_audit_log_at", indexes)
        self.assertIn("idx_persona_history_at", indexes)
        self.assertIn("idx_login_failures_at", indexes)

        # An already recorded migration is skipped even if its predicate matches again.
        with transaction(self.conn):
            self.conn.execute("UPDATE chat_settings SET context_messages = 0 WHERE id = 1")
        before = self.conn.execute("SELECT * FROM schema_migrations").fetchall()
        self.assertEqual(migrate(self.conn), [])
        after = self.conn.execute("SELECT * FROM schema_migrations").fetchall()
        self.assertEqual([dict(r) for r in before], [dict(r) for r in after])
        self.assertEqual(
            self.conn.execute("SELECT context_messages FROM chat_settings WHERE id = 1").fetchone()[0],
            0,
        )

    def test_checksum_change_raises_migration_error(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        latest = latest_migration_version(mig_dir)

        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, latest + 1)))

        sql_file = mig_dir / "001_foundation.sql"
        sql_file.write_text(sql_file.read_text(encoding="utf-8") + "\n-- tampered\n", encoding="utf-8")

        with self.assertRaisesRegex(MigrationError, "checksum mismatch"):
            migrate(self.conn, mig_dir)

    def test_failing_migration_leaves_no_partial_version(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        latest = latest_migration_version(mig_dir)
        next_ver = latest + 1

        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, latest + 1)))

        bad_file = mig_dir / f"{next_ver:03d}_broken.sql"
        bad_file.write_text(
            "CREATE TABLE partial_table (id INTEGER PRIMARY KEY);\n"
            "THIS IS NOT VALID SQL;\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(MigrationError, f"migration {next_ver}"):
            migrate(self.conn, mig_dir)

        self.assertEqual(current_version(self.conn), latest)
        partial = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'partial_table'"
        ).fetchone()
        self.assertIsNone(partial)

    def test_deleted_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        next_ver = latest_migration_version(mig_dir) + 1
        (mig_dir / f"{next_ver:03d}_extra.sql").write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, next_ver + 1)))

        # Delete earlier applied migration while latest+1 remains on disk.
        (mig_dir / "001_foundation.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "no corresponding file"):
            migrate(self.conn, mig_dir)

    def test_database_version_ahead_of_disk_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        next_ver = latest_migration_version(mig_dir) + 1
        extra_file = mig_dir / f"{next_ver:03d}_extra.sql"
        extra_file.write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, next_ver + 1)))

        extra_file.unlink()
        with self.assertRaisesRegex(MigrationError, "ahead of migrations on disk"):
            migrate(self.conn, mig_dir)

    def test_renamed_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        latest = latest_migration_version(mig_dir)
        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, latest + 1)))

        (mig_dir / "001_foundation.sql").rename(mig_dir / "001_renamed.sql")
        with self.assertRaisesRegex(MigrationError, "name mismatch"):
            migrate(self.conn, mig_dir)

    def test_transaction_control_statements_rejected(self) -> None:
        cases = [
            ("COMMIT", "CREATE TABLE t1 (id INTEGER PRIMARY KEY);\nCOMMIT;\n"),
            ("BEGIN", "-- comment\nBEGIN TRANSACTION;\nCREATE TABLE t2 (id INTEGER PRIMARY KEY);\n"),
            ("END", "/* block */ end;\n"),
            ("ROLLBACK", "  rollback ;\n"),
            ("SAVEPOINT", "SAVEPOINT s1;\n"),
            ("RELEASE", "-- leading\n/* comment */\nReLeAsE s1;\n"),
        ]
        for keyword, sql in cases:
            with self.subTest(keyword=keyword):
                mig_dir = _copy_packaged_migrations(self.tmp / f"mig_{keyword.lower()}")
                next_ver = latest_migration_version(mig_dir) + 1
                (mig_dir / f"{next_ver:03d}_tx.sql").write_text(sql, encoding="utf-8")
                conn = connect(self.tmp / f"tx_{keyword.lower()}.db")
                try:
                    with self.assertRaisesRegex(MigrationError, keyword):
                        migrate(conn, mig_dir)
                    self.assertEqual(current_version(conn), 0)
                finally:
                    conn.close()

    def test_quoted_literal_containing_commit_is_accepted_and_applied(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "mig_literal_commit")
        next_ver = latest_migration_version(mig_dir) + 1
        (mig_dir / f"{next_ver:03d}_literal_commit.sql").write_text(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);\n"
            "INSERT INTO notes (body) VALUES ('hello; COMMIT; world');\n",
            encoding="utf-8",
        )

        self.assertEqual(migrate(self.conn, mig_dir), list(range(1, next_ver + 1)))
        self.assertEqual(current_version(self.conn), next_ver)
        row = self.conn.execute("SELECT body FROM notes").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["body"], "hello; COMMIT; world")

    def test_migrate_rejects_open_transaction(self) -> None:
        with transaction(self.conn):
            with self.assertRaisesRegex(MigrationError, r"transaction is active"):
                migrate(self.conn)
        self.assertEqual(current_version(self.conn), 0)

    def test_migrate_wraps_begin_immediate_operational_error(self) -> None:
        holder = connect(self.tmp / "test.db")
        try:
            holder.execute("BEGIN IMMEDIATE")
            self.conn.execute("PRAGMA busy_timeout=50")
            with self.assertRaisesRegex(MigrationError, r"busy_timeout \(50ms\)"):
                migrate(self.conn)
        finally:
            if holder.in_transaction:
                holder.execute("ROLLBACK")
            holder.close()

    def test_non_utf8_migration_raises_migration_error(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "mig_bad_utf8")
        next_ver = latest_migration_version(mig_dir) + 1
        (mig_dir / f"{next_ver:03d}_invalid_utf8.sql").write_bytes(b"\xff\xfeCREATE TABLE x (id INT);\n")

        with self.assertRaisesRegex(MigrationError, "UTF-8"):
            migrate(self.conn, mig_dir)

    def test_concurrent_migrate_is_race_free(self) -> None:
        db_path = self.tmp / "concurrent.db"
        barrier = threading.Barrier(2)

        def worker() -> list[int]:
            conn = connect(db_path)
            try:
                barrier.wait()
                return migrate(conn)
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker), pool.submit(worker)]
            results = sorted(f.result() for f in futures)

        latest = latest_migration_version()
        self.assertEqual(results, [[], list(range(1, latest + 1))])
        verify_conn = connect(db_path)
        try:
            self.assertEqual(current_version(verify_conn), latest)
        finally:
            verify_conn.close()

    def test_upgrade_from_version_7_adds_chat_profiles_and_preserves_data(self) -> None:
        mig_007_dir = self.tmp / "mig_007"
        mig_007_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
                "005_channels.sql",
                "006_chat_settings.sql",
                "007_character_cards.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_007_dir / name)

        uconn = connect(self.tmp / "upgrade_007.db")
        try:
            self.assertEqual(migrate(uconn, mig_007_dir), [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(current_version(uconn), 7)
            with transaction(uconn):
                uconn.execute(
                    "UPDATE chat_settings SET enabled = 1, fallback_reply = 'keep', "
                    "base_url = 'https://provider.example/v1', model = 'm1', revision = 4, "
                    "updated_at = '2026-12-07T00:00:00+00:00' WHERE id = 1"
                )
                uconn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
                )
                uconn.execute(
                    "INSERT INTO character_cards "
                    "(name, source_spec, normalizer_version, definition_json, import_hash, created_at) "
                    "VALUES ('Archivist', 'chara_card_v2', 1, '{}', 'hash007', '2026-12-07T00:00:00+00:00')"
                )

            latest = latest_migration_version()
            self.assertEqual(migrate(uconn), list(range(8, latest + 1)))
            self.assertEqual(current_version(uconn), latest)

            seed_row = uconn.execute(
                "SELECT id FROM character_cards WHERE import_hash = 'builtin:default'"
            ).fetchone()
            assert seed_row is not None
            seed_id = int(seed_row["id"])

            row = uconn.execute(
                "SELECT enabled, fallback_reply, base_url, model, revision, "
                "default_character_id, context_tokens, context_messages FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert row is not None
            self.assertEqual(row["enabled"], 1)
            self.assertEqual(row["fallback_reply"], "keep")
            self.assertEqual(row["base_url"], "https://provider.example/v1")
            self.assertEqual(row["model"], "m1")
            self.assertEqual(row["revision"], 4)
            self.assertEqual(row["default_character_id"], seed_id)
            self.assertEqual(row["context_tokens"], 4096)
            self.assertEqual(row["context_messages"], 0)

            # Constraints: context_tokens range, FK restrict on cards, FK cascade on allowlist.
            card_id = int(
                uconn.execute("SELECT id FROM character_cards WHERE import_hash = 'hash007'").fetchone()["id"]
            )
            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO channel_chat_overrides (guild_id, channel_id, character_id) "
                    "VALUES ('7', '10', ?)",
                    (card_id,),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("DELETE FROM character_cards WHERE id = ?", (card_id,))
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("UPDATE chat_settings SET context_tokens = 2047 WHERE id = 1")
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("UPDATE chat_settings SET context_tokens = 32769 WHERE id = 1")

            # Deleting from channel_allowlist cascades to channel_chat_overrides.
            with transaction(uconn):
                uconn.execute("DELETE FROM channel_allowlist WHERE guild_id = '7' AND channel_id = '10'")
            remaining = uconn.execute("SELECT COUNT(*) FROM channel_chat_overrides").fetchone()[0]
            self.assertEqual(remaining, 0)

            # FK restrict on chat_settings.default_character_id also rejects card deletion.
            with transaction(uconn):
                uconn.execute("UPDATE chat_settings SET default_character_id = ? WHERE id = 1", (card_id,))
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("DELETE FROM character_cards WHERE id = ?", (card_id,))
        finally:
            uconn.close()

    def test_upgrade_from_version_8_adds_context_messages_default_zero_and_check_constraint(self) -> None:
        mig_008_dir = self.tmp / "mig_008"
        mig_008_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
                "005_channels.sql",
                "006_chat_settings.sql",
                "007_character_cards.sql",
                "008_chat_profiles.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_008_dir / name)

        uconn = connect(self.tmp / "upgrade_008.db")
        try:
            self.assertEqual(migrate(uconn, mig_008_dir), [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertEqual(current_version(uconn), 8)
            with transaction(uconn):
                uconn.execute(
                    "UPDATE chat_settings SET enabled = 1, fallback_reply = 'stay', "
                    "base_url = 'https://provider.example/v1', model = 'model-v8', "
                    "context_tokens = 8192, revision = 7 WHERE id = 1"
                )

            mig_010_dir = self._copy_migrations_up_to(self.tmp / "mig_010", 10)
            self.assertEqual(migrate(uconn, mig_010_dir), [9, 10])
            self.assertEqual(current_version(uconn), 10)

            seed_row = uconn.execute(
                "SELECT id FROM character_cards WHERE import_hash = 'builtin:default'"
            ).fetchone()
            assert seed_row is not None
            seed_id = int(seed_row["id"])

            row = uconn.execute(
                "SELECT enabled, fallback_reply, base_url, model, revision, "
                "default_character_id, context_tokens, context_messages "
                "FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert row is not None
            self.assertEqual(row["enabled"], 1)
            self.assertEqual(row["fallback_reply"], "stay")
            self.assertEqual(row["base_url"], "https://provider.example/v1")
            self.assertEqual(row["model"], "model-v8")
            self.assertEqual(row["revision"], 7)
            self.assertEqual(row["default_character_id"], seed_id)
            self.assertEqual(row["context_tokens"], 8192)
            self.assertEqual(row["context_messages"], 0)

            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("UPDATE chat_settings SET context_messages = -1 WHERE id = 1")
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(uconn):
                    uconn.execute("UPDATE chat_settings SET context_messages = 26 WHERE id = 1")
            with transaction(uconn):
                uconn.execute("UPDATE chat_settings SET context_messages = 25 WHERE id = 1")
            self.assertEqual(
                uconn.execute("SELECT context_messages FROM chat_settings WHERE id = 1").fetchone()[0],
                25,
            )
        finally:
            uconn.close()

    def _copy_migrations_up_to(self, dest: Path, max_version: int) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        with default_migrations_dir() as pkg_dir:
            for entry in sorted(pkg_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_file() or not entry.name.endswith(".sql"):
                    continue
                prefix = int(entry.name.split("_", 1)[0])
                if prefix <= max_version:
                    shutil.copy2(entry, dest / entry.name)
        return dest

    def test_migration_012_updates_untouched_version_10_seed(self) -> None:
        mig_010 = self._copy_migrations_up_to(self.tmp / "mig_010", 10)
        mig_012 = self._copy_migrations_up_to(self.tmp / "mig_012", 12)
        self.assertEqual(migrate(self.conn, mig_010), list(range(1, 11)))

        before = dict(self.conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone())
        self.assertEqual(before["context_messages"], 0)
        self.assertEqual(before["updated_at"], "1970-01-01T00:00:00+00:00")
        self.assertEqual(before["revision"], 0)

        self.assertEqual(migrate(self.conn, mig_012), [11, 12])
        self.assertEqual(current_version(self.conn), 12)
        after = self.conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone()
        self.assertEqual({column: after[column] for column in before}, dict(before, context_messages=10))

    def test_migration_012_preserves_saved_and_nonzero_context(self) -> None:
        mig_010 = self._copy_migrations_up_to(self.tmp / "mig_010", 10)
        mig_012 = self._copy_migrations_up_to(self.tmp / "mig_012", 12)
        epoch = "1970-01-01T00:00:00+00:00"
        saved_at = "2026-12-07T00:00:00+00:00"
        cases = ((0, saved_at, 4), (0, saved_at, 0), (7, epoch, 0), (0, epoch, 4))
        for context_messages, updated_at, revision in cases:
            with self.subTest(context_messages=context_messages, updated_at=updated_at, revision=revision):
                conn = connect(self.tmp / f"context_{context_messages}_{updated_at[:4]}_{revision}.db")
                try:
                    self.assertEqual(migrate(conn, mig_010), list(range(1, 11)))
                    with transaction(conn):
                        conn.execute(
                            "UPDATE chat_settings SET context_messages = ?, updated_at = ?, "
                            "revision = ?, enabled = 1, fallback_reply = 'keep', "
                            "base_url = 'https://provider.example/v1', model = 'keep-model', "
                            "api_key_ciphertext = 'keep-ciphertext' WHERE id = 1",
                            (context_messages, updated_at, revision),
                        )
                    before = dict(conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone())
                    self.assertEqual(migrate(conn, mig_012), [11, 12])
                    after = conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone()
                    self.assertEqual({column: after[column] for column in before}, before)
                finally:
                    conn.close()

    def test_privacy_migration_fresh_upgrade_constraints_and_rerun(self):
        with default_migrations_dir() as packaged:
            latest = latest_migration_version(packaged)
        pre_privacy = self._copy_migrations_up_to(self.tmp / "before_privacy", 12)
        fresh = connect(self.tmp / "fresh.db")
        try:
            self.assertEqual(migrate(fresh), list(range(1, latest + 1)))
            self.assertEqual(load_chat_settings_row(fresh).privacy, PrivacySettings())

            self.assertEqual(migrate(self.conn, pre_privacy), list(range(1, 13)))
            self.conn.execute(
                "UPDATE chat_settings SET revision=42, fallback_reply='keep', context_messages=6, "
                "updated_at='2026-01-01T00:00:00+00:00' WHERE id=1"
            )
            before = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
            self.assertEqual(migrate(self.conn), list(range(13, latest + 1)))
            updated = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
            expected = {**before, **dict.fromkeys(PRIVACY_FIELDS, 1)}
            self.assertEqual({name: updated[name] for name in expected}, expected)
            self.assertEqual(load_chat_settings_row(self.conn).privacy, PrivacySettings())
            for name in PRIVACY_FIELDS:
                for invalid in (None, -1, 2, "on"):
                    with self.subTest(name=name, invalid=invalid):
                        with self.assertRaises(sqlite3.IntegrityError):
                            self.conn.execute(f"UPDATE chat_settings SET {name} = ?", (invalid,))
            self.conn.execute("UPDATE chat_settings SET privacy_secrets = 0")
            self.assertEqual(migrate(self.conn), [])
            self.assertEqual(migrate(fresh), [])
            self.assertFalse(load_chat_settings_row(self.conn).privacy.privacy_secrets)
            self.assertEqual(current_version(self.conn), latest)
        finally:
            fresh.close()

    def test_prompt_leakage_migration_preserves_existing_privacy_settings(self) -> None:
        with default_migrations_dir() as packaged:
            prompt_migration = next(packaged.glob("*_chat_prompt_leakage.sql"))
            prompt_version = int(prompt_migration.name.split("_", 1)[0])
            latest = latest_migration_version(packaged)
        pre_prompt_leakage = self._copy_migrations_up_to(
            self.tmp / "before_prompt_leakage", prompt_version - 1,
        )
        self.assertEqual(migrate(self.conn, pre_prompt_leakage), list(range(1, prompt_version)))
        self.conn.execute(
            "UPDATE chat_settings SET privacy_host_location = 0, privacy_discord_identity = 0, "
            "revision = 17, updated_at = '2026-01-01T00:00:00+00:00' WHERE id = 1"
        )
        before = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
        self.assertEqual(migrate(self.conn), list(range(prompt_version, latest + 1)))
        after = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
        self.assertEqual({key: after[key] for key in before}, before)
        self.assertEqual(after["privacy_prompt_leakage"], 1)

        self.conn.execute("UPDATE chat_settings SET privacy_prompt_leakage = 0 WHERE id = 1")
        self.assertEqual(migrate(self.conn), [])
        self.assertFalse(load_chat_settings_row(self.conn).privacy.privacy_prompt_leakage)

    def test_phone_street_privacy_migration_preserves_existing_settings(self) -> None:
        with default_migrations_dir() as packaged:
            migration = next(packaged.glob("*_chat_phone_street_privacy.sql"))
            version = int(migration.name.split("_", 1)[0])
            latest = latest_migration_version(packaged)
        prior = self._copy_migrations_up_to(self.tmp / "before_phone_street_privacy", version - 1)
        self.assertEqual(migrate(self.conn, prior), list(range(1, version)))
        self.conn.execute(
            "UPDATE chat_settings SET privacy_email = 0, privacy_prompt_leakage = 0, "
            "revision = 17, updated_at = '2026-01-01T00:00:00+00:00' WHERE id = 1"
        )
        before = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
        self.assertEqual(migrate(self.conn), list(range(version, latest + 1)))
        after = dict(self.conn.execute("SELECT * FROM chat_settings").fetchone())
        expected = dict(before, privacy_phone=1, privacy_street_address=1)
        self.assertEqual({name: after[name] for name in expected}, expected)

        self.conn.execute("UPDATE chat_settings SET privacy_phone = 0, privacy_street_address = 0 WHERE id = 1")
        saved = load_chat_settings_row(self.conn)
        self.assertFalse(saved.privacy.privacy_phone)
        self.assertFalse(saved.privacy.privacy_street_address)
        self.assertEqual(migrate(self.conn), [])
        self.assertEqual(load_chat_settings_row(self.conn), saved)
        self.assertEqual(current_version(self.conn), latest)

    def test_migration_016_fresh_install_and_upgrade_preserve_settings(self) -> None:
        prior = self._copy_migrations_up_to(self.tmp / "before_chat_behavior", 15)
        up_to_16 = self._copy_migrations_up_to(self.tmp / "up_to_chat_behavior", 16)
        self.assertEqual(migrate(self.conn, prior), list(range(1, 16)))
        self.conn.execute(
            "UPDATE chat_settings SET revision = 7, enabled = 1, fallback_reply = 'saved', "
            "base_url = 'https://example.com/v1', model = 'fixture', "
            "context_messages = 3, privacy_phone = 0 WHERE id = 1"
        )
        before = dict(self.conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone())
        self.assertEqual(migrate(self.conn, up_to_16), [16])
        self.assertEqual(current_version(self.conn), 16)

        fresh = connect(self.tmp / "fresh_chat_behavior.db")
        self.addCleanup(fresh.close)
        self.assertEqual(migrate(fresh, up_to_16), list(range(1, 17)))
        defaults = {
            "reply_trigger_enabled": 1,
            "ack_reaction_enabled": 1,
            "typing_indicator_enabled": 1,
            "ack_emoji": "👀",
        }
        for conn in (self.conn, fresh):
            self.assertEqual(migrate(conn, up_to_16), [])
            row = dict(conn.execute("SELECT * FROM chat_settings WHERE id = 1").fetchone())
            self.assertEqual({name: row[name] for name in defaults}, defaults)
            if conn is self.conn:
                self.assertEqual(row, {**before, **defaults})
            for name in defaults:
                invalid = (None, "", "👀" * 65, b"blob") if name == "ack_emoji" else (None, -1, 2, 0.5)
                for value in invalid:
                    with self.subTest(field=name, value=value), self.assertRaises(sqlite3.IntegrityError):
                        conn.execute(f"UPDATE chat_settings SET {name} = ? WHERE id = 1", (value,))

    def test_migration_017_fresh_upgrade_from_016_rerun_and_fk_integrity(self) -> None:
        up_to_16 = self._copy_migrations_up_to(self.tmp / "before_reaction_roles", 16)
        self.assertEqual(migrate(self.conn, up_to_16), list(range(1, 17)))
        self.conn.execute(
            "INSERT INTO bot_status (id, started_at, last_beat_at, guild_id, command_count, "
            "version, gateway_connected, last_reconcile_at) "
            "VALUES (1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:01:00+00:00', '100', 2, '1.0.0', 1, NULL)"
        )
        self.conn.execute(
            "INSERT INTO guild_channels (guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
            "VALUES ('100', '200', 'roles', 'text', NULL, NULL, '2026-01-01T00:00:00+00:00')"
        )
        before_status = dict(self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone())

        latest = latest_migration_version()
        self.assertGreaterEqual(latest, 17)
        up_to_17 = self._copy_migrations_up_to(self.tmp / "through_reaction_roles", 17)
        self.assertEqual(migrate(self.conn, up_to_17), [17])
        self.assertEqual(current_version(self.conn), 17)
        self.assertEqual(migrate(self.conn, up_to_17), [])
        self.assertEqual(migrate(self.conn), list(range(18, latest + 1)))

        after_status = dict(self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone())
        for key, value in before_status.items():
            self.assertEqual(after_status[key], value)
        self.assertIsNone(after_status["reaction_roles_catalog_updated_at"])
        self.assertEqual(after_status["reaction_roles_catalog_ready"], 0)
        self.assertEqual(after_status["members_intent_status"], "off")

        ch_row = self.conn.execute(
            "SELECT name FROM guild_channels WHERE guild_id = '100' AND channel_id = '200'"
        ).fetchone()
        self.assertEqual(ch_row["name"], "roles")

        fresh = connect(self.tmp / "fresh_reaction_roles.db")
        self.addCleanup(fresh.close)
        self.assertEqual(migrate(fresh), list(range(1, latest + 1)))
        self.assertEqual(migrate(fresh), [])

        for conn in (self.conn, fresh):
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            for required in (
                "reaction_role_boards",
                "reaction_role_bindings",
                "reaction_role_member_roles",
                "reaction_role_sources",
                "guild_roles",
                "guild_emojis",
            ):
                self.assertIn(required, tables)

            # Verify FK cascade cleanup from board -> binding -> source and member_role -> source.
            conn.execute(
                "INSERT INTO reaction_role_boards "
                "(guild_id, channel_id, message_id, title, description, create_key, created_at, updated_at) "
                "VALUES ('100', '200', '300', 'Roles', 'Pick a role', 'ck_fk_test_1', "
                "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
            )
            board_id = conn.execute(
                "SELECT id FROM reaction_role_boards WHERE create_key = 'ck_fk_test_1'"
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reaction_role_bindings "
                "(board_id, position, emoji_key, emoji_value, role_id, updated_at) "
                "VALUES (?, 0, 'unicode:👍', '👍', '500', '2026-01-01T00:00:00+00:00')",
                (board_id,),
            )
            binding_id = conn.execute(
                "SELECT id FROM reaction_role_bindings WHERE board_id = ?", (board_id,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reaction_role_member_roles "
                "(guild_id, member_id, role_id, ownership, confirmed, updated_at) "
                "VALUES ('100', '900', '500', 'module', 1, '2026-01-01T00:00:00+00:00')"
            )
            conn.execute(
                "INSERT INTO reaction_role_sources "
                "(binding_id, member_id, role_id, kinds, created_at, last_seen_at) "
                "VALUES (?, '900', '500', 1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
                (binding_id,),
            )
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            conn.execute("DELETE FROM reaction_role_boards WHERE id = ?", (board_id,))
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM reaction_role_bindings WHERE board_id = ?", (board_id,)).fetchone()[0],
                0,
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM reaction_role_sources WHERE binding_id = ?", (binding_id,)).fetchone()[0],
                0,
            )
            conn.execute("DELETE FROM reaction_role_member_roles WHERE member_id = '900'")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_migration_010_fresh_and_upgrade_009_null_and_numeric_defaults(self) -> None:
        from datetime import datetime
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            FACTORY_CHARACTER_NAME,
            NORMALIZER_VERSION,
            SOURCE_SPEC_BUILTIN,
            _utc_iso,
            canonical_definition_json,
            delete_character_card,
            factory_character_definition,
            get_character_card_by_catalog_key,
            import_character_card,
        )
        from aibot.core.chat_settings import ChatProfilesUpdate, update_chat_profiles

        expected_seed_json = canonical_definition_json(factory_character_definition())

        # 1. Fresh DB: seeds one Assistant row, sets default_character_id, canonical JSON, UTC ISO timestamp.
        latest = latest_migration_version()
        self.assertEqual(migrate(self.conn), list(range(1, latest + 1)))
        self.assertEqual(self.conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        seed_rows = self.conn.execute(
            "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
            "FROM character_cards WHERE import_hash = ?",
            (BUILTIN_DEFAULT_CATALOG_KEY,),
        ).fetchall()
        self.assertEqual(len(seed_rows), 1)
        seed_raw = seed_rows[0]
        self.assertGreater(int(seed_raw["id"]), 0)
        self.assertEqual(seed_raw["name"], FACTORY_CHARACTER_NAME)
        self.assertEqual(seed_raw["source_spec"], SOURCE_SPEC_BUILTIN)
        self.assertEqual(seed_raw["normalizer_version"], NORMALIZER_VERSION)
        self.assertEqual(seed_raw["import_hash"], BUILTIN_DEFAULT_CATALOG_KEY)
        self.assertEqual(seed_raw["definition_json"].encode("utf-8"), expected_seed_json.encode("utf-8"))
        created_at = str(seed_raw["created_at"])
        self.assertIn("T", created_at)
        self.assertTrue(created_at.endswith("+00:00"), created_at)
        parsed_dt = datetime.fromisoformat(created_at)
        self.assertEqual(parsed_dt, datetime.fromisoformat(_utc_iso(parsed_dt)))

        cs_fresh = self.conn.execute(
            "SELECT default_character_id, revision FROM chat_settings WHERE id = 1"
        ).fetchone()
        assert cs_fresh is not None
        self.assertEqual(cs_fresh["default_character_id"], int(seed_raw["id"]))
        self.assertEqual(cs_fresh["revision"], 0)

        # Rerun migrations before and after deleting the unassigned seed: deleted seed stays deleted.
        self.assertEqual(migrate(self.conn), [])
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(expected_revision=0, default_character_id=None, context_tokens=4096),
            actor="test",
        )
        delete_character_card(self.conn, int(seed_raw["id"]), expected_revision=1, actor="test")
        self.assertIsNone(get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY))
        self.assertEqual(migrate(self.conn), [])
        self.assertIsNone(get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY))

        # 2. Populated 009 upgrade with NULL global default + explicit NULL and numeric overrides.
        mig_009_dir = self._copy_migrations_up_to(self.tmp / "mig_009", 9)
        mig_010_dir = self._copy_migrations_up_to(self.tmp / "mig_010", 10)
        null_conn = connect(self.tmp / "upgrade_009_null.db")
        try:
            self.assertEqual(migrate(null_conn, mig_009_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])
            imp = import_character_card(
                null_conn,
                b'{"name":"Existing Card","description":"Keep me","personality":"","scenario":"","first_mes":"","mes_example":""}',
                actor="test",
            )
            with transaction(null_conn):
                null_conn.execute(
                    "UPDATE chat_settings SET revision = 5, default_character_id = NULL, "
                    "context_tokens = 8192, context_messages = 4 WHERE id = 1"
                )
                null_conn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test'), "
                    "('7', '20', '2026-12-07T00:00:00+00:00', 'test')"
                )
                null_conn.execute(
                    "INSERT INTO channel_chat_overrides (guild_id, channel_id, character_id) "
                    "VALUES ('7', '10', NULL), ('7', '20', ?)",
                    (imp.card_id,),
                )
            before_checksums = {
                int(r["version"]): str(r["checksum"])
                for r in null_conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
            }
            before_import = dict(
                null_conn.execute("SELECT * FROM character_cards WHERE id = ?", (imp.card_id,)).fetchone()
            )

            self.assertEqual(migrate(null_conn, mig_010_dir), [10])
            self.assertEqual(current_version(null_conn), 10)
            self.assertEqual(null_conn.execute("PRAGMA foreign_key_check").fetchall(), [])

            seed = get_character_card_by_catalog_key(null_conn, BUILTIN_DEFAULT_CATALOG_KEY)
            assert seed is not None
            self.assertNotEqual(seed.id, imp.card_id)
            self.assertEqual(seed.definition_json.encode("utf-8"), expected_seed_json.encode("utf-8"))

            cs_row = null_conn.execute(
                "SELECT default_character_id, revision, context_tokens, context_messages "
                "FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert cs_row is not None
            self.assertEqual(cs_row["default_character_id"], seed.id)
            self.assertEqual(cs_row["revision"], 5)
            self.assertEqual(cs_row["context_tokens"], 8192)
            self.assertEqual(cs_row["context_messages"], 4)

            # Preserved existing card, channel overrides (including explicit NULL), and earlier checksums.
            after_import = dict(
                null_conn.execute("SELECT * FROM character_cards WHERE id = ?", (imp.card_id,)).fetchone()
            )
            self.assertEqual(after_import, before_import)
            overrides = {
                str(r["channel_id"]): r["character_id"]
                for r in null_conn.execute(
                    "SELECT channel_id, character_id FROM channel_chat_overrides ORDER BY channel_id"
                ).fetchall()
            }
            self.assertEqual(overrides, {"10": None, "20": imp.card_id})
            after_checksums = {
                int(r["version"]): str(r["checksum"])
                for r in null_conn.execute("SELECT version, checksum FROM schema_migrations WHERE version <= 9").fetchall()
            }
            self.assertEqual(after_checksums, before_checksums)
        finally:
            null_conn.close()

        # 3. Populated 009 upgrade with existing numeric global default preserves it unchanged.
        num_conn = connect(self.tmp / "upgrade_009_numeric.db")
        try:
            self.assertEqual(migrate(num_conn, mig_009_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])
            imp = import_character_card(
                num_conn,
                b'{"name":"Assigned Card","description":"Stay default","personality":"","scenario":"","first_mes":"","mes_example":""}',
                actor="test",
            )
            with transaction(num_conn):
                num_conn.execute(
                    "UPDATE chat_settings SET revision = 9, default_character_id = ? WHERE id = 1",
                    (imp.card_id,),
                )
                num_conn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
                )
                num_conn.execute(
                    "INSERT INTO channel_chat_overrides (guild_id, channel_id, character_id) "
                    "VALUES ('7', '10', NULL)"
                )

            self.assertEqual(migrate(num_conn, mig_010_dir), [10])
            self.assertEqual(num_conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            seed = get_character_card_by_catalog_key(num_conn, BUILTIN_DEFAULT_CATALOG_KEY)
            assert seed is not None
            cs_row = num_conn.execute(
                "SELECT default_character_id, revision FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert cs_row is not None
            self.assertEqual(cs_row["default_character_id"], imp.card_id)
            self.assertEqual(cs_row["revision"], 9)
            ov = num_conn.execute(
                "SELECT character_id FROM channel_chat_overrides WHERE guild_id = '7' AND channel_id = '10'"
            ).fetchone()
            assert ov is not None
            self.assertIsNone(ov["character_id"])
        finally:
            num_conn.close()

    def test_old_009_reader_connection_reads_migrated_cards_and_documents_prompt_compat_limit(self) -> None:
        import json
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            CharacterCardRecord,
            import_character_card,
        )
        from aibot.core.chat_prompt import (
            ResolvedProfile,
            TranscriptRecord,
            assemble_prompt,
            is_factory_prompt_definition,
            resolve_profile,
        )
        from aibot.core.chat_settings import ChatSettingsRow
        from aibot.core.db import read_transaction

        mig_009_dir = self._copy_migrations_up_to(self.tmp / "mig_009_reader", 9)
        mig_010_dir = self._copy_migrations_up_to(self.tmp / "mig_010_reader", 10)
        db_path = self.tmp / "reader_compat.db"
        reader_conn = connect(db_path)
        writer_conn = connect(db_path)
        try:
            self.assertEqual(migrate(reader_conn, mig_009_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])
            imp = import_character_card(
                reader_conn,
                b'{"name":"Legacy Import","description":"Kept across 010","personality":"","scenario":"","first_mes":"","mes_example":""}',
                actor="test",
            )
            # Touch reader_conn on 009 before migration 010 runs on writer_conn.
            self.assertEqual(current_version(reader_conn), 9)

            self.assertEqual(migrate(writer_conn, mig_010_dir), [10])
            self.assertEqual(current_version(writer_conn), 10)

            # Start a fresh read on the original 009 reader connection using the exact pre-010 query.
            def _old_bot_query(conn: sqlite3.Connection, card_id: int) -> CharacterCardRecord:
                row = conn.execute(
                    "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
                    "FROM character_cards WHERE id = ?",
                    (card_id,),
                ).fetchone()
                assert row is not None
                defn_json = str(row["definition_json"])
                defn = json.loads(defn_json)
                assert isinstance(defn, dict)
                return CharacterCardRecord(
                    id=int(row["id"]),
                    name=str(row["name"]),
                    source_spec=str(row["source_spec"]),
                    normalizer_version=int(row["normalizer_version"]),
                    definition=defn,
                    definition_json=defn_json,
                    import_hash=str(row["import_hash"]),
                    created_at=str(row["created_at"]),
                    assignment_count=0,
                )

            with read_transaction(reader_conn):
                row = reader_conn.execute(
                    "SELECT revision, enabled, fallback_reply, base_url, model, "
                    "api_key_ciphertext, updated_at, default_character_id, context_tokens, context_messages "
                    "FROM chat_settings WHERE id = 1"
                ).fetchone()
                assert row is not None
                settings = ChatSettingsRow(**dict(row, enabled=bool(row["enabled"])))
                assert settings.default_character_id is not None
                seed_card = _old_bot_query(reader_conn, settings.default_character_id)
                import_card = _old_bot_query(reader_conn, imp.card_id)

            self.assertEqual(seed_card.import_hash, BUILTIN_DEFAULT_CATALOG_KEY)
            self.assertEqual(import_card.import_hash, imp.import_hash)
            self.assertEqual(import_card.definition["description"], "Kept across 010")

            # Pre-010 resolver + assembler behavior vs old stock baseline.
            stock_profile = ResolvedProfile(is_builtin=True)
            pre010_resolved = resolve_profile(settings, None, seed_card)
            self.assertFalse(pre010_resolved.is_builtin)

            fixed_history = (
                TranscriptRecord(source="member", speaker="Bob", text="earlier note"),
                TranscriptRecord(source="bot", speaker="Helper", text="prior reply"),
            )

            old_stock_ctx0 = assemble_prompt(
                profile=stock_profile,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=0,
            )
            pre010_seed_ctx0 = assemble_prompt(
                profile=pre010_resolved,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=0,
            )
            # Documented compatibility limit: pre-010 context-0 payload differs on numeric seed.
            self.assertNotEqual(pre010_seed_ctx0.messages, old_stock_ctx0.messages)

            old_stock_ctx3 = assemble_prompt(
                profile=stock_profile,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=3,
                history_records=fixed_history,
            )
            pre010_seed_ctx3 = assemble_prompt(
                profile=pre010_resolved,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=3,
                history_records=fixed_history,
            )
            # Pre-010 positive-context payload matches old stock baseline.
            self.assertEqual(pre010_seed_ctx3.messages, old_stock_ctx3.messages)

            # Upgraded listener path runs equivalence helper between resolve_profile and assemble_prompt.
            self.assertTrue(is_factory_prompt_definition(seed_card.name, seed_card.definition))
            upgraded_profile = ResolvedProfile(
                is_builtin=True,
                card=None,
                card_id=pre010_resolved.card_id,
                source=pre010_resolved.source,
                unavailable=False,
            )
            upgraded_ctx0 = assemble_prompt(
                profile=upgraded_profile,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=0,
            )
            upgraded_ctx3 = assemble_prompt(
                profile=upgraded_profile,
                user_text="Hello there",
                author_name="Alice",
                context_tokens=4096,
                context_messages=3,
                history_records=fixed_history,
            )
            self.assertEqual(upgraded_ctx0.messages, old_stock_ctx0.messages)
            self.assertEqual(upgraded_ctx3.messages, old_stock_ctx3.messages)
        finally:
            reader_conn.close()
            writer_conn.close()

    def test_migration_011_upgrade_from_010_and_rollback_chain_behavior(self) -> None:
        mig_010_dir = self._copy_migrations_up_to(self.tmp / "mig_010", 10)
        mig_011_dir = self._copy_migrations_up_to(self.tmp / "mig_011", 11)
        uconn = connect(self.tmp / "upgrade_010.db")
        try:
            self.assertEqual(migrate(uconn, mig_010_dir), list(range(1, 11)))
            self.assertEqual(current_version(uconn), 10)
            with transaction(uconn):
                uconn.execute(
                    "UPDATE chat_settings SET enabled = 1, fallback_reply = 'stay-v10', "
                    "base_url = 'https://provider.example/v1', model = 'model-v10', "
                    "api_key_ciphertext = 'cipher-v10', revision = 6, "
                    "context_tokens = 8192, context_messages = 5 WHERE id = 1"
                )
                uconn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', '10', '2026-12-08T00:00:00+00:00', 'test')"
                )

            latest = latest_migration_version()
            self.assertEqual(migrate(uconn), list(range(11, latest + 1)))
            self.assertEqual(current_version(uconn), latest)
            self.assertEqual(uconn.execute("PRAGMA foreign_key_check").fetchall(), [])

            row = uconn.execute(
                "SELECT revision, enabled, fallback_reply, base_url, model, api_key_ciphertext, "
                "context_tokens, context_messages, tools_enabled, tool_turn_timeout_s, "
                "web_search_timeout_s, tool_output_bytes, web_search_max_results, "
                "web_search_requests_per_minute FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert row is not None
            self.assertEqual(row["revision"], 6)
            self.assertEqual(row["enabled"], 1)
            self.assertEqual(row["fallback_reply"], "stay-v10")
            self.assertEqual(row["base_url"], "https://provider.example/v1")
            self.assertEqual(row["model"], "model-v10")
            self.assertEqual(row["api_key_ciphertext"], "cipher-v10")
            self.assertEqual(row["context_tokens"], 8192)
            self.assertEqual(row["context_messages"], 5)
            self.assertEqual(row["tools_enabled"], 0)
            self.assertEqual(row["tool_turn_timeout_s"], 30)
            self.assertEqual(row["web_search_timeout_s"], 4)
            self.assertEqual(row["tool_output_bytes"], 2048)
            self.assertEqual(row["web_search_max_results"], 4)
            self.assertEqual(row["web_search_requests_per_minute"], 12)
            self.assertEqual(
                uconn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0],
                0,
            )

            # Column CHECK constraints and FK cascade on channel_allowlist.
            for bad_sql in (
                "UPDATE chat_settings SET tools_enabled = 2 WHERE id = 1",
                "UPDATE chat_settings SET tool_turn_timeout_s = 16 WHERE id = 1",
                "UPDATE chat_settings SET tool_turn_timeout_s = 31 WHERE id = 1",
                "UPDATE chat_settings SET web_search_timeout_s = 2 WHERE id = 1",
                "UPDATE chat_settings SET web_search_timeout_s = 5 WHERE id = 1",
                "UPDATE chat_settings SET tool_output_bytes = 511 WHERE id = 1",
                "UPDATE chat_settings SET tool_output_bytes = 3073 WHERE id = 1",
                "UPDATE chat_settings SET web_search_max_results = 0 WHERE id = 1",
                "UPDATE chat_settings SET web_search_max_results = 7 WHERE id = 1",
                "UPDATE chat_settings SET web_search_requests_per_minute = 0 WHERE id = 1",
                "UPDATE chat_settings SET web_search_requests_per_minute = 31 WHERE id = 1",
            ):
                with self.subTest(bad_sql=bad_sql):
                    with self.assertRaises(sqlite3.IntegrityError):
                        with transaction(uconn):
                            uconn.execute(bad_sql)

            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO channel_chat_tools (guild_id, channel_id, tool_name) "
                    "VALUES ('7', '10', 'web_search')"
                )
            with transaction(uconn):
                uconn.execute(
                    "DELETE FROM channel_allowlist WHERE guild_id = '7' AND channel_id = '10'"
                )
            self.assertEqual(
                uconn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0],
                0,
            )

            # Against a v11 DB, a 001-010 chain fails as ahead of expected, while retaining
            # byte-identical 011 succeeds with zero migrations reapplied.
            v11_conn = connect(self.tmp / "disposable_v11.db")
            try:
                self.assertEqual(migrate(v11_conn, mig_011_dir), list(range(1, 12)))
                self.assertEqual(current_version(v11_conn), 11)
                with self.assertRaisesRegex(MigrationError, "ahead of migrations on disk"):
                    migrate(v11_conn, mig_010_dir)
                self.assertEqual(migrate(v11_conn, mig_011_dir), [])
            finally:
                v11_conn.close()
        finally:
            uconn.close()

    def test_migration_019_upgrade_from_018_preserves_rows_and_null_positions(self) -> None:
        up_to_18 = self._copy_migrations_up_to(self.tmp / "before_channel_positions", 18)
        up_to_19 = self._copy_migrations_up_to(self.tmp / "through_channel_positions", 19)
        uconn = connect(self.tmp / "upgrade_018.db")
        try:
            self.assertEqual(migrate(uconn, up_to_18), list(range(1, 19)))
            self.assertEqual(current_version(uconn), 18)
            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO guild_channels "
                    "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
                    "VALUES "
                    "('100', '200', 'general', 'text', '10', 'Community', '2026-12-28T00:00:00+00:00'), "
                    "('100', '201', 'lounge', 'voice', NULL, NULL, '2026-12-28T00:00:00+00:00')"
                )
                uconn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('100', '200', '2026-12-28T00:00:00+00:00', 'panel')"
                )

            self.assertEqual(migrate(uconn, up_to_19), [19])
            self.assertEqual(current_version(uconn), 19)
            self.assertEqual(migrate(uconn, up_to_19), [])
            self.assertEqual(uconn.execute("PRAGMA foreign_key_check").fetchall(), [])

            channels = [
                dict(row)
                for row in uconn.execute(
                    "SELECT guild_id, channel_id, name, kind, category_id, category_name, "
                    "position, category_position, updated_at "
                    "FROM guild_channels ORDER BY channel_id"
                ).fetchall()
            ]
            self.assertEqual(
                channels,
                [
                    {
                        "guild_id": "100",
                        "channel_id": "200",
                        "name": "general",
                        "kind": "text",
                        "category_id": "10",
                        "category_name": "Community",
                        "position": None,
                        "category_position": None,
                        "updated_at": "2026-12-28T00:00:00+00:00",
                    },
                    {
                        "guild_id": "100",
                        "channel_id": "201",
                        "name": "lounge",
                        "kind": "voice",
                        "category_id": None,
                        "category_name": None,
                        "position": None,
                        "category_position": None,
                        "updated_at": "2026-12-28T00:00:00+00:00",
                    },
                ],
            )
            allowlist = [
                dict(row)
                for row in uconn.execute(
                    "SELECT guild_id, channel_id, added_at, added_by FROM channel_allowlist"
                ).fetchall()
            ]
            self.assertEqual(
                allowlist,
                [
                    {
                        "guild_id": "100",
                        "channel_id": "200",
                        "added_at": "2026-12-28T00:00:00+00:00",
                        "added_by": "panel",
                    }
                ],
            )

            # A legacy 018 write omitting position columns still succeeds with NULL defaults.
            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO guild_channels "
                    "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
                    "VALUES ('100', '202', 'news', 'announcement', NULL, NULL, '2026-12-28T00:01:00+00:00')"
                )
            legacy_row = uconn.execute(
                "SELECT position, category_position FROM guild_channels "
                "WHERE guild_id = '100' AND channel_id = '202'"
            ).fetchone()
            self.assertIsNotNone(legacy_row)
            self.assertIsNone(legacy_row["position"])
            self.assertIsNone(legacy_row["category_position"])
        finally:
            uconn.close()


if __name__ == "__main__":
    unittest.main()
