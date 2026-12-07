"""Tests for aibot.core.migrate and aibot/migrations/001_foundation.sql."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import unittest

from aibot.core.db import connect, transaction
from aibot.core.migrate import (
    MigrationError,
    current_version,
    default_migrations_dir,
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

        applied = migrate(self.conn)
        self.assertEqual(applied, [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(current_version(self.conn), 9)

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

        # Running a second time returns [] and does not modify history.
        before = self.conn.execute("SELECT * FROM schema_migrations").fetchall()
        self.assertEqual(migrate(self.conn), [])
        after = self.conn.execute("SELECT * FROM schema_migrations").fetchall()
        self.assertEqual([dict(r) for r in before], [dict(r) for r in after])

    def test_checksum_change_raises_migration_error(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])

        sql_file = mig_dir / "001_foundation.sql"
        sql_file.write_text(sql_file.read_text(encoding="utf-8") + "\n-- tampered\n", encoding="utf-8")

        with self.assertRaisesRegex(MigrationError, "checksum mismatch"):
            migrate(self.conn, mig_dir)

    def test_failing_migration_leaves_no_partial_version(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])

        bad_file = mig_dir / "010_broken.sql"
        bad_file.write_text(
            "CREATE TABLE partial_table (id INTEGER PRIMARY KEY);\n"
            "THIS IS NOT VALID SQL;\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(MigrationError, "migration 10"):
            migrate(self.conn, mig_dir)

        self.assertEqual(current_version(self.conn), 9)
        partial = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'partial_table'"
        ).fetchone()
        self.assertIsNone(partial)

    def test_deleted_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        (mig_dir / "010_extra.sql").write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

        # Delete earlier applied migration while version 10 remains on disk.
        (mig_dir / "001_foundation.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "no corresponding file"):
            migrate(self.conn, mig_dir)

    def test_database_version_ahead_of_disk_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        (mig_dir / "010_extra.sql").write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

        (mig_dir / "010_extra.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "ahead of migrations on disk"):
            migrate(self.conn, mig_dir)

    def test_renamed_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9])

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
                (mig_dir / "010_tx.sql").write_text(sql, encoding="utf-8")
                conn = connect(self.tmp / f"tx_{keyword.lower()}.db")
                try:
                    with self.assertRaisesRegex(MigrationError, keyword):
                        migrate(conn, mig_dir)
                    self.assertEqual(current_version(conn), 0)
                finally:
                    conn.close()

    def test_quoted_literal_containing_commit_is_accepted_and_applied(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "mig_literal_commit")
        (mig_dir / "010_literal_commit.sql").write_text(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);\n"
            "INSERT INTO notes (body) VALUES ('hello; COMMIT; world');\n",
            encoding="utf-8",
        )

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(current_version(self.conn), 10)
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
        (mig_dir / "010_invalid_utf8.sql").write_bytes(b"\xff\xfeCREATE TABLE x (id INT);\n")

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

        self.assertEqual(results, [[], [1, 2, 3, 4, 5, 6, 7, 8, 9]])
        verify_conn = connect(db_path)
        try:
            self.assertEqual(current_version(verify_conn), 9)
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
                    "base_url = 'https://provider.example/v1', model = 'm1', revision = 4 WHERE id = 1"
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

            self.assertEqual(migrate(uconn), [8, 9])
            self.assertEqual(current_version(uconn), 9)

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
            self.assertIsNone(row["default_character_id"])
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

            self.assertEqual(migrate(uconn), [9])
            self.assertEqual(current_version(uconn), 9)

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
            self.assertIsNone(row["default_character_id"])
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


if __name__ == "__main__":
    unittest.main()
