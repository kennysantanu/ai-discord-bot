"""Tests for aibot.core.migrate and aibot/migrations/001_foundation.sql."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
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
        self.assertEqual(applied, [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(current_version(self.conn), 7)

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

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7])

        sql_file = mig_dir / "001_foundation.sql"
        sql_file.write_text(sql_file.read_text(encoding="utf-8") + "\n-- tampered\n", encoding="utf-8")

        with self.assertRaisesRegex(MigrationError, "checksum mismatch"):
            migrate(self.conn, mig_dir)

    def test_failing_migration_leaves_no_partial_version(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7])

        bad_file = mig_dir / "008_broken.sql"
        bad_file.write_text(
            "CREATE TABLE partial_table (id INTEGER PRIMARY KEY);\n"
            "THIS IS NOT VALID SQL;\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(MigrationError, "migration 8"):
            migrate(self.conn, mig_dir)

        self.assertEqual(current_version(self.conn), 7)
        partial = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'partial_table'"
        ).fetchone()
        self.assertIsNone(partial)

    def test_deleted_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        (mig_dir / "008_extra.sql").write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8])

        # Delete earlier applied migration while version 8 remains on disk.
        (mig_dir / "001_foundation.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "no corresponding file"):
            migrate(self.conn, mig_dir)

    def test_database_version_ahead_of_disk_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        (mig_dir / "008_extra.sql").write_text(
            "CREATE TABLE extra (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8])

        (mig_dir / "008_extra.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "ahead of migrations on disk"):
            migrate(self.conn, mig_dir)

    def test_renamed_applied_migration_raises(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "migrations")
        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7])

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
                (mig_dir / "008_tx.sql").write_text(sql, encoding="utf-8")
                conn = connect(self.tmp / f"tx_{keyword.lower()}.db")
                try:
                    with self.assertRaisesRegex(MigrationError, keyword):
                        migrate(conn, mig_dir)
                    self.assertEqual(current_version(conn), 0)
                finally:
                    conn.close()

    def test_quoted_literal_containing_commit_is_accepted_and_applied(self) -> None:
        mig_dir = _copy_packaged_migrations(self.tmp / "mig_literal_commit")
        (mig_dir / "008_literal_commit.sql").write_text(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);\n"
            "INSERT INTO notes (body) VALUES ('hello; COMMIT; world');\n",
            encoding="utf-8",
        )

        self.assertEqual(migrate(self.conn, mig_dir), [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(current_version(self.conn), 8)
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
        (mig_dir / "008_invalid_utf8.sql").write_bytes(b"\xff\xfeCREATE TABLE x (id INT);\n")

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

        self.assertEqual(results, [[], [1, 2, 3, 4, 5, 6, 7]])
        verify_conn = connect(db_path)
        try:
            self.assertEqual(current_version(verify_conn), 7)
        finally:
            verify_conn.close()


if __name__ == "__main__":
    unittest.main()
