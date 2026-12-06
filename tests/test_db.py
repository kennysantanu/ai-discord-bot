"""Tests for aibot.core.db."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from aibot.core.db import DatabaseError, connect, transaction


class TestDb(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "nested" / "dir" / "aibot.db"
        self.conn = connect(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_connect_creates_dirs_and_sets_pragmas(self) -> None:
        self.assertTrue(self.db_path.exists())
        self.assertIs(self.conn.row_factory, sqlite3.Row)
        self.assertIsNone(self.conn.isolation_level)

        journal_mode = self.conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy_timeout = self.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        foreign_keys = self.conn.execute("PRAGMA foreign_keys").fetchone()[0]

        self.assertEqual(str(journal_mode).lower(), "wal")
        self.assertEqual(int(busy_timeout), 5000)
        self.assertEqual(int(foreign_keys), 1)

    def test_foreign_keys_enforced(self) -> None:
        with transaction(self.conn):
            self.conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
            self.conn.execute(
                "CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL "
                "REFERENCES parent(id))"
            )

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute("INSERT INTO child (id, parent_id) VALUES (1, 999)")

    def test_nested_transaction_inner_rollback_preserves_outer(self) -> None:
        with transaction(self.conn):
            self.conn.execute("CREATE TABLE items (name TEXT PRIMARY KEY)")

        with transaction(self.conn):
            self.conn.execute("INSERT INTO items (name) VALUES ('outer')")
            with self.assertRaises(RuntimeError):
                with transaction(self.conn):
                    self.conn.execute("INSERT INTO items (name) VALUES ('inner')")
                    raise RuntimeError("abort inner")

        rows = [r["name"] for r in self.conn.execute("SELECT name FROM items").fetchall()]
        self.assertEqual(rows, ["outer"])

    def test_nested_transaction_unhandled_exception_rolls_back_all(self) -> None:
        with transaction(self.conn):
            self.conn.execute("CREATE TABLE items (name TEXT PRIMARY KEY)")

        with self.assertRaises(RuntimeError):
            with transaction(self.conn):
                self.conn.execute("INSERT INTO items (name) VALUES ('outer')")
                with transaction(self.conn):
                    self.conn.execute("INSERT INTO items (name) VALUES ('inner')")
                    raise RuntimeError("abort all")

        rows = self.conn.execute("SELECT name FROM items").fetchall()
        self.assertEqual(rows, [])

    def test_connect_raises_when_wal_mode_unavailable(self) -> None:
        with self.assertRaisesRegex(DatabaseError, "expected 'wal'"):
            connect(Path(":memory:"))

    def test_transaction_holds_begin_immediate_lock(self) -> None:
        with transaction(self.conn):
            self.conn.execute("CREATE TABLE lock_test (id INTEGER PRIMARY KEY)")

        other = sqlite3.connect(self.db_path, isolation_level=None)
        try:
            other.execute("PRAGMA busy_timeout=0")
            with transaction(self.conn):
                with self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                    other.execute("BEGIN IMMEDIATE")
        finally:
            other.close()

    def test_commit_failure_rolls_back_transaction(self) -> None:
        with transaction(self.conn):
            self.conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
            self.conn.execute(
                "CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL "
                "REFERENCES parent(id))"
            )

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute("PRAGMA defer_foreign_keys = ON")
                self.conn.execute("INSERT INTO child (id, parent_id) VALUES (1, 999)")

        self.assertFalse(self.conn.in_transaction)
        rows = self.conn.execute("SELECT * FROM child").fetchall()
        self.assertEqual(rows, [])

    def test_transaction_raises_if_still_in_transaction_after_commit(self) -> None:
        class _StuckConn:
            def __init__(self) -> None:
                self.in_transaction = False
                self.executed: list[str] = []

            def execute(self, sql: str) -> None:
                self.executed.append(sql)
                if sql == "BEGIN IMMEDIATE":
                    self.in_transaction = True

        fake = _StuckConn()
        with self.assertRaisesRegex(DatabaseError, "remained active after COMMIT"):
            with transaction(fake):  # type: ignore[arg-type]
                pass
        self.assertEqual(fake.executed, ["BEGIN IMMEDIATE", "COMMIT"])


if __name__ == "__main__":
    unittest.main()
