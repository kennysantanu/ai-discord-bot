"""SQLite connection and transaction helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import itertools
from pathlib import Path
import sqlite3

_savepoint_counter = itertools.count(1)


class DatabaseError(sqlite3.DatabaseError):
    """Raised when SQLite connection setup or transaction invariants fail."""


def connect(path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL, busy timeout, and foreign keys."""
    db_path = Path(path)
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
        mode = str(row[0]).lower() if row is not None and row[0] is not None else ""
        if mode != "wal":
            raise DatabaseError(
                f"PRAGMA journal_mode=WAL returned {mode!r}, expected 'wal'"
            )
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run a block inside a ``BEGIN IMMEDIATE`` transaction, or a savepoint if nested."""
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        else:
            if conn.in_transaction:
                try:
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        try:
                            conn.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
                    raise
            if conn.in_transaction:
                raise DatabaseError("transaction remained active after COMMIT")
        return

    savepoint = f"sp_{next(_savepoint_counter)}"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise
    else:
        if conn.in_transaction:
            try:
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            except BaseException:
                if conn.in_transaction:
                    try:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    except sqlite3.Error:
                        pass
                raise
