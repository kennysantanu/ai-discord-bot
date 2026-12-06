"""Versioned SQLite migration runner with SHA-256 verification."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib import resources
from pathlib import Path
import re
import sqlite3
import sys

from aibot.core.db import transaction

_MIGRATION_PATTERN = re.compile(r"^(\d+)_(.+)\.sql$")

_FORBIDDEN_TX_KEYWORDS = frozenset(
    {"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"}
)

_SCHEMA_MIGRATIONS_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  checksum TEXT NOT NULL,
  applied_at TEXT NOT NULL
)
"""


class MigrationError(RuntimeError):
    """Raised when migration discovery, checksum verification, or execution fails."""


@contextmanager
def default_migrations_dir() -> Iterator[Path]:
    """Yield a filesystem path to the packaged ``aibot.migrations`` directory."""
    resource = resources.files("aibot.migrations")
    with resources.as_file(resource) as path:
        yield path


def _leading_sql_keyword(stmt: str) -> str | None:
    """Return the uppercased first SQL keyword after leading whitespace and comments."""
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and stmt[i + 1] == "-":
            end = stmt.find("\n", i + 2)
            if end == -1:
                return None
            i = end + 1
            continue
        if ch == "/" and i + 1 < n and stmt[i + 1] == "*":
            end = stmt.find("*/", i + 2)
            if end == -1:
                return None
            i = end + 2
            continue
        break

    start = i
    while i < n and (stmt[i].isalnum() or stmt[i] == "_"):
        i += 1
    if i == start:
        return None
    return stmt[start:i].upper()


def _validate_migration_statements(version: int, name: str, statements: list[str]) -> None:
    """Reject SQL transaction-control statements that could escape the runner transaction."""
    for stmt in statements:
        keyword = _leading_sql_keyword(stmt)
        if keyword in _FORBIDDEN_TX_KEYWORDS:
            raise MigrationError(
                f"migration {version} ({name}) contains forbidden transaction-control "
                f"statement: {keyword}"
            )


def _split_sql_statements(sql: str) -> list[str]:
    """Split a SQL script into executable statements without using ``executescript``."""
    statements: list[str] = []
    buf: list[str] = []
    has_code = False
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            end = sql.find("\n", i + 2)
            if end == -1:
                buf.append(sql[i:])
                i = n
            else:
                buf.append(sql[i : end + 1])
                i = end + 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                buf.append(sql[i:])
                has_code = True  # Unterminated comment should fail in SQLite.
                i = n
            else:
                buf.append(sql[i : end + 2])
                i = end + 2
            continue

        # Single- or double-quoted literal/identifier.
        if ch in ("'", '"'):
            quote = ch
            has_code = True
            start = i
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            buf.append(sql[start:i])
            continue

        buf.append(ch)
        if not ch.isspace():
            has_code = True

        if ch == ";":
            candidate = "".join(buf)
            if sqlite3.complete_statement(candidate):
                if has_code:
                    statements.append(candidate.strip())
                buf.clear()
                has_code = False
        i += 1

    tail = "".join(buf).strip()
    if tail and has_code:
        statements.append(tail)

    return statements


def _discover_migrations(migrations_dir: Path) -> list[tuple[int, str, Path]]:
    directory = Path(migrations_dir)
    if not directory.is_dir():
        raise MigrationError(f"migrations directory does not exist: {directory}")

    found: dict[int, tuple[str, Path]] = {}
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        match = _MIGRATION_PATTERN.match(entry.name)
        if not match:
            continue
        version = int(match.group(1))
        if version <= 0:
            raise MigrationError(f"migration version must be positive: {entry.name}")
        if version in found:
            raise MigrationError(
                f"duplicate migration version {version}: {found[version][1].name} and {entry.name}"
            )
        found[version] = (entry.name, entry)

    return [(version, name, path) for version, (name, path) in sorted(found.items())]


def current_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied migration version, or 0 if none have been applied."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
    ).fetchone()
    if exists is None:
        return 0
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0])


def latest_migration_version(migrations_dir: Path | None = None) -> int:
    """Return the highest migration version available on disk, or 0 if none exist."""
    if migrations_dir is None:
        with default_migrations_dir() as packaged_dir:
            return latest_migration_version(packaged_dir)
    migrations = _discover_migrations(migrations_dir)
    return max((version for version, _, _ in migrations), default=0)


def _busy_timeout_ms(conn: sqlite3.Connection) -> int | None:
    try:
        row = conn.execute("PRAGMA busy_timeout").fetchone()
    except sqlite3.Error:
        return None
    if row is None or row[0] is None:
        return None
    return int(row[0])


@contextmanager
def _acquire_migration_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Enter a ``BEGIN IMMEDIATE`` transaction, wrapping lock acquisition failures."""
    ctx = transaction(conn)
    try:
        entered = ctx.__enter__()
    except sqlite3.OperationalError as exc:
        timeout_ms = _busy_timeout_ms(conn)
        timeout_desc = f"{timeout_ms}ms" if timeout_ms is not None else "configured"
        raise MigrationError(
            f"could not acquire migration write lock within busy_timeout ({timeout_desc}): {exc}"
        ) from exc
    try:
        yield entered
    except BaseException:
        if not ctx.__exit__(*sys.exc_info()):
            raise
    else:
        ctx.__exit__(None, None, None)


def migrate(conn: sqlite3.Connection, migrations_dir: Path | None = None) -> list[int]:
    """Verify applied migration checksums and apply pending ``NNN_*.sql`` migrations.

    Raises ``MigrationError`` if ``conn`` is already in a transaction, because nesting
    inside a caller's transaction would silently downgrade ``BEGIN IMMEDIATE`` to a
    savepoint instead of acquiring a top-level write lock.

    All pending versions run inside a single outer ``BEGIN IMMEDIATE`` transaction with
    per-version savepoints, so a failing version rolls back any versions applied earlier
    in the same ``migrate()`` call. This is acceptable because holding one outer write
    transaction prevents concurrent runners from observing half-migrated state, SQLite
    DDL is transactional (leaving the database cleanly at its pre-call version), and
    migrations are small startup steps that can be re-run after fixing the failure.
    """
    if conn.in_transaction:
        raise MigrationError("migrate() must not be called while a transaction is active")

    if migrations_dir is None:
        with default_migrations_dir() as packaged_dir:
            return migrate(conn, packaged_dir)

    migrations = _discover_migrations(migrations_dir)

    with _acquire_migration_transaction(conn):
        conn.execute(_SCHEMA_MIGRATIONS_DDL)

    with _acquire_migration_transaction(conn):
        applied_rows = conn.execute(
            "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
        ).fetchall()
        applied: dict[int, sqlite3.Row] = {int(row["version"]): row for row in applied_rows}
        by_version = {version: (name, path) for version, name, path in migrations}
        max_disk_version = max(by_version, default=0)

        if applied:
            db_max = max(applied)
            if db_max > max_disk_version:
                raise MigrationError(
                    f"database version {db_max} is ahead of migrations on disk "
                    f"({max_disk_version})"
                )

        for version, row in applied.items():
            if version not in by_version:
                raise MigrationError(
                    f"applied migration {version} ({row['name']}) has no corresponding file on disk"
                )
            disk_name = by_version[version][0]
            if row["name"] != disk_name:
                raise MigrationError(
                    f"name mismatch for migration {version}: "
                    f"recorded {row['name']!r}, found {disk_name!r}"
                )

        prepared: list[tuple[int, str, str, list[str]]] = []
        for version, name, path in migrations:
            raw_bytes = path.read_bytes()
            checksum = hashlib.sha256(raw_bytes).hexdigest()
            if version in applied:
                expected = applied[version]["checksum"]
                if expected != checksum:
                    raise MigrationError(
                        f"checksum mismatch for migration {version} ({name}): "
                        f"expected {expected}, got {checksum}"
                    )
                continue
            try:
                sql_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise MigrationError(
                    f"migration {version} ({name}) is not valid UTF-8: {exc}"
                ) from exc
            statements = _split_sql_statements(sql_text)
            _validate_migration_statements(version, name, statements)
            prepared.append((version, name, checksum, statements))

        applied_now: list[int] = []
        for version, name, checksum, statements in prepared:
            applied_at = datetime.now(timezone.utc).isoformat()
            try:
                with transaction(conn):
                    already = conn.execute(
                        "SELECT 1 FROM schema_migrations WHERE version = ?",
                        (version,),
                    ).fetchone()
                    if already is not None:
                        continue
                    for stmt in statements:
                        conn.execute(stmt)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum, applied_at) "
                        "VALUES (?, ?, ?, ?)",
                        (version, name, checksum, applied_at),
                    )
            except sqlite3.Error as exc:
                raise MigrationError(f"migration {version} ({name}) failed: {exc}") from exc
            applied_now.append(version)

        return applied_now
