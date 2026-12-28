"""Tests for migration 002 (bot_status), heartbeat loop, and docker healthcheck."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from aibot import __version__
from aibot.bot import heartbeat as heartbeat_mod
from aibot.bot.heartbeat import heartbeat_loop, write_heartbeat
from aibot.core.db import connect, transaction
from aibot.core.migrate import current_version, migrate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_healthcheck_script() -> str:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for line in compose_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('"import datetime, os, sqlite3, sys;'):
            return json.loads(stripped)
    raise AssertionError("healthcheck command not found in docker-compose.yml")


def _make_fake_bot(
    *,
    guild_id: int = 123456,
    started_at: str = "2026-12-06T00:00:00+00:00",
    ready: bool = True,
    closed: bool = False,
) -> SimpleNamespace:
    state = {"ready": ready, "closed": closed}
    bot = SimpleNamespace(
        guild_id=guild_id,
        started_at=started_at,
        state=state,
        is_ready=lambda: state["ready"],
        is_closed=lambda: state["closed"],
    )
    return bot


class TestMigration002AndHeartbeat(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmpdir.name) / "heartbeat.db")
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_migration_002_applies_idempotently_and_enforces_single_row(self) -> None:
        self.assertGreaterEqual(current_version(self.conn), 2)
        self.assertEqual(migrate(self.conn), [])

        columns = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(bot_status)").fetchall()
        }
        self.assertEqual(
            columns,
            {
                "id",
                "started_at",
                "last_beat_at",
                "guild_id",
                "command_count",
                "version",
                "gateway_connected",
                "last_reconcile_at",
                "reaction_roles_catalog_updated_at",
                "reaction_roles_catalog_ready",
                "members_intent_status",
                "bot_user_id",
                "bot_username",
                "bot_global_name",
            },
        )

        with self.assertRaises(sqlite3.IntegrityError):
            with transaction(self.conn):
                self.conn.execute(
                    "INSERT INTO bot_status (id, started_at, version) "
                    "VALUES (2, '2026-01-01T00:00:00+00:00', '2.0.0')"
                )

    def test_heartbeat_stores_bot_identity_and_keeps_it_when_missing(self) -> None:
        bot = _make_fake_bot(ready=True, closed=False)
        bot.user = SimpleNamespace(id=987654321, name="arky_bot", global_name="Arky")
        write_heartbeat(
            self.conn,
            bot,
            started_at=bot.started_at,
            now="2026-12-06T00:01:00+00:00",
        )
        row = self.conn.execute(
            "SELECT bot_user_id, bot_username, bot_global_name FROM bot_status WHERE id = 1"
        ).fetchone()
        self.assertEqual(
            (row["bot_user_id"], row["bot_username"], row["bot_global_name"]),
            ("987654321", "arky_bot", "Arky"),
        )

        # A later write without a user object preserves the stored identity.
        bare_bot = _make_fake_bot(ready=True, closed=False)
        write_heartbeat(
            self.conn,
            bare_bot,
            started_at=bare_bot.started_at,
            now="2026-12-06T00:02:00+00:00",
        )
        row2 = self.conn.execute(
            "SELECT bot_user_id, bot_username, bot_global_name FROM bot_status WHERE id = 1"
        ).fetchone()
        self.assertEqual(
            (row2["bot_user_id"], row2["bot_username"], row2["bot_global_name"]),
            ("987654321", "arky_bot", "Arky"),
        )

        # A new identity replaces the stored one as a unit, including a cleared global name.
        other_bot = _make_fake_bot(ready=True, closed=False)
        other_bot.user = SimpleNamespace(id=555, name="other_bot", global_name=None)
        write_heartbeat(
            self.conn,
            other_bot,
            started_at=other_bot.started_at,
            now="2026-12-06T00:03:00+00:00",
        )
        row3 = self.conn.execute(
            "SELECT bot_user_id, bot_username, bot_global_name FROM bot_status WHERE id = 1"
        ).fetchone()
        self.assertEqual(
            (row3["bot_user_id"], row3["bot_username"], row3["bot_global_name"]),
            ("555", "other_bot", None),
        )

        # Disconnected writes without a user object keep the stored identity.
        offline_bot = _make_fake_bot(ready=False, closed=False)
        write_heartbeat(
            self.conn,
            offline_bot,
            started_at=offline_bot.started_at,
            now="2026-12-06T00:04:00+00:00",
        )
        row4 = self.conn.execute(
            "SELECT bot_user_id, bot_username, bot_global_name FROM bot_status WHERE id = 1"
        ).fetchone()
        self.assertEqual(
            (row4["bot_user_id"], row4["bot_username"], row4["bot_global_name"]),
            ("555", "other_bot", None),
        )

    def test_heartbeat_upsert_preserves_reconcile_columns_and_never_inserts_second(self) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected, last_reconcile_at) "
                "VALUES (1, '2026-12-06T00:00:00+00:00', NULL, '123456', 4, '2.0.0', 0, '2026-12-06T00:00:10+00:00')"
            )

        bot = _make_fake_bot(ready=True, closed=False)

        written = write_heartbeat(
            self.conn,
            bot,
            started_at=bot.started_at,
            now="2026-12-06T00:01:00+00:00",
        )
        self.assertTrue(written)
        rows = self.conn.execute("SELECT * FROM bot_status").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], 1)
        self.assertEqual(rows[0]["started_at"], "2026-12-06T00:00:00+00:00")
        self.assertEqual(rows[0]["last_beat_at"], "2026-12-06T00:01:00+00:00")
        self.assertEqual(rows[0]["guild_id"], "123456")
        self.assertEqual(rows[0]["version"], __version__)
        self.assertEqual(rows[0]["gateway_connected"], 1)
        # Heartbeat must never overwrite reconcile-owned columns.
        self.assertEqual(rows[0]["command_count"], 4)
        self.assertEqual(rows[0]["last_reconcile_at"], "2026-12-06T00:00:10+00:00")

        # When closed or not ready, gateway_connected flips to 0 without advancing last_beat_at.
        bot.state["closed"] = True
        written2 = write_heartbeat(
            self.conn,
            bot,
            started_at=bot.started_at,
            now="2026-12-06T00:02:00+00:00",
        )
        self.assertFalse(written2)
        rows2 = self.conn.execute("SELECT * FROM bot_status").fetchall()
        self.assertEqual(len(rows2), 1)
        self.assertEqual(rows2[0]["last_beat_at"], "2026-12-06T00:01:00+00:00")
        self.assertEqual(rows2[0]["gateway_connected"], 0)
        self.assertEqual(rows2[0]["command_count"], 4)
        self.assertEqual(rows2[0]["last_reconcile_at"], "2026-12-06T00:00:10+00:00")

    async def test_heartbeat_loop_readiness_gating_writes_disconnected_once(self) -> None:
        bot = _make_fake_bot(ready=False, closed=False)
        stop = asyncio.Event()
        recorded: list[bool | None] = []
        orig_write = heartbeat_mod.write_heartbeat

        def _spy(*args, **kwargs):
            recorded.append(kwargs.get("gateway_connected"))
            return orig_write(*args, **kwargs)

        with mock.patch.object(heartbeat_mod, "write_heartbeat", side_effect=_spy):
            task = asyncio.create_task(
                heartbeat_loop(self.conn, bot, interval=0.02, stop=stop)
            )
            await asyncio.sleep(0.08)

            # Across several ticks while not ready, disconnected is written only once.
            self.assertEqual(recorded, [False])
            row = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
            self.assertEqual(row["gateway_connected"], 0)
            self.assertIsNone(row["last_beat_at"])

            # Once ready, heartbeat writes last_beat_at and gateway_connected=1.
            bot.state["ready"] = True
            await asyncio.sleep(0.05)
            row_ready = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
            self.assertEqual(row_ready["gateway_connected"], 1)
            self.assertIsNotNone(row_ready["last_beat_at"])
            beat_before_disconnect = row_ready["last_beat_at"]

            # When closed/not ready again, writes gateway_connected=0 once without changing last_beat_at.
            bot.state["ready"] = False
            await asyncio.sleep(0.08)
            stop.set()
            await asyncio.wait_for(task, timeout=1.0)

        # Exactly one False write after the True writes (no redundant shutdown write).
        self.assertEqual(recorded[-1], False)
        self.assertEqual(recorded.count(False), 2)
        row_final = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
        self.assertEqual(row_final["gateway_connected"], 0)
        self.assertEqual(row_final["last_beat_at"], beat_before_disconnect)

    async def test_heartbeat_loop_stops_cleanly_writes_zero_on_shutdown_and_cancels(self) -> None:
        bot = _make_fake_bot(ready=True, closed=False)
        stop = asyncio.Event()
        task = asyncio.create_task(heartbeat_loop(self.conn, bot, interval=60.0, stop=stop))
        await asyncio.sleep(0.05)

        row_live = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
        self.assertIsNotNone(row_live)
        self.assertIsNotNone(row_live["last_beat_at"])
        self.assertEqual(row_live["gateway_connected"], 1)

        stop.set()
        await asyncio.wait_for(task, timeout=1.0)

        row_after_stop = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
        self.assertEqual(row_after_stop["gateway_connected"], 0)
        self.assertEqual(row_after_stop["last_beat_at"], row_live["last_beat_at"])

        cancel_task = asyncio.create_task(heartbeat_loop(self.conn, bot, interval=60.0))
        await asyncio.sleep(0.05)
        self.assertEqual(
            self.conn.execute("SELECT gateway_connected FROM bot_status WHERE id = 1").fetchone()[0],
            1,
        )
        cancel_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancel_task
        self.assertEqual(
            self.conn.execute("SELECT gateway_connected FROM bot_status WHERE id = 1").fetchone()[0],
            0,
        )


class TestDockerHealthcheck(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "health.db"
        self.script = _extract_healthcheck_script()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _run_healthcheck(self) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["AIBOT_DB_PATH"] = str(self.db_path)
        return subprocess.run(
            [sys.executable, "-c", self.script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_healthcheck_fresh_beat_exits_zero(self) -> None:
        conn = connect(self.db_path)
        try:
            migrate(conn)
            now = datetime.now(timezone.utc).isoformat()
            with transaction(conn):
                conn.execute(
                    "INSERT INTO bot_status (id, started_at, last_beat_at, version, gateway_connected) "
                    "VALUES (1, ?, ?, '2.0.0', 1)",
                    (now, now),
                )
        finally:
            conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_healthcheck_stale_beat_exits_one(self) -> None:
        conn = connect(self.db_path)
        try:
            migrate(conn)
            stale = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
            with transaction(conn):
                conn.execute(
                    "INSERT INTO bot_status (id, started_at, last_beat_at, version, gateway_connected) "
                    "VALUES (1, ?, ?, '2.0.0', 1)",
                    (stale, stale),
                )
        finally:
            conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 1)

    def test_healthcheck_missing_table_exits_one(self) -> None:
        conn = connect(self.db_path)
        conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 1)

    def test_healthcheck_missing_row_exits_one(self) -> None:
        conn = connect(self.db_path)
        try:
            migrate(conn)
        finally:
            conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 1)

    def test_healthcheck_null_last_beat_at_exits_one(self) -> None:
        conn = connect(self.db_path)
        try:
            migrate(conn)
            now = datetime.now(timezone.utc).isoformat()
            with transaction(conn):
                conn.execute(
                    "INSERT INTO bot_status (id, started_at, last_beat_at, version, gateway_connected) "
                    "VALUES (1, ?, NULL, '2.0.0', 0)",
                    (now,),
                )
        finally:
            conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 1)

    def test_healthcheck_naive_timestamp_exits_one(self) -> None:
        conn = connect(self.db_path)
        try:
            migrate(conn)
            naive = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
            with transaction(conn):
                conn.execute(
                    "INSERT INTO bot_status (id, started_at, last_beat_at, version, gateway_connected) "
                    "VALUES (1, ?, ?, '2.0.0', 1)",
                    (naive, naive),
                )
        finally:
            conn.close()

        result = self._run_healthcheck()
        self.assertEqual(result.returncode, 1)


if __name__ == "__main__":
    unittest.main()
