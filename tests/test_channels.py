"""Tests for per-channel allowlist gating, bot enforcement, and catalog publishing."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

import aibot.bot.client as client_mod
from aibot.bot import heartbeat as heartbeat_mod
from aibot.bot.channels import publish_guild_channels
from aibot.bot.client import AIBot
from aibot.bot.heartbeat import heartbeat_loop
from aibot.core.channels import channel_allowed
from aibot.core.config import Config
from aibot.core.db import connect, transaction
from aibot.core.logging import configure_logging
from aibot.core.migrate import current_version, default_migrations_dir, latest_migration_version, migrate


class _FakeResponse:
    def __init__(self, *, done: bool = False, fail: bool = False) -> None:
        self._done = done
        self._fail = fail
        self.calls: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return self._done

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.calls.append((content, ephemeral))
        if self._fail:
            raise RuntimeError("response send failed")
        self._done = True


class _FakeFollowup:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        self.calls.append((content, ephemeral))


class _FakeCategory:
    def __init__(
        self,
        cat_id: int,
        name: str,
        *,
        viewable: bool = True,
        position: int | None = None,
    ) -> None:
        self.id = cat_id
        self.name = name
        self.type = "category"
        self.position = position
        self._viewable = viewable

    def permissions_for(self, _member: Any) -> SimpleNamespace:
        return SimpleNamespace(view_channel=self._viewable)


class _FakeGuildChannel:
    def __init__(
        self,
        channel_id: int,
        name: str,
        kind: Any = "text",
        *,
        category: _FakeCategory | None = None,
        viewable: bool = True,
        position: int | None = None,
    ) -> None:
        self.id = channel_id
        self.name = name
        self.type = kind
        self.category = category
        self.position = position
        self._viewable = viewable

    def permissions_for(self, _member: Any) -> SimpleNamespace:
        return SimpleNamespace(view_channel=self._viewable)


class _FakeGuild:
    def __init__(
        self,
        guild_id: int,
        channels: list[Any],
        *,
        me: Any = _FakeCategory,
        unavailable: bool = False,
    ) -> None:
        self.id = guild_id
        self.channels = channels
        self.me = SimpleNamespace(id=999) if me is _FakeCategory else me
        self.unavailable = unavailable


def _make_interaction(
    *,
    guild_id: int | None,
    channel_id: int | None,
    parent_id: int | None = None,
    response_fail: bool = False,
    command_name: str = "ping",
) -> SimpleNamespace:
    if channel_id is None:
        channel = None
    elif parent_id is not None:
        channel = SimpleNamespace(id=channel_id, parent_id=parent_id)
    else:
        channel = SimpleNamespace(id=channel_id)
    return SimpleNamespace(
        guild_id=guild_id,
        guild=None if guild_id is None else SimpleNamespace(id=guild_id),
        channel_id=channel_id,
        channel=channel,
        data={"name": command_name, "type": 1},
        type=None,
        command_failed=False,
        response=_FakeResponse(fail=response_fail),
        followup=_FakeFollowup(),
    )


class TestChannelAllowlistDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:", isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()

    def _allow(self, guild_id: str, channel_id: str) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES (?, ?, '2026-12-06T00:00:00+00:00', 'panel')",
                (guild_id, channel_id),
            )

    def test_channel_allowlist_empty_denies(self) -> None:
        count = self.conn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0]
        self.assertEqual(count, 0)
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=200)
        )

    def test_channel_allowlist_listed_allows(self) -> None:
        self._allow("100", "200")
        self.assertTrue(
            channel_allowed(self.conn, guild_id=100, channel_id=200)
        )
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=201)
        )

    def test_channel_allowlist_thread_inherits_parent(self) -> None:
        # Thread denied before parent is listed.
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=300, parent_id=200)
        )
        # Listing the parent allows the thread while still denying the thread id alone.
        self._allow("100", "200")
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=300)
        )
        self.assertTrue(
            channel_allowed(self.conn, guild_id=100, channel_id=300, parent_id=200)
        )

    def test_channel_allowlist_foreign_guild_denies(self) -> None:
        self._allow("999", "200")
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=200)
        )
        self.assertFalse(
            channel_allowed(self.conn, guild_id=100, channel_id=300, parent_id=200)
        )

    def test_channel_allowlist_db_error_denies(self) -> None:
        empty_conn = sqlite3.connect(":memory:", isolation_level=None)
        empty_conn.row_factory = sqlite3.Row
        try:
            with self.assertLogs("aibot.core.channels", level="WARNING") as cm:
                allowed = channel_allowed(empty_conn, guild_id=100, channel_id=200)
            self.assertFalse(allowed)
            self.assertEqual(len(cm.records), 1)
            self.assertIn("no such table", cm.records[0].getMessage())
        finally:
            empty_conn.close()

    def test_channel_allowlist_missing_ids_denies_with_warning(self) -> None:
        self._allow("100", "200")
        with self.assertLogs("aibot.core.channels", level="WARNING") as cm:
            self.assertFalse(channel_allowed(self.conn, guild_id=None, channel_id=200))
            self.assertFalse(channel_allowed(self.conn, guild_id=100, channel_id=None))
        self.assertEqual(len(cm.records), 2)


class TestBotChannelEnforcementAndCatalog(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "channels.db"
        self.conn = connect(self.db_path)
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def _make_bot(self, *, guild_id: int = 123456, conn: Any = None) -> AIBot:
        cfg = Config(
            env="test",
            db_path=self.db_path,
            guild_id=guild_id,
            discord_token=None,
            log_level="INFO",
        )
        active_conn = self.conn if conn is None else conn
        if client_mod.discord is not None:
            return AIBot(cfg, active_conn, manifests=())
        bot = object.__new__(AIBot)
        bot.config = cfg
        bot.conn = active_conn
        return bot

    async def test_blocked_slash_is_ephemeral_and_not_invoked(self) -> None:
        bot = self._make_bot(guild_id=123456)
        invoked = False

        async def _cmd_callback(interaction: Any) -> None:
            nonlocal invoked
            invoked = True
            _ = interaction

        interaction = _make_interaction(guild_id=123456, channel_id=777001, command_name="ping")

        if client_mod.discord is not None and client_mod.app_commands is not None:
            cmd = client_mod.app_commands.Command(
                name="ping",
                description="Ping test command",
                callback=_cmd_callback,
            )
            bot.tree.add_command(cmd)
            interaction.type = client_mod.discord.InteractionType.application_command
            with self.assertLogs("aibot.bot.client", level="WARNING"):
                await bot.tree._call(interaction)
            self.assertTrue(interaction.command_failed)
        else:
            with self.assertLogs("aibot.bot.client", level="WARNING"):
                if await bot.interaction_check(interaction):
                    await _cmd_callback(interaction)

        self.assertFalse(invoked)
        self.assertEqual(len(interaction.response.calls), 1)
        message, ephemeral = interaction.response.calls[0]
        self.assertTrue(ephemeral)
        self.assertIn("channel", message.lower())
        self.assertEqual(interaction.followup.calls, [])

    async def test_guild_check_runs_before_allowlist_read(self) -> None:
        queries: list[str] = []

        class _TrackingConn:
            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                queries.append(sql)
                raise AssertionError(f"unexpected DB query before guild check: {sql}")

        bot = self._make_bot(guild_id=123456, conn=_TrackingConn())
        foreign = _make_interaction(guild_id=999999, channel_id=777001)

        with self.assertLogs("aibot.bot.client", level="WARNING"):
            allowed = await bot.interaction_check(foreign)

        self.assertFalse(allowed)
        self.assertEqual(queries, [])
        self.assertEqual(len(foreign.response.calls), 1)
        self.assertTrue(foreign.response.calls[0][1])

    async def test_thread_interaction_allows_when_parent_allowed(self) -> None:
        bot = self._make_bot(guild_id=123456)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('123456', '500', '2026-12-06T00:00:00+00:00', 'panel')"
            )

        allowed_thread = _make_interaction(guild_id=123456, channel_id=501, parent_id=500)
        self.assertTrue(await bot.interaction_check(allowed_thread))
        self.assertEqual(allowed_thread.response.calls, [])
        self.assertEqual(allowed_thread.followup.calls, [])

        denied_thread = _make_interaction(guild_id=123456, channel_id=601, parent_id=600)
        with self.assertLogs("aibot.bot.client", level="WARNING"):
            self.assertFalse(await bot.interaction_check(denied_thread))
        self.assertEqual(len(denied_thread.response.calls), 1)
        message, ephemeral = denied_thread.response.calls[0]
        self.assertTrue(ephemeral)
        self.assertTrue(message)
        self.assertEqual(denied_thread.followup.calls, [])

    async def test_catalog_publish_writes_only_changes(self) -> None:
        cat_general = _FakeCategory(10, "General", viewable=True, position=0)
        cat_hidden = _FakeCategory(20, "Staff", viewable=False, position=4)
        ch_text = _FakeGuildChannel(101, "general", "text", category=cat_general, position=0)
        ch_news = _FakeGuildChannel(102, "announcements", "news", category=cat_general, position=1)
        ch_voice = _FakeGuildChannel(103, "voice-chat", "voice", category=cat_general, position=None)
        ch_stage = _FakeGuildChannel(104, "town-hall", "stage_voice", category=None, position=2)
        ch_forum = _FakeGuildChannel(105, "help-forum", "forum", category=cat_hidden, position=0)
        ch_hidden = _FakeGuildChannel(106, "mod-only", "text", category=cat_hidden, viewable=False, position=1)
        ch_cat = _FakeCategory(10, "General", viewable=True, position=0)

        guild = _FakeGuild(
            123456,
            [ch_cat, ch_text, ch_news, ch_voice, ch_stage, ch_forum, ch_hidden],
        )
        bot = SimpleNamespace(
            guild_id=123456,
            get_guild=lambda gid: guild if gid == 123456 else None,
        )

        # First publish inserts all 5 visible publishable channels (omits category and hidden channel).
        with self.assertLogs("aibot.bot.channels", level="DEBUG") as cm:
            first = publish_guild_channels(self.conn, bot, now="2026-12-06T01:00:00+00:00")
        self.assertEqual(first, (5, 0))
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].levelno, logging.DEBUG)
        self.assertEqual(getattr(cm.records[0], "channel_id", None), "10")
        self.assertEqual(getattr(cm.records[0], "raw_type", None), "category")
        self.assertIn("10", cm.records[0].getMessage())
        self.assertIn("category", cm.records[0].getMessage())
        rows = {
            r["channel_id"]: dict(r)
            for r in self.conn.execute(
                "SELECT * FROM guild_channels WHERE guild_id = '123456'"
            ).fetchall()
        }
        self.assertEqual(set(rows.keys()), {"101", "102", "103", "104", "105"})
        self.assertEqual(rows["101"]["kind"], "text")
        self.assertEqual(rows["101"]["category_name"], "General")
        self.assertEqual(rows["101"]["position"], 0)
        self.assertEqual(rows["101"]["category_position"], 0)
        self.assertEqual(rows["102"]["kind"], "announcement")
        self.assertEqual(rows["102"]["position"], 1)
        self.assertEqual(rows["102"]["category_position"], 0)
        self.assertEqual(rows["103"]["kind"], "voice")
        self.assertIsNone(rows["103"]["position"])
        self.assertEqual(rows["103"]["category_position"], 0)
        self.assertEqual(rows["104"]["kind"], "stage")
        self.assertEqual(rows["104"]["position"], 2)
        self.assertIsNone(rows["104"]["category_position"])
        self.assertEqual(rows["105"]["kind"], "forum")
        self.assertEqual(rows["105"]["position"], 0)
        # Visible child of a hidden category omits category label and position.
        self.assertIsNone(rows["105"]["category_id"])
        self.assertIsNone(rows["105"]["category_name"])
        self.assertIsNone(rows["105"]["category_position"])

        # Second publish of unchanged snapshot performs zero SQLite writes.
        changes_before = self.conn.total_changes
        traced_sql: list[str] = []
        self.conn.set_trace_callback(traced_sql.append)
        try:
            with self.assertNoLogs("aibot.bot.channels", level="INFO"):
                second = publish_guild_channels(self.conn, bot, now="2026-12-06T02:00:00+00:00")
        finally:
            self.conn.set_trace_callback(None)
        self.assertEqual(second, (0, 0))
        self.assertEqual(self.conn.total_changes, changes_before)
        self.assertFalse(
            any(
                stmt.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "BEGIN"))
                for stmt in traced_sql
            ),
            msg=f"unexpected write SQL on unchanged snapshot: {traced_sql}",
        )

        # Rename updates only the renamed channel.
        ch_text.name = "lobby"
        changes_before_rename = self.conn.total_changes
        third = publish_guild_channels(self.conn, bot, now="2026-12-06T03:00:00+00:00")
        self.assertEqual(third, (1, 0))
        self.assertEqual(self.conn.total_changes, changes_before_rename + 1)
        renamed = self.conn.execute(
            "SELECT name, updated_at FROM guild_channels WHERE guild_id = '123456' AND channel_id = '101'"
        ).fetchone()
        self.assertEqual(renamed["name"], "lobby")
        self.assertEqual(renamed["updated_at"], "2026-12-06T03:00:00+00:00")
        untouched = self.conn.execute(
            "SELECT updated_at FROM guild_channels WHERE guild_id = '123456' AND channel_id = '102'"
        ).fetchone()
        self.assertEqual(untouched["updated_at"], "2026-12-06T01:00:00+00:00")

        # Channel-position-only change updates only that channel.
        ch_news.position = 5
        changes_before_ch_pos = self.conn.total_changes
        ch_pos_res = publish_guild_channels(self.conn, bot, now="2026-12-06T03:10:00+00:00")
        self.assertEqual(ch_pos_res, (1, 0))
        self.assertEqual(self.conn.total_changes, changes_before_ch_pos + 1)
        moved_ch = self.conn.execute(
            "SELECT position, category_position, updated_at "
            "FROM guild_channels WHERE guild_id = '123456' AND channel_id = '102'"
        ).fetchone()
        self.assertEqual(moved_ch["position"], 5)
        self.assertEqual(moved_ch["category_position"], 0)
        self.assertEqual(moved_ch["updated_at"], "2026-12-06T03:10:00+00:00")
        unchanged_ch = self.conn.execute(
            "SELECT updated_at FROM guild_channels WHERE guild_id = '123456' AND channel_id = '101'"
        ).fetchone()
        self.assertEqual(unchanged_ch["updated_at"], "2026-12-06T03:00:00+00:00")

        # Category-position-only change updates all visible children in that category.
        cat_general.position = 3
        changes_before_cat_pos = self.conn.total_changes
        cat_pos_res = publish_guild_channels(self.conn, bot, now="2026-12-06T03:20:00+00:00")
        self.assertEqual(cat_pos_res, (3, 0))
        self.assertEqual(self.conn.total_changes, changes_before_cat_pos + 3)
        after_cat_rows = {
            r["channel_id"]: dict(r)
            for r in self.conn.execute(
                "SELECT channel_id, position, category_position, updated_at "
                "FROM guild_channels WHERE guild_id = '123456'"
            ).fetchall()
        }
        for cid in ("101", "102", "103"):
            self.assertEqual(after_cat_rows[cid]["category_position"], 3)
            self.assertEqual(after_cat_rows[cid]["updated_at"], "2026-12-06T03:20:00+00:00")
        for cid in ("104", "105"):
            self.assertIsNone(after_cat_rows[cid]["category_position"])
            self.assertEqual(after_cat_rows[cid]["updated_at"], "2026-12-06T01:00:00+00:00")

        # Identical republish after position changes performs zero writes and preserves timestamps.
        changes_before_repub = self.conn.total_changes
        repub_res = publish_guild_channels(self.conn, bot, now="2026-12-06T03:30:00+00:00")
        self.assertEqual(repub_res, (0, 0))
        self.assertEqual(self.conn.total_changes, changes_before_repub)
        timestamps_after_repub = {
            r["channel_id"]: r["updated_at"]
            for r in self.conn.execute(
                "SELECT channel_id, updated_at FROM guild_channels WHERE guild_id = '123456'"
            ).fetchall()
        }
        self.assertEqual(
            timestamps_after_repub,
            {
                "101": "2026-12-06T03:20:00+00:00",
                "102": "2026-12-06T03:20:00+00:00",
                "103": "2026-12-06T03:20:00+00:00",
                "104": "2026-12-06T01:00:00+00:00",
                "105": "2026-12-06T01:00:00+00:00",
            },
        )

        # Deleting a channel prunes it from guild_channels.
        guild.channels = [ch_cat, ch_text, ch_news, ch_voice, ch_forum]
        fourth = publish_guild_channels(self.conn, bot, now="2026-12-06T04:00:00+00:00")
        self.assertEqual(fourth, (0, 1))
        remaining_ids = {
            r["channel_id"]
            for r in self.conn.execute(
                "SELECT channel_id FROM guild_channels WHERE guild_id = '123456'"
            ).fetchall()
        }
        self.assertEqual(remaining_ids, {"101", "102", "103", "105"})

        # Missing/unavailable guild or missing bot member skips and keeps previous snapshot.
        guild.unavailable = True
        self.assertIsNone(publish_guild_channels(self.conn, bot))
        guild.unavailable = False
        guild.me = None
        self.assertIsNone(publish_guild_channels(self.conn, bot))
        still_ids = {
            r["channel_id"]
            for r in self.conn.execute(
                "SELECT channel_id FROM guild_channels WHERE guild_id = '123456'"
            ).fetchall()
        }
        self.assertEqual(still_ids, {"101", "102", "103", "105"})

    async def test_catalog_publish_failure_does_not_stop_heartbeat(self) -> None:
        bot = SimpleNamespace(
            guild_id=123456,
            started_at="2026-12-06T00:00:00+00:00",
            is_ready=lambda: True,
            is_closed=lambda: False,
        )
        stop = asyncio.Event()
        publish_calls = 0

        def _exploding_publish(_conn: Any, _bot: Any) -> None:
            nonlocal publish_calls
            publish_calls += 1
            raise RuntimeError("catalog publish boom")

        with (
            mock.patch.object(
                heartbeat_mod,
                "publish_guild_channels",
                side_effect=_exploding_publish,
            ),
            self.assertLogs("aibot.bot.heartbeat", level="ERROR") as cm,
        ):
            task = asyncio.create_task(
                heartbeat_loop(self.conn, bot, interval=0.02, stop=stop)
            )
            await asyncio.sleep(0.05)
            first_row = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
            self.assertIsNotNone(first_row)
            self.assertEqual(first_row["gateway_connected"], 1)
            self.assertIsNotNone(first_row["last_beat_at"])
            first_beat = first_row["last_beat_at"]

            await asyncio.sleep(0.05)
            second_row = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
            stop.set()
            await asyncio.wait_for(task, timeout=1.0)

        self.assertGreaterEqual(publish_calls, 2)
        self.assertGreaterEqual(len(cm.records), 2)
        self.assertIsNotNone(second_row["last_beat_at"])
        self.assertGreater(second_row["last_beat_at"], first_beat)

    async def test_on_ready_publishes_catalog_once(self) -> None:
        bot = self._make_bot(guild_id=123456)
        guild = _FakeGuild(123456, [_FakeGuildChannel(501, "general", "text")])
        with mock.patch.object(bot, "get_guild", return_value=guild, create=True):
            changes_before_first = self.conn.total_changes
            await bot.on_ready()
            first_writes = self.conn.total_changes - changes_before_first

            changes_before_second = self.conn.total_changes
            traced_sql: list[str] = []
            self.conn.set_trace_callback(traced_sql.append)
            try:
                await bot.on_ready()
            finally:
                self.conn.set_trace_callback(None)
            second_writes = self.conn.total_changes - changes_before_second

        self.assertEqual(first_writes, 1)
        self.assertEqual(second_writes, 0)
        self.assertFalse(
            any(
                stmt.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "BEGIN"))
                for stmt in traced_sql
            ),
            msg=f"unexpected write SQL on second on_ready: {traced_sql}",
        )

        row = self.conn.execute(
            "SELECT channel_id, name, kind FROM guild_channels WHERE guild_id = '123456'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["channel_id"], "501")
        self.assertEqual(row["name"], "general")
        self.assertEqual(row["kind"], "text")

    async def test_upgrade_from_004_preserves_data_and_creates_empty_channel_tables(self) -> None:
        upgrade_db = Path(self._tmpdir.name) / "upgrade.db"
        mig_004_dir = Path(self._tmpdir.name) / "mig_004"
        mig_004_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_004_dir / name)

        uconn = connect(upgrade_db)
        try:
            self.assertEqual(migrate(uconn, mig_004_dir), [1, 2, 3, 4])
            with transaction(uconn):
                uconn.execute(
                    "INSERT INTO config (key, value_json) VALUES ('test_key', '\"kept\"')"
                )
            latest = latest_migration_version()
            self.assertEqual(migrate(uconn), list(range(5, latest + 1)))
            self.assertEqual(current_version(uconn), latest)
            kept = uconn.execute("SELECT value_json FROM config WHERE key = 'test_key'").fetchone()
            self.assertEqual(kept["value_json"], '"kept"')
            self.assertEqual(
                uconn.execute("SELECT COUNT(*) FROM guild_channels").fetchone()[0], 0
            )
            self.assertEqual(
                uconn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0], 0
            )
        finally:
            uconn.close()


if __name__ == "__main__":
    unittest.main()
