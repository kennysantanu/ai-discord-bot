"""Tests for startup purge of global application commands in aibot.bot.client."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

import aibot.bot.client as client_mod
from aibot.bot.client import (
    GLOBAL_PURGE_ACTION_FAILED,
    GLOBAL_PURGE_ACTION_PURGED,
    GLOBAL_PURGE_ACTION_SKIPPED,
    AIBot,
    purge_global_commands,
)
from aibot.core.config import Config
from aibot.core.registry import Capabilities, FeatureManifest


def _make_remote_command(cmd_id: str, name: str, app_id: int = 999000) -> dict[str, Any]:
    return {
        "id": cmd_id,
        "application_id": str(app_id),
        "version": cmd_id,
        "type": 1,
        "name": name,
        "description": f"stale {name}",
    }


class _FakeDiscordHTTP:
    """In-memory fake for the Discord HTTP application command endpoints."""

    def __init__(
        self,
        *,
        remote_globals: list[dict[str, Any]] | None = None,
        read_error: Exception | None = None,
        write_error: Exception | None = None,
        write_response: list[dict[str, Any]] | None = None,
        read_delay: float = 0.0,
        write_delay: float = 0.0,
        on_read_started: asyncio.Event | None = None,
        on_write_started: asyncio.Event | None = None,
    ) -> None:
        self.remote_globals: list[dict[str, Any]] = list(remote_globals or [])
        self.remote_guild: dict[int, list[dict[str, Any]]] = {}
        self.read_error = read_error
        self.write_error = write_error
        self.write_response = write_response
        self.read_delay = read_delay
        self.write_delay = write_delay
        self.on_read_started = on_read_started
        self.on_write_started = on_write_started
        self.requests: list[tuple[Any, ...]] = []

    async def get_global_commands(self, application_id: int) -> list[dict[str, Any]]:
        self.requests.append(("get_global_commands", application_id))
        if self.on_read_started is not None:
            self.on_read_started.set()
        if self.read_delay > 0:
            await asyncio.sleep(self.read_delay)
        if self.read_error is not None:
            raise self.read_error
        return [dict(item) for item in self.remote_globals]

    async def bulk_upsert_global_commands(
        self,
        application_id: int,
        payload: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        copied = [dict(item) for item in payload]
        self.requests.append(("bulk_upsert_global_commands", application_id, copied))
        if self.on_write_started is not None:
            self.on_write_started.set()
        if self.write_delay > 0:
            await asyncio.sleep(self.write_delay)
        if self.write_error is not None:
            raise self.write_error
        if self.write_response is not None:
            return [dict(item) for item in self.write_response]
        self.remote_globals = copied
        return [dict(item) for item in self.remote_globals]

    async def bulk_upsert_guild_commands(
        self,
        application_id: int,
        guild_id: int,
        payload: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        copied = [dict(item) for item in payload]
        self.requests.append(("bulk_upsert_guild_commands", application_id, guild_id, copied))
        self.remote_guild[guild_id] = copied
        return [
            _make_remote_command(str(idx), item["name"], app_id=application_id)
            for idx, item in enumerate(copied, start=1)
        ]


class _FakeLocalCommand:
    def __init__(self, name: str, description: str = "test command") -> None:
        self.name = name
        self.description = description

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "type": 1}


class _FakeGuildCommandTree:
    """Minimal command-tree stub for guild sync when host tests run without discord.py."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self._http = client.http
        self._state = client._connection
        self._state._command_tree = self
        self._global_commands: dict[str, _FakeLocalCommand] = {}
        self._guild_commands: dict[int, dict[str, _FakeLocalCommand]] = {}

    def add_command(self, command: _FakeLocalCommand) -> None:
        self._global_commands[command.name] = command

    def get_commands(self, *, guild: Any = None) -> list[_FakeLocalCommand]:
        if guild is None:
            return list(self._global_commands.values())
        return list(self._guild_commands.get(guild.id, {}).values())

    def clear_commands(self, *, guild: Any = None) -> None:
        if guild is None:
            self._global_commands.clear()
        else:
            self._guild_commands.pop(guild.id, None)

    def copy_global_to(self, *, guild: Any) -> None:
        self._guild_commands[guild.id] = dict(self._global_commands)

    async def sync(self, *, guild: Any = None) -> list[SimpleNamespace]:
        if guild is None:
            raise AssertionError("unexpected global CommandTree.sync call")
        cmds = self.get_commands(guild=guild)
        payload = [cmd.to_dict() for cmd in cmds]
        data = await self._http.bulk_upsert_guild_commands(
            self.client.application_id,
            guild.id,
            payload=payload,
        )
        return [SimpleNamespace(id=int(d["id"]), name=d["name"]) for d in data]


def _register_local_command(bot: Any, name: str) -> None:
    if client_mod.app_commands is not None and hasattr(client_mod.app_commands, "Command"):

        async def _callback(interaction: Any) -> None:
            _ = interaction

        cmd = client_mod.app_commands.Command(
            name=name,
            description=f"{name} command",
            callback=_callback,
        )
        bot.tree.add_command(cmd)
    else:
        bot.tree.add_command(_FakeLocalCommand(name))


def _make_startup_bot(
    conn: sqlite3.Connection,
    manifests: tuple[FeatureManifest, ...],
    http: _FakeDiscordHTTP,
    *,
    guild_id: int = 777,
    application_id: int = 999000,
    preloaded_commands: tuple[str, ...] = (),
) -> AIBot:
    config = Config(
        env="test",
        db_path=Path(":memory:"),
        guild_id=guild_id,
        discord_token=None,
        log_level="INFO",
    )
    caps = Capabilities(
        has_llm=False,
        intents=frozenset({"guilds"}),
        available_extensions=frozenset(
            m.extension for m in manifests if m.extension is not None
        ),
    )
    by_ext = {m.extension: m for m in manifests if m.extension is not None}

    if client_mod.discord is not None:

        class _TestAIBot(AIBot):
            def __init__(self) -> None:
                super().__init__(config, conn, manifests)
                self._test_extensions: dict[str, object] = {}

            @property
            def extensions(self) -> dict[str, object]:
                return self._test_extensions

            async def load_extension(self, name: str, *, package: str | None = None) -> None:
                _ = package
                self._test_extensions[name] = object()
                self.loaded_extensions.add(name)
                manifest = by_ext.get(name)
                if manifest is not None:
                    for cmd_name in manifest.commands:
                        _register_local_command(self, cmd_name)

        bot: AIBot = _TestAIBot()
        bot.capabilities = caps
        bot._connection.application_id = application_id
        bot.http.get_global_commands = http.get_global_commands  # type: ignore[method-assign]
        bot.http.bulk_upsert_global_commands = http.bulk_upsert_global_commands  # type: ignore[method-assign]
        bot.http.bulk_upsert_guild_commands = http.bulk_upsert_guild_commands  # type: ignore[method-assign]
    else:
        bot = object.__new__(AIBot)
        bot.config = config
        bot.conn = conn
        bot.manifests = manifests
        bot.manifest_by_key = {m.key: m for m in manifests}
        bot.loaded_extensions = set()
        bot.extensions = {}  # type: ignore[attr-defined]
        bot.started_at = datetime.now(timezone.utc).isoformat()
        bot.setup_complete = asyncio.Event()
        bot.capabilities = caps
        bot.application_id = application_id  # type: ignore[attr-defined]
        bot.http = http  # type: ignore[attr-defined]
        bot._connection = SimpleNamespace(_command_tree=None, _translator=None)  # type: ignore[attr-defined]
        bot.tree = _FakeGuildCommandTree(bot)  # type: ignore[attr-defined]

        async def _load_ext(name: str, *, package: str | None = None) -> None:
            _ = package
            bot.extensions[name] = object()  # type: ignore[attr-defined]
            bot.loaded_extensions.add(name)
            manifest = by_ext.get(name)
            if manifest is not None:
                for cmd_name in manifest.commands:
                    _register_local_command(bot, cmd_name)

        bot.load_extension = _load_ext  # type: ignore[method-assign]

    for cmd_name in preloaded_commands:
        _register_local_command(bot, cmd_name)

    return bot


class TestClientStartupGlobalPurge(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:", isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.manifests = (
            FeatureManifest(
                key="alpha",
                name="Alpha",
                description="Alpha feature",
                extension="modules.alpha.cog",
                commands=("alpha",),
                default_enabled=True,
            ),
        )

    def tearDown(self) -> None:
        self.conn.close()

    async def test_startup_purges_stale_globals_before_guild_sync(self) -> None:
        http = _FakeDiscordHTTP(
            remote_globals=[
                _make_remote_command("101", "stale_one"),
                _make_remote_command("102", "stale_two"),
            ]
        )
        bot = _make_startup_bot(
            self.conn,
            self.manifests,
            http,
            preloaded_commands=("preloaded",),
        )

        with self.assertLogs("aibot.bot.client", level="INFO") as cm:
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 3)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(http.requests[1], ("bulk_upsert_global_commands", 999000, []))
        self.assertEqual(http.requests[2][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual(
            [cmd["name"] for cmd in http.requests[2][3]],
            ["preloaded", "alpha"],
        )

        self.assertEqual(http.remote_globals, [])
        self.assertEqual(
            [cmd.name for cmd in bot.tree.get_commands(guild=None)],
            ["preloaded", "alpha"],
        )

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "INFO")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_PURGED)
        self.assertEqual(getattr(rec, "count", None), 2)
        self.assertEqual(rec.getMessage(), "global command purge action=purged count=2")

    async def test_startup_skips_overwrite_when_globals_are_empty(self) -> None:
        http = _FakeDiscordHTTP(remote_globals=[])
        bot = _make_startup_bot(self.conn, self.manifests, http)

        with self.assertLogs("aibot.bot.client", level="INFO") as cm:
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 2)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(
            [r for r in http.requests if r[0] == "bulk_upsert_global_commands"],
            [],
        )
        self.assertEqual(http.requests[1][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual([cmd["name"] for cmd in http.requests[1][3]], ["alpha"])

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "INFO")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_SKIPPED)
        self.assertEqual(getattr(rec, "count", None), 0)
        self.assertEqual(rec.getMessage(), "global command purge action=skipped count=0")

    async def test_startup_continues_when_global_read_fails(self) -> None:
        http = _FakeDiscordHTTP(
            remote_globals=[_make_remote_command("101", "stale_one")],
            read_error=RuntimeError("discord 503 global read"),
        )
        bot = _make_startup_bot(self.conn, self.manifests, http)

        with self.assertLogs("aibot.bot.client", level="WARNING") as cm:
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 2)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(
            [r for r in http.requests if r[0] == "bulk_upsert_global_commands"],
            [],
        )
        self.assertEqual(http.requests[1][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual([cmd["name"] for cmd in http.requests[1][3]], ["alpha"])

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "WARNING")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_FAILED)
        self.assertEqual(getattr(rec, "count", None), 0)
        self.assertEqual(
            rec.getMessage(),
            "global command purge action=failed count=0 reason=read_failed: RuntimeError: discord 503 global read",
        )

    async def test_startup_continues_when_global_overwrite_fails(self) -> None:
        http = _FakeDiscordHTTP(
            remote_globals=[_make_remote_command("101", "stale_one")],
            write_error=RuntimeError("discord 500 global write"),
        )
        bot = _make_startup_bot(self.conn, self.manifests, http)

        with self.assertLogs("aibot.bot.client", level="WARNING") as cm:
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 3)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(http.requests[1], ("bulk_upsert_global_commands", 999000, []))
        self.assertEqual(http.requests[2][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual([cmd["name"] for cmd in http.requests[2][3]], ["alpha"])

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "WARNING")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_FAILED)
        self.assertEqual(getattr(rec, "count", None), 0)
        self.assertEqual(
            rec.getMessage(),
            "global command purge action=failed count=0 reason=overwrite_failed: RuntimeError: discord 500 global write",
        )

    async def test_startup_continues_when_global_overwrite_returns_non_empty(self) -> None:
        remaining_entry = _make_remote_command("101", "stuck_cmd")
        http = _FakeDiscordHTTP(
            remote_globals=[remaining_entry],
            write_response=[remaining_entry],
        )
        bot = _make_startup_bot(self.conn, self.manifests, http)

        with self.assertLogs("aibot.bot.client", level="WARNING") as cm:
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 3)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(http.requests[1], ("bulk_upsert_global_commands", 999000, []))
        self.assertEqual(http.requests[2][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual([cmd["name"] for cmd in http.requests[2][3]], ["alpha"])

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "WARNING")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_FAILED)
        self.assertEqual(getattr(rec, "count", None), 0)
        self.assertEqual(
            rec.getMessage(),
            "global command purge action=failed count=0 reason=non_empty_response: 1 global commands remained",
        )

    async def test_startup_continues_when_global_purge_times_out(self) -> None:
        http = _FakeDiscordHTTP(
            remote_globals=[_make_remote_command("101", "stale_one")],
            write_delay=1.0,
        )
        bot = _make_startup_bot(self.conn, self.manifests, http)

        async def _short_timeout_purge(target_bot: Any) -> int:
            return await purge_global_commands(target_bot, timeout=0.1)

        with (
            mock.patch.object(
                client_mod,
                "purge_global_commands",
                side_effect=_short_timeout_purge,
            ),
            self.assertLogs("aibot.bot.client", level="WARNING") as cm,
        ):
            await bot.setup_hook()

        self.assertTrue(bot.setup_complete.is_set())
        self.assertEqual(len(http.requests), 3)
        self.assertEqual(http.requests[0], ("get_global_commands", 999000))
        self.assertEqual(http.requests[1], ("bulk_upsert_global_commands", 999000, []))
        self.assertEqual(http.requests[2][:3], ("bulk_upsert_guild_commands", 999000, 777))
        self.assertEqual([cmd["name"] for cmd in http.requests[2][3]], ["alpha"])

        self.assertEqual(len(cm.records), 1)
        rec = cm.records[0]
        self.assertEqual(rec.levelname, "WARNING")
        self.assertEqual(getattr(rec, "action", None), GLOBAL_PURGE_ACTION_FAILED)
        self.assertEqual(getattr(rec, "count", None), 0)
        self.assertEqual(
            rec.getMessage(),
            "global command purge action=failed count=0 reason=timeout after 0.1s",
        )

    async def test_startup_purge_leaves_the_real_command_tree_intact(self) -> None:
        http = _FakeDiscordHTTP(
            remote_globals=[
                _make_remote_command("101", "stale_one"),
                _make_remote_command("102", "stale_two"),
            ]
        )
        bot = _make_startup_bot(
            self.conn,
            self.manifests,
            http,
            preloaded_commands=("ping", "status"),
        )
        original_tree = bot.tree

        self.assertIs(bot._connection._command_tree, bot.tree)
        self.assertEqual(
            [cmd.name for cmd in bot.tree.get_commands(guild=None)],
            ["ping", "status"],
        )

        with self.assertLogs("aibot.bot.client", level="INFO") as cm:
            purged = await purge_global_commands(bot)

        self.assertEqual(purged, 2)
        self.assertIs(bot.tree, original_tree)
        self.assertIs(bot._connection._command_tree, bot.tree)
        self.assertEqual(
            [cmd.name for cmd in bot.tree.get_commands(guild=None)],
            ["ping", "status"],
        )
        self.assertEqual(
            http.requests,
            [
                ("get_global_commands", 999000),
                ("bulk_upsert_global_commands", 999000, []),
            ],
        )
        self.assertEqual(http.remote_globals, [])
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].getMessage(), "global command purge action=purged count=2")

    async def test_global_purge_propagates_cancellation(self) -> None:
        started = asyncio.Event()
        http = _FakeDiscordHTTP(
            remote_globals=[_make_remote_command("101", "stale_one")],
            write_delay=5.0,
            on_write_started=started,
        )
        bot = _make_startup_bot(self.conn, self.manifests, http)

        task = asyncio.create_task(purge_global_commands(bot, timeout=10.0))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task


if __name__ == "__main__":
    unittest.main()
