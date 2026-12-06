"""Tests for arky CLI and structured logging."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import arky.__main__ as cli_mod
from arky.bot import runner as runner_mod
from arky.core.config import Config, Secret
from arky.core.db import connect
from arky.core.logging import configure_logging, get_logger
from arky.core.migrate import MigrationError

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCli(unittest.TestCase):
    def _run_cli(
        self,
        *args: str,
        env_overrides: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("ARKY_") or key == "DISCORD_TOKEN":
                del env[key]
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            [sys.executable, "-m", "arky", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_migrate_exits_zero_and_prints_expected_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "arky.db"
            first = self._run_cli("migrate", env_overrides={"ARKY_DB_PATH": str(db_path)})
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            self.assertEqual(first.stdout.strip(), "migrated=[1, 2] features=1 version=2")
            self.assertEqual(first.stderr, "")

            second = self._run_cli("migrate", env_overrides={"ARKY_DB_PATH": str(db_path)})
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(second.stdout.strip(), "migrated=[] features=1 version=2")
            self.assertEqual(second.stderr, "")

    def test_migrate_error_exits_one_without_traceback(self) -> None:
        result = self._run_cli("migrate", env_overrides={"ARKY_ENV": "invalid"})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("ARKY_ENV", result.stderr)

    def test_run_panel_exits_two(self) -> None:
        result = self._run_cli("run", "panel")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "not implemented in this stage")

    def test_run_bot_without_discord_token_exits_one_with_config_error(self) -> None:
        result = self._run_cli("run", "bot", env_overrides={"ARKY_GUILD_ID": "123456"})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("DISCORD_TOKEN", result.stderr)

    def test_commands_clear_global_without_yes_refuses_and_exits_one(self) -> None:
        result = self._run_cli("commands", "clear-global")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("--yes", result.stderr)
        self.assertIn("global", result.stderr.lower())

    def test_commands_clear_global_with_yes_requires_bot_config(self) -> None:
        result = self._run_cli("commands", "clear-global", "--yes")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("DISCORD_TOKEN", result.stderr)

    def test_commands_clear_global_with_yes_invokes_runner_and_logs(self) -> None:
        buf = io.StringIO()
        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        try:
            async def _fake_clear(cfg: Config) -> int:
                self.assertEqual(cfg.guild_id, 999)
                self.assertEqual(cfg.discord_token, Secret("test-tok"))
                return 0

            with (
                mock.patch.dict(
                    os.environ,
                    {"DISCORD_TOKEN": "test-tok", "ARKY_GUILD_ID": "999"},
                    clear=False,
                ),
                mock.patch.object(
                    cli_mod,
                    "configure_logging",
                    side_effect=lambda lvl: configure_logging(lvl, stream=buf),
                ),
                mock.patch.object(runner_mod, "clear_global_commands", side_effect=_fake_clear),
            ):
                rc = cli_mod.main(["commands", "clear-global", "--yes"])

            self.assertEqual(rc, 0)
            lines = buf.getvalue().strip().splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["remaining_commands"], 0)
        finally:
            root.handlers.clear()
            for h in orig_handlers:
                root.addHandler(h)
            root.setLevel(orig_level)

    def test_clear_global_commands_helper_clears_and_syncs_global_tree(self) -> None:
        events: list[tuple[str, object]] = []

        class _FakeClient:
            def __init__(self, *, intents: object) -> None:
                self._closed = False
                events.append(("init", intents))

            async def __aenter__(self) -> _FakeClient:
                events.append(("enter", None))
                return self

            async def __aexit__(self, *exc: object) -> None:
                await self.close()

            async def login(self, token: str) -> None:
                events.append(("login", token))

            def is_closed(self) -> bool:
                return self._closed

            async def close(self) -> None:
                if not self._closed:
                    self._closed = True
                    events.append(("close", None))

        class _FakeCommandTree:
            def __init__(self, client: _FakeClient) -> None:
                self.client = client

            def clear_commands(self, *, guild: object = None) -> None:
                events.append(("clear", guild))

            async def sync(self, *, guild: object = None) -> list[object]:
                events.append(("sync", guild))
                return []

        fake_discord = SimpleNamespace(
            Client=_FakeClient,
            Intents=SimpleNamespace(none=lambda: "NO_INTENTS"),
        )
        fake_app_commands = SimpleNamespace(CommandTree=_FakeCommandTree)
        cfg = Config(
            env="test",
            db_path=Path(":memory:"),
            guild_id=123,
            discord_token=Secret("tok-123"),
            log_level="INFO",
        )

        with (
            mock.patch.object(runner_mod, "discord", fake_discord),
            mock.patch.object(runner_mod, "app_commands", fake_app_commands),
        ):
            remaining = asyncio.run(runner_mod.clear_global_commands(cfg))

        self.assertEqual(remaining, 0)
        self.assertEqual(
            events,
            [
                ("init", "NO_INTENTS"),
                ("enter", None),
                ("login", "tok-123"),
                ("clear", None),
                ("sync", None),
                ("close", None),
            ],
        )

    def test_run_bot_catches_errors_logs_error_class_and_closes_conn_once(self) -> None:
        class _FakeLoginFailure(Exception):
            pass

        class _FakePrivilegedIntentsRequired(Exception):
            pass

        fake_discord = SimpleNamespace(
            LoginFailure=_FakeLoginFailure,
            PrivilegedIntentsRequired=_FakePrivilegedIntentsRequired,
        )

        cases: list[tuple[Exception, str]] = [
            (MigrationError("bad migration"), "MigrationError"),
            (_FakeLoginFailure("Improper token"), "_FakeLoginFailure"),
            (_FakePrivilegedIntentsRequired("missing intent"), "_FakePrivilegedIntentsRequired"),
            (RuntimeError("unexpected boom"), "RuntimeError"),
        ]

        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        try:
            for exc, expected_class in cases:
                with self.subTest(error_class=expected_class):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        db_path = Path(tmpdir) / "bot.db"
                        raw_conn = connect(db_path)
                        close_count = 0

                        class _TrackingConn:
                            def __init__(self, inner) -> None:
                                self._inner = inner

                            def close(self) -> None:
                                nonlocal close_count
                                close_count += 1
                                self._inner.close()

                            def __getattr__(self, name: str):
                                return getattr(self._inner, name)

                        tracked = _TrackingConn(raw_conn)
                        buf = io.StringIO()

                        async def _failing_run_bot(_cfg, _conn, _exc=exc):
                            raise _exc

                        with (
                            mock.patch.dict(
                                os.environ,
                                {
                                    "DISCORD_TOKEN": "bad-token",
                                    "ARKY_GUILD_ID": "123456",
                                    "ARKY_DB_PATH": str(db_path),
                                },
                                clear=False,
                            ),
                            mock.patch.object(cli_mod, "discord", fake_discord),
                            mock.patch.object(cli_mod, "connect", return_value=tracked),
                            mock.patch.object(
                                cli_mod,
                                "configure_logging",
                                side_effect=lambda lvl, b=buf: configure_logging(lvl, stream=b),
                            ),
                            mock.patch.object(runner_mod, "run_bot", side_effect=_failing_run_bot),
                        ):
                            rc = cli_mod.main(["run", "bot"])

                        self.assertEqual(rc, 1)
                        self.assertEqual(close_count, 1)

                        records = [
                            json.loads(line)
                            for line in buf.getvalue().strip().splitlines()
                            if line.strip()
                        ]
                        error_records = [r for r in records if r["level"] == "ERROR"]
                        self.assertEqual(len(error_records), 1)
                        self.assertEqual(error_records[0]["error_class"], expected_class)
        finally:
            root.handlers.clear()
            for h in orig_handlers:
                root.addHandler(h)
            root.setLevel(orig_level)


class TestLogging(unittest.TestCase):
    def test_json_logging_includes_standard_and_extra_fields(self) -> None:
        buf = io.StringIO()
        configure_logging("INFO", stream=buf)
        logger = get_logger("arky.test")
        logger.info("hello %s", "world", extra={"feature": "deadlock", "revision": 1})

        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertIn("ts", payload)
        self.assertEqual(payload["level"], "INFO")
        self.assertEqual(payload["logger"], "arky.test")
        self.assertEqual(payload["msg"], "hello world")
        self.assertEqual(payload["feature"], "deadlock")
        self.assertEqual(payload["revision"], 1)


if __name__ == "__main__":
    unittest.main()
