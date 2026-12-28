"""Tests for aibot CLI and structured logging."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import aibot.__main__ as cli_mod
from aibot.bot import runner as runner_mod
from aibot.core.config import Config, Secret
from aibot.core.db import connect
from aibot.core.logging import configure_logging, get_logger
from aibot.core.migrate import MigrationError, latest_migration_version

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCli(unittest.TestCase):
    def _run_cli(
        self,
        *args: str,
        env_overrides: dict[str, str] | None = None,
        stdin_input: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("AIBOT_") or key == "DISCORD_TOKEN":
                del env[key]
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            [sys.executable, "-m", "aibot", *args],
            cwd=REPO_ROOT,
            env=env,
            input=stdin_input,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_migrate_exits_zero_and_prints_expected_line(self) -> None:
        latest = latest_migration_version()
        expected_migrated = list(range(1, latest + 1))
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "aibot.db"
            first = self._run_cli("migrate", env_overrides={"AIBOT_DB_PATH": str(db_path)})
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            self.assertEqual(
                first.stdout.strip(),
                f"migrated={expected_migrated} features=3 version={latest}",
            )
            self.assertEqual(first.stderr, "")

            second = self._run_cli("migrate", env_overrides={"AIBOT_DB_PATH": str(db_path)})
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(second.stdout.strip(), f"migrated=[] features=3 version={latest}")
            self.assertEqual(second.stderr, "")

    def test_migrate_error_exits_one_without_traceback(self) -> None:
        result = self._run_cli("migrate", env_overrides={"AIBOT_ENV": "invalid"})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("AIBOT_ENV", result.stderr)

    def test_run_panel_starts_without_env_secrets_and_hash_password_removed(self) -> None:
        # hash-password subcommand is gone.
        removed = self._run_cli("admin", "hash-password")
        self.assertEqual(removed.returncode, 2)

        # run panel requires neither admin password nor session secret in env.
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "panel.db"
            called: dict[str, object] = {}

            def _fake_run_panel(cfg: Config, conn: object) -> int:
                called["cfg"] = cfg
                chat_row = conn.execute(
                    "SELECT key, desired, revision, applied_revision, status, reason "
                    "FROM features WHERE key = 'chat'"
                ).fetchone()
                called["chat_row"] = dict(chat_row) if chat_row is not None else None
                return 0

            with (
                mock.patch.dict(os.environ, {"AIBOT_DB_PATH": str(db_path)}, clear=True),
                mock.patch("aibot.panel.runner.run_panel", side_effect=_fake_run_panel),
            ):
                rc = cli_mod.main(["run", "panel"])
            self.assertEqual(rc, 0)
            cfg = called["cfg"]
            assert isinstance(cfg, Config)
            self.assertIsNone(cfg.session_secret)
            self.assertEqual(cfg.chat_key_file, Path(tmpdir) / "chat.key")
            self.assertTrue(cfg.chat_key_file_is_default)
            self.assertEqual(
                called["chat_row"],
                {
                    "key": "chat",
                    "desired": 0,
                    "revision": 0,
                    "applied_revision": 0,
                    "status": "disabled",
                    "reason": None,
                },
            )

    def test_cli_run_panel_auto_creates_default_chat_key_and_run_bot_and_migrate_do_not(self) -> None:
        try:
            import cryptography  # noqa: F401
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("panel dependencies are not installed")

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "service.db"
            default_key = Path(tmpdir) / "chat.key"

            # migrate does not create chat.key.
            migrated = self._run_cli("migrate", env_overrides={"AIBOT_DB_PATH": str(db_path)})
            self.assertEqual(migrated.returncode, 0, msg=migrated.stderr)
            self.assertFalse(default_key.exists())

            # run bot does not create chat.key.
            async def _fake_run_bot(cfg: Config, _conn: object) -> int:
                self.assertEqual(cfg.chat_key_file, default_key)
                self.assertTrue(cfg.chat_key_file_is_default)
                return 0

            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "DISCORD_TOKEN": "tok-123",
                        "AIBOT_GUILD_ID": "123456",
                        "AIBOT_DB_PATH": str(db_path),
                    },
                    clear=True,
                ),
                mock.patch.object(runner_mod, "run_bot", side_effect=_fake_run_bot),
            ):
                bot_rc = cli_mod.main(["run", "bot"])
            self.assertEqual(bot_rc, 0)
            self.assertFalse(default_key.exists())

            # run panel creates chat.key (0600) through run_panel -> create_app.
            fake_server = mock.MagicMock()
            with (
                mock.patch.dict(os.environ, {"AIBOT_DB_PATH": str(db_path)}, clear=True),
                mock.patch("uvicorn.Server", return_value=fake_server),
            ):
                panel_rc = cli_mod.main(["run", "panel"])
            self.assertEqual(panel_rc, 0)
            fake_server.run.assert_called_once()
            self.assertTrue(default_key.is_file())
            self.assertEqual(stat.S_IMODE(default_key.stat().st_mode), 0o600)

    def test_admin_set_password_refuses_non_tty_without_stdin_flag(self) -> None:
        result = self._run_cli("admin", "set-password", stdin_input="long-valid-password-1\n")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("--stdin", result.stderr)

    def test_admin_set_password_stdin_sets_rotates_revokes_and_validates_policy(self) -> None:
        from aibot.panel.auth import create_session, validate_session, verify_credential

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "aibot.db"
            env = {"AIBOT_DB_PATH": str(db_path)}

            # Reject weak password with rule name.
            weak = self._run_cli(
                "admin", "set-password", "--stdin", env_overrides=env, stdin_input="too-short\n"
            )
            self.assertEqual(weak.returncode, 1)
            self.assertIn("12", weak.stderr)

            whitespace = self._run_cli(
                "admin", "set-password", "--stdin", env_overrides=env, stdin_input="            \n"
            )
            self.assertEqual(whitespace.returncode, 1)
            self.assertIn("whitespace", whitespace.stderr)

            # Set initial password via --stdin; does not echo password.
            pw1 = "first-admin-password-123"
            first = self._run_cli(
                "admin",
                "set-password",
                "--stdin",
                env_overrides=env,
                stdin_input=f"{pw1}\nignored-second-line\n",
            )
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertNotIn(pw1, first.stdout)
            self.assertEqual(len(first.stdout.strip().splitlines()), 1)

            conn = connect(db_path)
            try:
                self.assertTrue(verify_credential(conn, pw1))
                tok = create_session(conn, "sess-secret")
                self.assertTrue(validate_session(conn, "sess-secret", tok))
            finally:
                conn.close()

            # Rotate via --stdin: old password fails, new works, sessions revoked.
            pw2 = "second-admin-password-456"
            second = self._run_cli(
                "admin", "set-password", "--stdin", env_overrides=env, stdin_input=f"{pw2}\n"
            )
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertNotIn(pw2, second.stdout)

            conn = connect(db_path)
            try:
                self.assertFalse(verify_credential(conn, pw1))
                self.assertTrue(verify_credential(conn, pw2))
                self.assertFalse(validate_session(conn, "sess-secret", tok))
                audits = conn.execute(
                    "SELECT actor, action FROM audit_log WHERE action = 'admin.password.set'"
                ).fetchall()
                self.assertEqual(len(audits), 2)
                self.assertTrue(all(r["actor"] == "cli" for r in audits))
            finally:
                conn.close()

    def test_admin_set_password_tty_prompts_twice_and_checks_confirmation(self) -> None:
        from aibot.panel.auth import verify_credential

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tty.db"
            fake_stdin = mock.MagicMock()
            fake_stdin.isatty.return_value = True

            # Mismatched confirmation fails without writing DB.
            err = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"AIBOT_DB_PATH": str(db_path)}, clear=False),
                mock.patch.object(sys, "stdin", fake_stdin),
                mock.patch.object(sys, "stderr", err),
                mock.patch.object(
                    cli_mod.getpass,
                    "getpass",
                    side_effect=["tty-password-1234", "different-password-1"],
                ),
            ):
                rc_bad = cli_mod.main(["admin", "set-password"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("do not match", err.getvalue())

            # Matching confirmation succeeds.
            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"AIBOT_DB_PATH": str(db_path)}, clear=False),
                mock.patch.object(sys, "stdin", fake_stdin),
                mock.patch.object(sys, "stdout", out),
                mock.patch.object(
                    cli_mod.getpass,
                    "getpass",
                    side_effect=["tty-password-1234", "tty-password-1234"],
                ),
            ):
                rc_ok = cli_mod.main(["admin", "set-password"])
            self.assertEqual(rc_ok, 0)
            self.assertNotIn("tty-password-1234", out.getvalue())
            conn = connect(db_path)
            try:
                self.assertTrue(verify_credential(conn, "tty-password-1234"))
            finally:
                conn.close()

    def test_admin_reset_password_dry_run_and_force(self) -> None:
        from aibot.panel.auth import create_session, needs_setup, validate_session, verify_credential

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "reset.db"
            env = {"AIBOT_DB_PATH": str(db_path)}

            pw = "password-before-reset-123"
            setup_res = self._run_cli(
                "admin", "set-password", "--stdin", env_overrides=env, stdin_input=f"{pw}\n"
            )
            self.assertEqual(setup_res.returncode, 0, msg=setup_res.stderr)

            conn = connect(db_path)
            try:
                tok = create_session(conn, "sess-secret")
            finally:
                conn.close()

            # Without --force: exits 1, explains what it would do, changes nothing.
            dry = self._run_cli("admin", "reset-password", env_overrides=env)
            self.assertEqual(dry.returncode, 1)
            self.assertEqual(dry.stdout, "")
            self.assertIn("--force", dry.stderr)
            self.assertIn("setup", dry.stderr.lower())

            conn = connect(db_path)
            try:
                self.assertFalse(needs_setup(conn))
                self.assertTrue(verify_credential(conn, pw))
                self.assertTrue(validate_session(conn, "sess-secret", tok))
            finally:
                conn.close()

            # With --force: removes credential, revokes sessions, reports setup mode.
            forced = self._run_cli("admin", "reset-password", "--force", env_overrides=env)
            self.assertEqual(forced.returncode, 0, msg=forced.stderr)
            self.assertIn("setup", forced.stdout.lower())

            conn = connect(db_path)
            try:
                self.assertTrue(needs_setup(conn))
                self.assertFalse(verify_credential(conn, pw))
                self.assertFalse(validate_session(conn, "sess-secret", tok))
                audit = conn.execute(
                    "SELECT actor, action FROM audit_log WHERE action = 'admin.password.reset'"
                ).fetchone()
                self.assertIsNotNone(audit)
                self.assertEqual(audit["actor"], "cli")
            finally:
                conn.close()

    def test_run_bot_without_discord_token_exits_one_with_config_error(self) -> None:
        result = self._run_cli("run", "bot", env_overrides={"AIBOT_GUILD_ID": "123456"})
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
                    {"DISCORD_TOKEN": "test-tok", "AIBOT_GUILD_ID": "999"},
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
                                    "AIBOT_GUILD_ID": "123456",
                                    "AIBOT_DB_PATH": str(db_path),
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
        logger = get_logger("aibot.test")
        logger.info("hello %s", "world", extra={"feature": "deadlock", "revision": 1})

        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertIn("ts", payload)
        self.assertEqual(payload["level"], "INFO")
        self.assertEqual(payload["logger"], "aibot.test")
        self.assertEqual(payload["msg"], "hello world")
        self.assertEqual(payload["feature"], "deadlock")
        self.assertEqual(payload["revision"], 1)


if __name__ == "__main__":
    unittest.main()
