"""Tests for arky CLI and structured logging."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from arky.core.logging import configure_logging, get_logger

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCli(unittest.TestCase):
    def _run_cli(self, *args: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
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
            self.assertEqual(first.stdout.strip(), "migrated=[1] features=1 version=1")
            self.assertEqual(first.stderr, "")

            second = self._run_cli("migrate", env_overrides={"ARKY_DB_PATH": str(db_path)})
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(second.stdout.strip(), "migrated=[] features=1 version=1")
            self.assertEqual(second.stderr, "")

    def test_migrate_error_exits_one_without_traceback(self) -> None:
        result = self._run_cli("migrate", env_overrides={"ARKY_ENV": "invalid"})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("ARKY_ENV", result.stderr)

    def test_run_bot_and_panel_exit_two(self) -> None:
        for service in ("bot", "panel"):
            with self.subTest(service=service):
                result = self._run_cli("run", service)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr.strip(), "not implemented in this stage")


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
