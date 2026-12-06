"""End-to-end tests for the FastAPI admin panel using Starlette TestClient."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

try:
    import fastapi  # noqa: F401
    from fastapi.routing import APIRoute
    from fastapi.testclient import TestClient
    import httpx

    HAS_FASTAPI = True
except ModuleNotFoundError:
    HAS_FASTAPI = False
    APIRoute = None  # type: ignore[assignment,misc]
    TestClient = None  # type: ignore[assignment,misc]
    httpx = None  # type: ignore[assignment]

from aibot.core import registry
from aibot.core.config import Config, ConfigError, Secret, load_config
from aibot.core.db import transaction
from aibot.core.logging import configure_logging
from aibot.core.manifest import FeatureManifest
from aibot.core.migrate import current_version, default_migrations_dir, migrate
from aibot.core.registry import MANIFESTS, REQUIRED_INTENTS, seed_features
from aibot.panel.auth import (
    PANEL_ACTOR,
    PROD_SESSION_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    hash_password,
)


class _MutableClock:
    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> None:
        self.current = self.current + timedelta(**kwargs)


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    if not match:
        raise AssertionError("csrf_token hidden input not found in HTML")
    return match.group(1)


class TestPanelApp(unittest.TestCase):
    def setUp(self) -> None:
        if not HAS_FASTAPI:
            raise unittest.SkipTest("fastapi not installed in this environment")

        from aibot.panel.app import connect_panel, create_app

        self._create_app = create_app
        self._connect_panel = connect_panel
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "panel.db"
        self.conn = connect_panel(self.db_path)
        migrate(self.conn)
        seed_features(self.conn, MANIFESTS)

        self.password = "admin-test-password-123"
        self.password_hash = hash_password(self.password, n=1024, r=8, p=1)
        self.session_secret = "unit-test-session-secret-0123456789"
        self.clock = _MutableClock(datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc))
        self.sleeps: list[float] = []

        async def _record_sleep(seconds: float) -> None:
            self.sleeps.append(seconds)

        self._sleep_fn = _record_sleep
        self.config = Config(
            env="test",
            db_path=self.db_path,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            panel_host="127.0.0.1",
            panel_port=8080,
            admin_password_hash=Secret(self.password_hash),
            session_secret=Secret(self.session_secret),
        )
        self.app = create_app(
            self.config,
            self.conn,
            now_fn=self.clock,
            sleep_fn=self._sleep_fn,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "client"):
            self.client.close()
        if hasattr(self, "conn"):
            self.conn.close()
        if hasattr(self, "_tmpdir"):
            self._tmpdir.cleanup()

    def _login(self, client: TestClient | None = None, password: str | None = None) -> str:
        c = self.client if client is None else client
        pw = self.password if password is None else password
        resp = c.post("/login", data={"password": pw}, follow_redirects=False)
        self.assertEqual(resp.status_code, 303, msg=resp.text)
        self.assertEqual(resp.headers["location"], "/")
        page = c.get("/")
        self.assertEqual(page.status_code, 200)
        return _extract_csrf(page.text)

    def test_panel_cannot_start_without_hash_or_session_secret(self) -> None:
        from aibot.panel.runner import run_panel

        no_hash = Config(
            env="test",
            db_path=self.db_path,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            admin_password_hash=None,
            session_secret=Secret(self.session_secret),
        )
        with self.assertRaisesRegex(ConfigError, "AIBOT_ADMIN_PASSWORD_HASH"):
            self._create_app(no_hash, self.conn)

        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            rc = run_panel(no_hash, self.conn)
        finally:
            sys.stderr = old_stderr
        self.assertEqual(rc, 1)
        self.assertIn("AIBOT_ADMIN_PASSWORD_HASH", stderr_buf.getvalue())

        no_secret = Config(
            env="test",
            db_path=self.db_path,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            admin_password_hash=Secret(self.password_hash),
            session_secret=None,
        )
        with self.assertRaisesRegex(ConfigError, "AIBOT_SESSION_SECRET"):
            self._create_app(no_secret, self.conn)

        stderr_buf2 = io.StringIO()
        try:
            sys.stderr = stderr_buf2
            rc2 = run_panel(no_secret, self.conn)
        finally:
            sys.stderr = old_stderr
        self.assertEqual(rc2, 1)
        self.assertIn("AIBOT_SESSION_SECRET", stderr_buf2.getvalue())

    def test_panel_uses_busy_timeout_1000_and_never_imports_discord(self) -> None:
        from aibot.panel.app import panel_capabilities

        self.assertEqual(panel_capabilities().intents, REQUIRED_INTENTS)
        busy = self.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        self.assertEqual(int(busy), 1000)

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import aibot.__main__, aibot.panel.auth, aibot.panel.app, aibot.panel.runner; "
                    "assert 'discord' not in sys.modules, 'discord was imported by panel'"
                ),
            ],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_login_progressive_delay_audit_pruning_and_cookie_hardening(self) -> None:
        # Unauthenticated dashboard redirects to /login.
        unauth = self.client.get("/", follow_redirects=False)
        self.assertEqual(unauth.status_code, 303)
        self.assertEqual(unauth.headers["location"], "/login")

        # Seed a stale login_failures row older than 24h to verify pruning on attempt.
        stale_at = (self.clock.current - timedelta(hours=25)).isoformat(
            timespec="microseconds"
        )
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO login_failures (at, client, account) VALUES (?, ?, ?)",
                (stale_at, "9.9.9.9", PANEL_ACTOR),
            )

        # 6 wrong attempts: prior failures 0..5 -> delays 0s, 0s, 0.5s, 1.0s, 2.0s, 4.0s.
        for _ in range(6):
            bad = self.client.post("/login", data={"password": "nope"}, follow_redirects=False)
            self.assertEqual(bad.status_code, 401)
            self.assertIn("Invalid credentials.", bad.text)
            self.assertNotIn("nope", bad.text)

        self.assertEqual(self.sleeps, [0.5, 1.0, 2.0, 4.0])
        # Stale >24h row was pruned; only the 6 fresh failures remain.
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM login_failures").fetchone()[0],
            6,
        )

        # Every failure and applied delay is recorded in audit_log.
        audit_rows = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'login.failed' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(audit_rows), 6)
        recorded_delays = [json.loads(r["change_json"])["delay_seconds"] for r in audit_rows]
        self.assertEqual(recorded_delays, [0.0, 0.0, 0.5, 1.0, 2.0, 4.0])
        self.assertTrue(all(r["actor"] == PANEL_ACTOR for r in audit_rows))

        # A correct password is NEVER refused because of failure volume (no 429).
        ok = self.client.post("/login", data={"password": self.password}, follow_redirects=False)
        self.assertEqual(ok.status_code, 303)
        self.assertEqual(ok.headers["location"], "/")
        self.assertEqual(self.sleeps[-1], 4.0)
        set_cookie = ok.headers.get("set-cookie", "")
        self.assertIn(f"{SESSION_COOKIE_NAME}=", set_cookie)
        self.assertNotIn(f"{PROD_SESSION_COOKIE_NAME}=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)
        self.assertIn("Path=/", set_cookie)
        self.assertNotIn("Secure", set_cookie)  # env="test" -> no Secure flag
        self.assertNotIn("Domain=", set_cookie)

        # Verify __Host-aibot_session with Secure, Path=/, no Domain when AIBOT_ENV=prod.
        prod_cfg = Config(
            env="prod",
            db_path=self.db_path,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            admin_password_hash=Secret(self.password_hash),
            session_secret=Secret(self.session_secret),
        )
        prod_app = self._create_app(
            prod_cfg,
            self.conn,
            now_fn=self.clock,
            sleep_fn=self._sleep_fn,
        )
        with TestClient(prod_app, base_url="https://testserver") as prod_client:
            prod_resp = prod_client.post(
                "/login",
                data={"password": self.password},
                follow_redirects=False,
            )
            self.assertEqual(prod_resp.status_code, 303)
            prod_cookie = prod_resp.headers.get("set-cookie", "")
            self.assertIn(f"{PROD_SESSION_COOKIE_NAME}=", prod_cookie)
            self.assertIn("Secure", prod_cookie)
            self.assertIn("Path=/", prod_cookie)
            self.assertIn("HttpOnly", prod_cookie)
            self.assertIn("SameSite=lax", prod_cookie)
            self.assertNotIn("Domain=", prod_cookie)
            self.assertEqual(prod_client.get("/api/status").status_code, 200)

        # Dev cookie name is not accepted by prod app.
        with TestClient(prod_app, base_url="https://testserver") as wrong_cookie_client:
            wrong_cookie_client.cookies.set(SESSION_COOKIE_NAME, "not-a-prod-cookie")
            self.assertEqual(wrong_cookie_client.get("/api/status").status_code, 401)

    def test_spoofed_x_forwarded_for_does_not_bypass_throttle_and_proxy_headers_disabled(
        self,
    ) -> None:
        spoofed_ips = ["1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4", "5.5.5.5"]
        for ip in spoofed_ips:
            resp = self.client.post(
                "/login",
                data={"password": "wrong"},
                headers={
                    "X-Forwarded-For": ip,
                    "Forwarded": f"for={ip}",
                },
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 401)

        # Spoofed IPs must not reset or bypass the progressive delay schedule.
        # Note: TestClient does not parse proxy headers; the uvicorn.Config
        # proxy_headers=False assertion below is the real regression guard.
        self.assertEqual(self.sleeps, [0.5, 1.0, 2.0])
        stored_clients = {
            r["client"]
            for r in self.conn.execute("SELECT client FROM login_failures").fetchall()
        }
        for ip in spoofed_ips:
            self.assertNotIn(ip, stored_clients)

        # Correct password still succeeds even after failures from spoofed headers.
        ok = self.client.post(
            "/login",
            data={"password": self.password},
            headers={"X-Forwarded-For": "6.6.6.6"},
            follow_redirects=False,
        )
        self.assertEqual(ok.status_code, 303)
        self.assertEqual(self.sleeps, [0.5, 1.0, 2.0, 4.0])

        # Real regression guard: uvicorn runner explicitly sets proxy_headers=False.
        import uvicorn
        from aibot.panel.runner import run_panel

        captured: dict[str, object] = {}

        class _FakeServer:
            def __init__(self, uv_cfg: uvicorn.Config) -> None:
                captured["uv_cfg"] = uv_cfg

            def run(self) -> None:
                captured["ran"] = True

        with mock.patch.object(uvicorn, "Server", _FakeServer):
            rc = run_panel(self.config, self.conn)
        self.assertEqual(rc, 0)
        self.assertTrue(captured.get("ran"))
        uv_cfg = captured["uv_cfg"]
        assert isinstance(uv_cfg, uvicorn.Config)
        self.assertFalse(uv_cfg.proxy_headers)

    def test_verify_password_runs_in_threadpool(self) -> None:
        import aibot.panel.app as app_mod

        with mock.patch.object(
            app_mod, "run_in_threadpool", wraps=app_mod.run_in_threadpool
        ) as spy:
            resp = self.client.post(
                "/login",
                data={"password": self.password},
                follow_redirects=False,
            )
        self.assertEqual(resp.status_code, 303)
        self.assertEqual(spy.call_count, 1)
        self.assertIs(spy.call_args.args[0], app_mod.verify_password)

    def test_concurrent_login_attempts_are_serialized(self) -> None:
        import aibot.panel.app as app_mod

        real_verify = app_mod.verify_password

        async def _run_batch(passwords: list[str]) -> tuple[list[int], float, list[tuple[float, float]], int]:
            with transaction(self.conn):
                self.conn.execute("DELETE FROM login_failures")
            concurrent_app = self._create_app(self.config, self.conn)

            guard = threading.Lock()
            in_flight = 0
            max_in_flight = 0
            verify_spans: list[tuple[float, float]] = []

            def _tracked_verify(password: str, encoded: str) -> bool:
                nonlocal in_flight, max_in_flight
                with guard:
                    in_flight += 1
                    if in_flight > max_in_flight:
                        max_in_flight = in_flight
                    started = time.monotonic()
                try:
                    return real_verify(password, encoded)
                finally:
                    ended = time.monotonic()
                    with guard:
                        verify_spans.append((started, ended))
                        in_flight -= 1

            transport = httpx.ASGITransport(app=concurrent_app)
            with mock.patch.object(app_mod, "verify_password", side_effect=_tracked_verify):
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                ) as async_client:
                    t0 = time.monotonic()
                    responses = await asyncio.gather(
                        *(
                            async_client.post(
                                "/login",
                                data={"password": pw},
                                follow_redirects=False,
                            )
                            for pw in passwords
                        )
                    )
                    elapsed = time.monotonic() - t0
            return [r.status_code for r in responses], elapsed, verify_spans, max_in_flight

        # Batch of 3 concurrent wrong attempts: prior 0, 1, 2 -> delays 0.0 + 0.0 + 0.5 = 0.5s.
        statuses_3, elapsed_3, spans_3, max_conc_3 = asyncio.run(
            _run_batch(["bad-1", "bad-2", "bad-3"])
        )
        self.assertEqual(statuses_3, [401, 401, 401])
        self.assertEqual(max_conc_3, 1)
        self.assertEqual(len(spans_3), 3)
        self.assertGreaterEqual(elapsed_3, 0.45)

        # Batch of 4 concurrent wrong attempts: prior 0, 1, 2, 3 -> delays 0.0 + 0.0 + 0.5 + 1.0 = 1.5s.
        statuses_4, elapsed_4, spans_4, max_conc_4 = asyncio.run(
            _run_batch(["bad-1", "bad-2", "bad-3", "bad-4"])
        )
        self.assertEqual(statuses_4, [401, 401, 401, 401])
        self.assertEqual(max_conc_4, 1)
        self.assertEqual(len(spans_4), 4)
        # Elapsed time grows with wrong attempts and exceeds any single delay window.
        self.assertGreater(elapsed_4, elapsed_3 + 0.5)
        self.assertGreaterEqual(elapsed_4, 1.4)
        # At most one password verification runs per delay window (0.5s before #3, 1.0s before #4).
        spans_4.sort(key=lambda pair: pair[0])
        self.assertGreaterEqual(spans_4[2][0] - spans_4[1][1], 0.45)
        self.assertGreaterEqual(spans_4[3][0] - spans_4[2][1], 0.90)

        # A correct password sent concurrently with wrong attempts waits its turn and is never refused.
        statuses_mixed, _elapsed_mixed, spans_mixed, max_conc_mixed = asyncio.run(
            _run_batch(["bad-1", "bad-2", self.password])
        )
        self.assertEqual(max_conc_mixed, 1)
        self.assertEqual(len(spans_mixed), 3)
        self.assertEqual(sorted(statuses_mixed), [303, 401, 401])

    def test_session_expiry_idle_timeout_touch_throttle_and_db_busy_503(self) -> None:
        csrf = self._login()
        self.assertEqual(self.client.get("/api/status").status_code, 200)

        # Dashboard 10s refresh must not write to admin_sessions within 60s.
        sql_statements: list[str] = []
        self.conn.set_trace_callback(sql_statements.append)
        try:
            for _ in range(5):
                self.clock.advance(seconds=10)
                dash = self.client.get("/")
                self.assertEqual(dash.status_code, 200)
            session_updates = [
                s for s in sql_statements if "UPDATE ADMIN_SESSIONS" in s.upper()
            ]
            self.assertEqual(session_updates, [])
        finally:
            self.conn.set_trace_callback(None)

        # Logout revokes session.
        out = self.client.post("/logout", data={"csrf_token": csrf}, follow_redirects=False)
        self.assertEqual(out.status_code, 303)
        self.assertEqual(out.headers["location"], "/login")
        self.assertEqual(self.client.get("/api/status").status_code, 401)

        # Re-login and go idle for 2h + 1s -> idle timeout expires session.
        self._login()
        self.clock.advance(hours=2, seconds=1)
        idle_resp = self.client.get("/", follow_redirects=False)
        self.assertEqual(idle_resp.status_code, 303)
        self.assertEqual(idle_resp.headers["location"], "/login")
        self.assertEqual(self.client.get("/api/status").status_code, 401)

        # Re-login, stay active every hour, then hit 12h + 1s -> absolute expiry.
        self._login()
        for _ in range(11):
            self.clock.advance(hours=1)
            self.assertEqual(self.client.get("/api/status").status_code, 200)
        self.clock.advance(hours=1, seconds=1)
        expired_resp = self.client.get("/", follow_redirects=False)
        self.assertEqual(expired_resp.status_code, 303)
        self.assertEqual(expired_resp.headers["location"], "/login")
        self.assertEqual(self.client.get("/api/status").status_code, 401)

        # sqlite3.OperationalError during session lookup returns 503 with short message.
        self._login()
        import aibot.panel.app as app_mod

        with mock.patch.object(
            app_mod,
            "validate_session",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            html_503 = self.client.get("/", follow_redirects=False)
            self.assertEqual(html_503.status_code, 503)
            self.assertIn("unavailable", html_503.text.lower())
            self.assertNotIn("Traceback", html_503.text)

            api_503 = self.client.get("/api/status", follow_redirects=False)
            self.assertEqual(api_503.status_code, 503)
            self.assertIn("detail", api_503.json())

            login_503 = self.client.get("/login", follow_redirects=False)
            self.assertEqual(login_503.status_code, 503)
            self.assertEqual(login_503.text, html_503.text)
            self.assertNotIn("Traceback", login_503.text)

        # sqlite3.OperationalError in prune_login_failures and create_session on POST /login
        # returns 503 with the same short message used by the session check.
        with mock.patch.object(
            app_mod,
            "prune_login_failures",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            prune_503 = self.client.post(
                "/login", data={"password": self.password}, follow_redirects=False
            )
            self.assertEqual(prune_503.status_code, 503)
            self.assertEqual(prune_503.text, html_503.text)
            self.assertNotIn("Traceback", prune_503.text)

        with mock.patch.object(
            app_mod,
            "create_session",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            create_503 = self.client.post(
                "/login", data={"password": self.password}, follow_redirects=False
            )
            self.assertEqual(create_503.status_code, 503)
            self.assertEqual(create_503.text, html_503.text)
            self.assertNotIn("Traceback", create_503.text)

    def test_csrf_missing_or_wrong_returns_403_and_is_audited(self) -> None:
        self._login()

        endpoints = [
            ("/features/deadlock", {"desired": "1"}),
            ("/persona", {"name": "Bot", "system_prompt": "Hi", "examples": ""}),
            ("/persona/restore/1", {}),
            ("/logout", {}),
        ]
        for path, payload in endpoints:
            with self.subTest(path=path, case="missing"):
                resp = self.client.post(path, data=payload, follow_redirects=False)
                self.assertEqual(resp.status_code, 403)
            with self.subTest(path=path, case="wrong"):
                bad_payload = {**payload, "csrf_token": "0" * 32}
                resp = self.client.post(path, data=bad_payload, follow_redirects=False)
                self.assertEqual(resp.status_code, 403)

        audit_rows = self.conn.execute(
            "SELECT action, target FROM audit_log WHERE action = 'csrf.rejected'"
        ).fetchall()
        self.assertEqual(len(audit_rows), len(endpoints) * 2)

    def test_feature_toggle_happy_path_and_rejection_without_persona(self) -> None:
        # Confirm persona table is empty; toggles must still work.
        self.assertIsNone(self.conn.execute("SELECT 1 FROM persona WHERE id = 1").fetchone())

        llm_manifest = FeatureManifest(
            key="ai_chat",
            name="AI Chat",
            description="Requires LLM capability",
            extension=None,
            requires_llm=True,
        )
        custom_manifests = (*MANIFESTS, llm_manifest)
        seed_features(self.conn, custom_manifests)
        app = self._create_app(
            self.config,
            self.conn,
            manifests=custom_manifests,
            now_fn=self.clock,
        )
        with TestClient(app) as client:
            csrf = self._login(client)

            # Happy path: deadlock starts default_enabled=True, so toggle off -> revision 1 + 1 audit row.
            resp = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "0"},
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 303)
            row = self.conn.execute(
                "SELECT desired, revision, status FROM features WHERE key = 'deadlock'"
            ).fetchone()
            self.assertEqual(row["desired"], 0)
            self.assertEqual(row["revision"], 1)
            self.assertEqual(row["status"], "pending")

            audits = self.conn.execute("SELECT * FROM audit_log").fetchall()
            self.assertEqual(len(audits), 1)
            self.assertEqual(audits[0]["actor"], "admin")
            self.assertEqual(audits[0]["action"], "feature.set")
            self.assertEqual(audits[0]["target"], "deadlock")

            # Rejected toggle: enabling ai_chat fails because has_llm=False; writes nothing.
            rej = client.post(
                "/features/ai_chat",
                data={"csrf_token": csrf, "desired": "1"},
                follow_redirects=False,
            )
            self.assertEqual(rej.status_code, 400)
            self.assertIn("LLM capability is required", rej.text)

            ai_row = self.conn.execute(
                "SELECT desired, revision FROM features WHERE key = 'ai_chat'"
            ).fetchone()
            self.assertEqual(ai_row["desired"], 0)
            self.assertEqual(ai_row["revision"], 0)
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
                1,
            )

    def test_persona_save_restore_limits_and_escaping(self) -> None:
        csrf = self._login()

        # Initial GET /persona works with empty strings when row is absent.
        initial = self.client.get("/persona")
        self.assertEqual(initial.status_code, 200)

        # Save v1 (includes HTML characters to test autoescaping).
        save1 = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": "Bot <script>alert(1)</script>",
                "system_prompt": "Be concise and helpful.",
                "examples": "User: hi\nBot: hello",
            },
            follow_redirects=False,
        )
        self.assertEqual(save1.status_code, 303)

        p1 = self.conn.execute("SELECT * FROM persona WHERE id = 1").fetchone()
        self.assertEqual(p1["name"], "Bot <script>alert(1)</script>")
        self.assertEqual(json.loads(p1["examples_json"]), ["User: hi", "Bot: hello"])

        h_rows = self.conn.execute("SELECT * FROM persona_history ORDER BY id ASC").fetchall()
        self.assertEqual(len(h_rows), 1)
        first_history_id = h_rows[0]["id"]

        a_rows = self.conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        self.assertEqual(len(a_rows), 1)
        self.assertEqual(a_rows[0]["action"], "persona.save")
        self.assertEqual(a_rows[0]["actor"], "admin")

        # Verify HTML escaping on rendered persona page.
        page = self.client.get("/persona")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("<script>alert(1)</script>", page.text)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page.text)

        # Install a BEFORE DELETE trigger on persona to prove save v2 and restore use
        # ON CONFLICT(id) DO UPDATE SET rather than INSERT OR REPLACE.
        self.conn.execute(
            "CREATE TRIGGER forbid_persona_delete "
            "BEFORE DELETE ON persona "
            "BEGIN SELECT RAISE(ABORT, 'persona row must not be deleted'); END;"
        )
        try:
            # Save v2.
            save2 = self.client.post(
                "/persona",
                data={
                    "csrf_token": csrf,
                    "name": "Bot v2",
                    "system_prompt": "Second prompt.",
                    "examples": "One example",
                },
                follow_redirects=False,
            )
            self.assertEqual(save2.status_code, 303)
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0],
                2,
            )

            # Restore v1 -> updates persona AND appends a new (3rd) history row + audit row.
            rest = self.client.post(
                f"/persona/restore/{first_history_id}",
                data={"csrf_token": csrf},
                follow_redirects=False,
            )
            self.assertEqual(rest.status_code, 303)
            restored = self.conn.execute("SELECT * FROM persona WHERE id = 1").fetchone()
            self.assertEqual(restored["name"], "Bot <script>alert(1)</script>")
            self.assertEqual(restored["system_prompt"], "Be concise and helpful.")
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0],
                3,
            )
            last_audit = self.conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            self.assertEqual(last_audit["action"], "persona.restore")
        finally:
            self.conn.execute("DROP TRIGGER IF EXISTS forbid_persona_delete")

        # Limits (including empty required fields and UTF-8 byte counts) enforced without writing DB rows.
        before_hist = self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0]
        limit_cases: list[tuple[dict[str, str], str]] = [
            ({"name": "", "system_prompt": "ok", "examples": ""}, "Name"),
            ({"name": "   ", "system_prompt": "ok", "examples": ""}, "Name"),
            ({"name": "ok", "system_prompt": "", "examples": ""}, "System prompt"),
            ({"name": "ok", "system_prompt": "  \n\t ", "examples": ""}, "System prompt"),
            ({"name": "x" * 65, "system_prompt": "ok", "examples": ""}, "Name"),
            # 22 3-byte UTF-8 chars = 66 bytes (> 64 bytes) even though len() == 22.
            ({"name": "あ" * 22, "system_prompt": "ok", "examples": ""}, "Name"),
            ({"name": "ok", "system_prompt": "y" * 20001, "examples": ""}, "System prompt"),
            # 6667 3-byte UTF-8 chars = 20001 bytes (> 20000 bytes).
            ({"name": "ok", "system_prompt": "あ" * 6667, "examples": ""}, "System prompt"),
            # >64KB but <512KB prompt returns 400 form error with field name, not bare 413.
            ({"name": "ok", "system_prompt": "p" * 80000, "examples": ""}, "System prompt"),
            ({"name": "ok", "system_prompt": "ok", "examples": "\n".join(["line"] * 51)}, "Examples"),
            ({"name": "ok", "system_prompt": "ok", "examples": "z" * 501}, "Examples"),
            # 167 3-byte UTF-8 chars = 501 bytes (> 500 bytes).
            ({"name": "ok", "system_prompt": "ok", "examples": "あ" * 167}, "Examples"),
        ]
        for case, expected_field in limit_cases:
            with self.subTest(expected_field=expected_field, name_len=len(case["name"])):
                bad = self.client.post(
                    "/persona",
                    data={"csrf_token": csrf, **case},
                    follow_redirects=False,
                )
                self.assertEqual(bad.status_code, 400)
                self.assertIn(expected_field, bad.text)
        after_hist = self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0]
        self.assertEqual(before_hist, after_hist)

    def test_persona_save_is_atomic_when_history_insert_fails(self) -> None:
        csrf = self._login()
        initial = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": "Bot Stable",
                "system_prompt": "Stay helpful.",
                "examples": "User: hey\nBot: hi",
            },
            follow_redirects=False,
        )
        self.assertEqual(initial.status_code, 303)

        before_hist = self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0]
        before_audit = self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]

        self.conn.execute(
            "CREATE TRIGGER fail_persona_history_insert "
            "BEFORE INSERT ON persona_history "
            "BEGIN SELECT RAISE(ABORT, 'simulated history failure'); END;"
        )
        try:
            failed = self.client.post(
                "/persona",
                data={
                    "csrf_token": csrf,
                    "name": "Bot Broken",
                    "system_prompt": "Should roll back.",
                    "examples": "User: bad",
                },
                follow_redirects=False,
            )
            self.assertEqual(failed.status_code, 500)
            self.assertIn("alert-error", failed.text)
            self.assertIn("Could not save persona", failed.text)

            row = self.conn.execute("SELECT * FROM persona WHERE id = 1").fetchone()
            self.assertEqual(row["name"], "Bot Stable")
            self.assertEqual(row["system_prompt"], "Stay helpful.")
            self.assertEqual(json.loads(row["examples_json"]), ["User: hey", "Bot: hi"])
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM persona_history").fetchone()[0],
                before_hist,
            )
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
                before_audit,
            )
        finally:
            self.conn.execute("DROP TRIGGER IF EXISTS fail_persona_history_insert")

    def test_toggle_goes_through_registry_without_direct_feature_update(self) -> None:
        csrf = self._login()

        # Spy replacing registry.toggle: confirm panel calls registry.toggle and runs no direct UPDATE features.
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def _recorder(*args: object, **kwargs: object) -> int:
            calls.append((args, kwargs))
            return 99

        sql_statements: list[str] = []
        self.conn.set_trace_callback(sql_statements.append)
        try:
            with mock.patch.object(registry, "toggle", side_effect=_recorder):
                resp = self.client.post(
                    "/features/deadlock",
                    data={"csrf_token": csrf, "desired": "0"},
                    follow_redirects=False,
                )
        finally:
            self.conn.set_trace_callback(None)

        self.assertEqual(resp.status_code, 303)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][1], "deadlock")
        self.assertEqual(calls[0][0][2], False)
        self.assertEqual(calls[0][1]["actor"], PANEL_ACTOR)
        direct_updates = [s for s in sql_statements if "UPDATE FEATURES" in s.upper()]
        self.assertEqual(direct_updates, [])

        # Happy path wrapped: confirm registry.toggle runs, bumps revision, and writes one audit row.
        before_rev = self.conn.execute(
            "SELECT revision FROM features WHERE key = 'deadlock'"
        ).fetchone()["revision"]
        before_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'feature.set'"
        ).fetchone()[0]
        with mock.patch.object(registry, "toggle", wraps=registry.toggle) as wrapped:
            resp2 = self.client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "0"},
                follow_redirects=False,
            )
        self.assertEqual(resp2.status_code, 303)
        self.assertEqual(wrapped.call_count, 1)
        after_rev = self.conn.execute(
            "SELECT revision FROM features WHERE key = 'deadlock'"
        ).fetchone()["revision"]
        after_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'feature.set'"
        ).fetchone()[0]
        self.assertEqual(after_rev, before_rev + 1)
        self.assertEqual(after_audits, before_audits + 1)

    def test_route_auth_and_csrf_sweep(self) -> None:
        exempt_paths = {"/login", "/healthz", "/static/style.css"}

        def _materialize_path(template: str) -> str:
            path = template.replace("{key}", "deadlock").replace("{history_id}", "1")
            return re.sub(r"\{[^}]+\}", "1", path)

        checked_unauth: list[tuple[str, str]] = []
        mutating_routes: list[tuple[str, str]] = []

        for route in self.app.routes:
            if not isinstance(route, APIRoute):
                continue
            raw_path = route.path
            url_path = _materialize_path(raw_path)
            methods = sorted(m for m in (route.methods or set()) if m not in ("HEAD", "OPTIONS"))
            for method in methods:
                if raw_path in exempt_paths:
                    continue
                checked_unauth.append((method, url_path))
                resp = self.client.request(method, url_path, follow_redirects=False)
                if resp.status_code == 303:
                    self.assertEqual(
                        resp.headers.get("location"),
                        "/login",
                        msg=f"unauthenticated {method} {url_path} did not redirect to /login",
                    )
                else:
                    self.assertIn(
                        resp.status_code,
                        (401, 403),
                        msg=f"unauthenticated {method} {url_path} returned {resp.status_code}",
                    )
                if method in ("POST", "PUT", "PATCH", "DELETE"):
                    mutating_routes.append((method, url_path))

        self.assertGreaterEqual(len(checked_unauth), 8)
        self.assertGreaterEqual(len(mutating_routes), 4)

        # Authenticated client: every mutating route (except /login) must reject missing CSRF with 403.
        self._login()
        for method, url_path in mutating_routes:
            with self.subTest(method=method, path=url_path):
                resp = self.client.request(method, url_path, data={}, follow_redirects=False)
                self.assertEqual(resp.status_code, 403)

    def test_panel_never_reads_discord_token_from_env_or_config(self) -> None:
        canary = "DISCORD_CANARY_TOKEN_DO_NOT_READ"
        env_reads: list[str] = []

        class _TrackingEnv(dict[str, str]):
            def __getitem__(self, key: str) -> str:
                env_reads.append(key)
                return super().__getitem__(key)

            def __contains__(self, key: object) -> bool:
                if isinstance(key, str):
                    env_reads.append(key)
                return super().__contains__(key)

            def get(self, key: str, default: str | None = None) -> str | None:
                env_reads.append(key)
                return super().get(key, default)

        tracked_env = _TrackingEnv(
            {
                "AIBOT_ENV": "test",
                "AIBOT_DB_PATH": str(self.db_path),
                "AIBOT_ADMIN_PASSWORD_HASH": self.password_hash,
                "AIBOT_SESSION_SECRET": self.session_secret,
                "DISCORD_TOKEN": canary,
            }
        )
        cfg = load_config(tracked_env, require_panel=True)
        self.assertNotIn("DISCORD_TOKEN", env_reads)
        self.assertIsNone(cfg.discord_token)

        class _NoDiscordTokenConfig:
            def __init__(self, inner: Config) -> None:
                self._inner = inner

            @property
            def discord_token(self) -> object:
                raise AssertionError("panel accessed config.discord_token")

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        guarded_cfg = _NoDiscordTokenConfig(cfg)
        with mock.patch.dict(os.environ, {"DISCORD_TOKEN": canary}, clear=False):
            guarded_app = self._create_app(
                guarded_cfg,  # type: ignore[arg-type]
                self.conn,
                now_fn=self.clock,
                sleep_fn=self._sleep_fn,
            )
            with TestClient(guarded_app) as client:
                self.assertEqual(client.get("/healthz").status_code, 200)
                csrf = self._login(client)
                for path in ("/", "/api/status", "/features", "/persona", "/audit"):
                    r = client.get(path)
                    self.assertEqual(r.status_code, 200)
                    self.assertNotIn(canary, r.text)
                self.assertEqual(
                    client.post(
                        "/features/deadlock",
                        data={"csrf_token": csrf, "desired": "0"},
                        follow_redirects=False,
                    ).status_code,
                    303,
                )
                self.assertEqual(
                    client.post(
                        "/persona",
                        data={
                            "csrf_token": csrf,
                            "name": "Bot",
                            "system_prompt": "Helpful.",
                            "examples": "",
                        },
                        follow_redirects=False,
                    ).status_code,
                    303,
                )
                self.assertEqual(
                    client.post(
                        "/logout",
                        data={"csrf_token": csrf},
                        follow_redirects=False,
                    ).status_code,
                    303,
                )

    def test_audit_page_requires_auth_and_renders_newest_first(self) -> None:
        unauth = self.client.get("/audit", follow_redirects=False)
        self.assertEqual(unauth.status_code, 303)
        self.assertEqual(unauth.headers["location"], "/login")

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) VALUES "
                "('2026-12-06T10:00:00+00:00', 'admin', 'first.event', 'first-target', '{}'), "
                "('2026-12-06T11:00:00+00:00', 'admin', 'second.event', 'second-target', '{}')"
            )

        self._login()
        resp = self.client.get("/audit")
        self.assertEqual(resp.status_code, 200)
        idx_second = resp.text.index("second.event")
        idx_first = resp.text.index("first.event")
        self.assertLess(idx_second, idx_first)

    def test_dashboard_and_api_status_auth_and_stale_badge(self) -> None:
        # /api/status returns 401 without session.
        self.assertEqual(self.client.get("/api/status").status_code, 401)

        # Insert stale heartbeat (120s old).
        started = (self.clock.current - timedelta(minutes=10)).isoformat()
        stale_beat = (self.clock.current - timedelta(seconds=120)).isoformat()
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected, last_reconcile_at) "
                "VALUES (1, ?, ?, '987654321', 3, '2.0.0', 1, ?)",
                (started, stale_beat, started),
            )

        self._login()
        api_resp = self.client.get("/api/status")
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.json()
        self.assertTrue(data["heartbeat_stale"])
        self.assertEqual(data["heartbeat_age_seconds"], 120.0)
        self.assertEqual(data["guild_id"], "987654321")
        self.assertEqual(data["command_count"], 3)
        self.assertTrue(data["gateway_connected"])

        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 200)
        self.assertIn('<meta http-equiv="refresh" content="10">', dash.text)
        self.assertIn("badge-stale", dash.text)
        self.assertIn("stale", dash.text)

        # Fresh heartbeat clears stale badge.
        fresh_beat = (self.clock.current - timedelta(seconds=10)).isoformat()
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE bot_status SET last_beat_at = ? WHERE id = 1",
                (fresh_beat,),
            )
        api_fresh = self.client.get("/api/status").json()
        self.assertFalse(api_fresh["heartbeat_stale"])
        dash_fresh = self.client.get("/")
        self.assertNotIn("badge-stale", dash_fresh.text)

    def test_healthz_read_only_200_and_503_when_missing_or_behind(self) -> None:
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok", "db": True})

        # Missing DB path returns 503 with reason and does not create the file.
        missing_db = Path(self._tmpdir.name) / "missing.db"
        missing_cfg = Config(
            env="test",
            db_path=missing_db,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            admin_password_hash=Secret(self.password_hash),
            session_secret=Secret(self.session_secret),
        )
        missing_app = self._create_app(missing_cfg, self.conn, now_fn=self.clock)
        with TestClient(missing_app) as missing_client:
            unhealthy = missing_client.get("/healthz")
            self.assertEqual(unhealthy.status_code, 503)
            payload = unhealthy.json()
            self.assertEqual(payload["status"], "error")
            self.assertFalse(payload["db"])
            self.assertTrue(payload.get("reason"))
        self.assertFalse(missing_db.exists())

        # Schema version behind returns 503 with reason and does NOT apply migrations.
        partial_migrations = Path(self._tmpdir.name) / "partial_migrations"
        partial_migrations.mkdir()
        with default_migrations_dir() as pkg_dir:
            shutil.copy2(pkg_dir / "001_foundation.sql", partial_migrations / "001_foundation.sql")
        behind_db = Path(self._tmpdir.name) / "behind.db"
        behind_conn = self._connect_panel(behind_db)
        try:
            migrate(behind_conn, partial_migrations)
            self.assertEqual(current_version(behind_conn), 1)
        finally:
            behind_conn.close()

        behind_cfg = Config(
            env="test",
            db_path=behind_db,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            admin_password_hash=Secret(self.password_hash),
            session_secret=Secret(self.session_secret),
        )
        behind_app = self._create_app(behind_cfg, self.conn, now_fn=self.clock)
        with TestClient(behind_app) as behind_client:
            behind_resp = behind_client.get("/healthz")
            self.assertEqual(behind_resp.status_code, 503)
            behind_payload = behind_resp.json()
            self.assertEqual(behind_payload["status"], "error")
            self.assertIn("behind", behind_payload["reason"])

        verify_conn = sqlite3.connect(behind_db)
        try:
            self.assertEqual(current_version(verify_conn), 1)
            table_row = verify_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'admin_sessions'"
            ).fetchone()
            self.assertIsNone(table_row)
        finally:
            verify_conn.close()

    def test_body_size_limit_static_traversal_and_request_logging(self) -> None:
        # Static CSS served; traversal rejected.
        css = self.client.get("/static/style.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.headers["content-type"])
        traversal = self.client.get("/static/../app.py", follow_redirects=False)
        self.assertIn(traversal.status_code, (303, 404))

        # Request > 512KB rejected with 413.
        oversized = self.client.post(
            "/login",
            content=b"password=" + (b"a" * (512 * 1024 + 1024)),
            headers={"content-type": "application/x-www-form-urlencoded"},
            follow_redirects=False,
        )
        self.assertEqual(oversized.status_code, 413)

        # Request logger records method, path, status, duration and never logs form values.
        buf = io.StringIO()
        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        try:
            configure_logging("INFO", stream=buf)
            secret_pw = "super-sensitive-password-value"
            self.client.post("/login", data={"password": secret_pw}, follow_redirects=False)
        finally:
            root.handlers.clear()
            for h in orig_handlers:
                root.addHandler(h)
            root.setLevel(orig_level)

        log_output = buf.getvalue()
        self.assertNotIn(secret_pw, log_output)
        self.assertNotIn(self.password_hash, log_output)
        records = [json.loads(line) for line in log_output.strip().splitlines() if line.strip()]
        http_logs = [r for r in records if r.get("logger") == "aibot.panel.http"]
        self.assertTrue(http_logs)
        self.assertEqual(http_logs[-1]["method"], "POST")
        self.assertEqual(http_logs[-1]["path"], "/login")
        self.assertEqual(http_logs[-1]["status"], 401)
        self.assertIn("duration_ms", http_logs[-1])


if __name__ == "__main__":
    unittest.main()
