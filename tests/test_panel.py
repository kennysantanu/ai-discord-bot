"""End-to-end tests for the FastAPI admin panel using Starlette TestClient."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import html
from html.parser import HTMLParser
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
    import httpx
    import fastapi  # noqa: F401
    from fastapi.routing import APIRoute
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ModuleNotFoundError:
    HAS_FASTAPI = False
    APIRoute = None  # type: ignore[assignment,misc]
    TestClient = None  # type: ignore[assignment,misc]
    httpx = None  # type: ignore[assignment]

from aibot.core import registry
from aibot.core.config import Config, Secret, load_config
from aibot.core.db import transaction
from aibot.core.logging import configure_logging
from aibot.core.manifest import FeatureManifest
from aibot.core.migrate import current_version, default_migrations_dir, migrate
from aibot.core.registry import MANIFESTS, REQUIRED_INTENTS, seed_features
from aibot.panel.auth import (
    PANEL_ACTOR,
    PROD_SESSION_COOKIE_NAME,
    SESSION_IDLE_TTL,
    SESSION_SECRET_CONFIG_KEY,
    SETTINGS_PASSWORD_ACCOUNT,
    SETTINGS_PASSWORD_MAX_FAILURES,
    create_credential,
    create_session,
    get_credential_hash,
    hash_session_token,
    needs_setup,
    record_login_failure,
    session_cookie_name,
    set_credential,
    setup_cookie_name,
    verify_credential,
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


class _ShellHTMLInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.html_classes: set[str] = set()
        self.has_sidebar = False
        self.has_sidebar_close = False
        self.has_menu_toggle = False
        self.has_skip_link = False
        self.has_main = False
        self.app_js_deferred = False
        self.inline_script_count = 0
        self.nav_hrefs: list[str] = []
        self.active_nav_hrefs: list[str] = []
        self.td_data_labels: list[str | None] = []
        self.table_wrap_attrs: list[tuple[str | None, str | None, str | None]] = []
        self.tables_outside_wrap = 0
        self._in_sidebar = False
        self._in_sidebar_nav = False
        self._table_wrap_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if tag == "html":
            self.html_classes = classes
        elif tag == "aside" and attr_map.get("id") == "sidebar" and "sidebar" in classes:
            self.has_sidebar = True
            self._in_sidebar = True
        elif (
            tag == "button"
            and self._in_sidebar
            and "sidebar-close" in classes
            and attr_map.get("aria-label") == "Close navigation"
        ):
            self.has_sidebar_close = True
        elif tag == "button" and "menu-toggle" in classes:
            if (
                attr_map.get("aria-controls") == "sidebar"
                and attr_map.get("aria-expanded") == "false"
            ):
                self.has_menu_toggle = True
        elif tag == "a" and "skip-link" in classes and attr_map.get("href") == "#main":
            self.has_skip_link = True
        elif tag == "main" and attr_map.get("id") == "main":
            self.has_main = True
        elif tag == "script":
            if attr_map.get("src") == "/static/app.js" and "defer" in attr_map:
                self.app_js_deferred = True
            elif not attr_map.get("src"):
                self.inline_script_count += 1
        elif tag == "nav" and "sidebar-nav" in classes:
            self._in_sidebar_nav = True
        elif tag == "a" and self._in_sidebar_nav:
            href = attr_map.get("href") or ""
            self.nav_hrefs.append(href)
            if attr_map.get("aria-current") == "page":
                self.active_nav_hrefs.append(href)
        elif tag == "div" and "table-wrap" in classes:
            self._table_wrap_depth += 1
            self.table_wrap_attrs.append(
                (
                    attr_map.get("tabindex"),
                    attr_map.get("role"),
                    attr_map.get("aria-label"),
                )
            )
        elif tag == "table":
            if self._table_wrap_depth == 0:
                self.tables_outside_wrap += 1
        elif tag == "td":
            self.td_data_labels.append(attr_map.get("data-label"))

    def handle_endtag(self, tag: str) -> None:
        if tag == "aside" and self._in_sidebar:
            self._in_sidebar = False
        elif tag == "nav" and self._in_sidebar_nav:
            self._in_sidebar_nav = False
        elif tag == "div" and self._table_wrap_depth > 0:
            self._table_wrap_depth -= 1


def _inspect_html(html: str) -> _ShellHTMLInspector:
    parser = _ShellHTMLInspector()
    parser.feed(html)
    return parser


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
        create_credential(
            self.conn,
            self.password,
            actor=PANEL_ACTOR,
            n=1024,
            r=8,
            p=1,
        )
        self.password_hash = get_credential_hash(self.conn) or ""
        with transaction(self.conn):
            self.conn.execute("DELETE FROM audit_log")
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
            session_secret=Secret(self.session_secret),
        )
        self.cookie_name = session_cookie_name(self.config.env, self.session_secret)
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
        self.assertEqual(resp.headers["location"], "/?notice=signed-in")
        page = c.get(resp.headers["location"])
        self.assertEqual(page.status_code, 200)
        return _extract_csrf(page.text)

    def test_panel_starts_without_env_secrets_and_persists_session_secret(self) -> None:
        import uvicorn
        from aibot.panel.runner import run_panel

        fresh_db = Path(self._tmpdir.name) / "fresh_secret.db"
        fresh_conn = self._connect_panel(fresh_db)
        try:
            migrate(fresh_conn)
            seed_features(fresh_conn, MANIFESTS)

            # Provided env session secret wins and is never written to config.
            env_cfg = Config(
                env="test",
                db_path=fresh_db,
                guild_id=None,
                discord_token=None,
                log_level="INFO",
                session_secret=Secret("provided-env-secret-value"),
            )
            self._create_app(env_cfg, fresh_conn, now_fn=self.clock)
            self.assertIsNone(
                fresh_conn.execute(
                    "SELECT value_json FROM config WHERE key = ?",
                    (SESSION_SECRET_CONFIG_KEY,),
                ).fetchone()
            )

            # Absent env generates once, logs generation + setup warning, and persists across restarts.
            no_secret_cfg = Config(
                env="test",
                db_path=fresh_db,
                guild_id=None,
                discord_token=None,
                log_level="INFO",
                session_secret=None,
            )
            buf = io.StringIO()
            root = logging.getLogger()
            orig_handlers = list(root.handlers)
            orig_level = root.level
            try:
                configure_logging("INFO", stream=buf)
                app1 = self._create_app(no_secret_cfg, fresh_conn, now_fn=self.clock)
            finally:
                root.handlers.clear()
                for h in orig_handlers:
                    root.addHandler(h)
                root.setLevel(orig_level)

            row1 = fresh_conn.execute(
                "SELECT value_json FROM config WHERE key = ?",
                (SESSION_SECRET_CONFIG_KEY,),
            ).fetchone()
            self.assertIsNotNone(row1)
            generated_secret = json.loads(row1["value_json"])
            self.assertEqual(len(bytes.fromhex(generated_secret)), 32)
            self.assertNotIn(generated_secret, buf.getvalue())
            records = [
                json.loads(line)
                for line in buf.getvalue().strip().splitlines()
                if line.strip()
            ]
            self.assertTrue(
                any("generated" in r.get("msg", "").lower() for r in records),
                msg=f"expected generated log, got: {records}",
            )
            self.assertTrue(
                any(r.get("level") == "WARNING" and "setup" in r.get("msg", "").lower() for r in records),
                msg=f"expected setup warning log, got: {records}",
            )

            # Complete setup on app1, then restart app2 without env secret: session stays valid.
            generated_cookie_name = session_cookie_name(no_secret_cfg.env, generated_secret)
            with TestClient(app1) as client1:
                get_setup = client1.get("/setup")
                self.assertEqual(get_setup.status_code, 200)
                setup_csrf = _extract_csrf(get_setup.text)
                done = client1.post(
                    "/setup",
                    data={
                        "csrf_token": setup_csrf,
                        "password": "persisted-session-pw-1",
                        "confirm": "persisted-session-pw-1",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(done.status_code, 303)
                session_cookie = client1.cookies.get(generated_cookie_name)
                self.assertTrue(session_cookie)

            app2 = self._create_app(no_secret_cfg, fresh_conn, now_fn=self.clock)
            row2 = fresh_conn.execute(
                "SELECT value_json FROM config WHERE key = ?",
                (SESSION_SECRET_CONFIG_KEY,),
            ).fetchone()
            self.assertEqual(json.loads(row2["value_json"]), generated_secret)
            with TestClient(app2) as client2:
                client2.cookies.set(generated_cookie_name, session_cookie)
                self.assertEqual(client2.get("/api/status").status_code, 200)

            # run_panel starts cleanly with no env secrets.
            ran: dict[str, bool] = {}

            class _FakeServer:
                def __init__(self, _uv_cfg: uvicorn.Config) -> None:
                    pass

                def run(self) -> None:
                    ran["ok"] = True

            with mock.patch.object(uvicorn, "Server", _FakeServer):
                self.assertEqual(run_panel(no_secret_cfg, fresh_conn), 0)
            self.assertTrue(ran.get("ok"))
        finally:
            fresh_conn.close()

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
                    "import aibot.__main__, aibot.panel.auth, aibot.panel.reaction_roles, aibot.panel.app, aibot.panel.runner; "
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
        self.assertEqual(ok.headers["location"], "/?notice=signed-in")
        self.assertEqual(self.sleeps[-1], 4.0)
        set_cookie = ok.headers.get("set-cookie", "")
        test_cookie_name = session_cookie_name("test", self.session_secret)
        prod_cookie_name = session_cookie_name("prod", self.session_secret)
        self.assertIn(f"{test_cookie_name}=", set_cookie)
        self.assertNotIn(f"{PROD_SESSION_COOKIE_NAME}", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)
        self.assertIn("Path=/", set_cookie)
        self.assertNotIn("Secure", set_cookie)  # env="test" -> no Secure flag
        self.assertNotIn("Domain=", set_cookie)

        # Verify __Host-aibot_session_<suffix> with Secure, Path=/, no Domain when AIBOT_ENV=prod.
        prod_cfg = Config(
            env="prod",
            db_path=self.db_path,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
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
            self.assertIn(f"{prod_cookie_name}=", prod_cookie)
            self.assertIn("Secure", prod_cookie)
            self.assertIn("Path=/", prod_cookie)
            self.assertIn("HttpOnly", prod_cookie)
            self.assertIn("SameSite=lax", prod_cookie)
            self.assertNotIn("Domain=", prod_cookie)
            self.assertEqual(prod_client.get("/api/status").status_code, 200)

        # Dev cookie name is not accepted by prod app.
        with TestClient(prod_app, base_url="https://testserver") as wrong_cookie_client:
            wrong_cookie_client.cookies.set(test_cookie_name, "not-a-prod-cookie")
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
        self.assertEqual(out.headers["location"], "/login?notice=signed-out")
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

        # Busy DB while writing CSRF audit on an authenticated route returns 503, not 500.
        import aibot.panel.app as app_mod

        with mock.patch.object(
            app_mod,
            "transaction",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            busy_resp = self.client.post(
                "/features/deadlock",
                data={"desired": "1", "csrf_token": "0" * 32},
                follow_redirects=False,
            )
        self.assertEqual(busy_resp.status_code, 503)
        self.assertIn("unavailable", busy_resp.text.lower())
        self.assertNotIn("Traceback", busy_resp.text)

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

            # Happy path: chat starts default_enabled=False, so toggle on -> revision 1 + 1 audit row.
            resp = client.post(
                "/features/chat",
                data={"csrf_token": csrf, "desired": "1"},
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 303)
            row = self.conn.execute(
                "SELECT desired, revision, status FROM features WHERE key = 'chat'"
            ).fetchone()
            self.assertEqual(row["desired"], 1)
            self.assertEqual(row["revision"], 1)
            self.assertEqual(row["status"], "pending")

            audits = self.conn.execute("SELECT * FROM audit_log").fetchall()
            self.assertEqual(len(audits), 1)
            self.assertEqual(audits[0]["actor"], "admin")
            self.assertEqual(audits[0]["action"], "feature.set")
            self.assertEqual(audits[0]["target"], "chat")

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
                    data={"csrf_token": csrf, "desired": "1"},
                    follow_redirects=False,
                )
        finally:
            self.conn.set_trace_callback(None)

        self.assertEqual(resp.status_code, 303)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][1], "deadlock")
        self.assertEqual(calls[0][0][2], True)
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
                data={"csrf_token": csrf, "desired": "1"},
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
        exempt_paths = {
            "/login",
            "/setup",
            "/healthz",
            "/static/style.css",
            "/static/app.js",
            "/static/settings.js",
        }

        # Once configured, /setup returns 404 for GET and 403 for POST.
        self.assertEqual(self.client.get("/setup", follow_redirects=False).status_code, 404)
        self.assertEqual(self.client.post("/setup", data={}, follow_redirects=False).status_code, 403)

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
                for path in ("/", "/api/status", "/features", "/persona", "/audit", "/settings"):
                    r = client.get(path)
                    self.assertEqual(r.status_code, 200)
                    self.assertNotIn(canary, r.text)
                self.assertEqual(
                    client.post(
                        "/features/deadlock",
                        data={"csrf_token": csrf, "desired": "1"},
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
        self.assertNotIn('http-equiv="refresh"', dash.text.lower())
        self.assertIn('id="status-refresh"', dash.text)
        self.assertIn('id="status-updated"', dash.text)
        self.assertIn("Updated ", dash.text)
        self.assertIn("badge-stale", dash.text)
        self.assertIn("stale", dash.text)
        self.assertIn("987654321", dash.text)
        self.assertIn("2.0.0", dash.text)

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

    def test_dashboard_live_targets_no_meta_refresh_and_js_contract(self) -> None:
        self._login()

        # Verify no page emits a meta refresh tag.
        for path in ("/", "/features", "/persona", "/audit", "/settings"):
            with self.subTest(meta_refresh_check=path):
                page = self.client.get(path)
                self.assertEqual(page.status_code, 200)
                self.assertNotIn('http-equiv="refresh"', page.text.lower())

        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 200)

        required_ids = [
            "dashboard-live",
            "status-heartbeat-age",
            "status-heartbeat-badge",
            "status-last-beat",
            "status-gateway-badge",
            "status-guild",
            "status-command-count",
            "status-last-reconcile",
            "status-version",
            "status-uptime",
            "status-features-applied",
            "status-features-pending",
            "status-features-disabled",
            "status-features-failed",
            "status-updated",
            "status-announce",
            "status-refresh",
        ]
        for elem_id in required_ids:
            with self.subTest(dashboard_id=elem_id):
                self.assertIn(f'id="{elem_id}"', dash.text)

        # Dedicated live region exists for state changes while the per-second Updated line stays outside any live region.
        self.assertRegex(
            dash.text,
            r'<div[^>]+id="status-announce"[^>]+role="status"[^>]+aria-live="polite"',
        )

        class _LiveRegionChecker(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.live_depth = 0
                self.updated_inside_live = False
                self.updated_has_live_attr = False
                self.announce_found = False

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = dict(attrs)
                is_live = bool(attr_map.get("aria-live") or attr_map.get("role") == "status")
                if attr_map.get("id") == "status-announce" and attr_map.get("role") == "status" and attr_map.get("aria-live") == "polite":
                    self.announce_found = True
                if attr_map.get("id") == "status-updated":
                    if self.live_depth > 0:
                        self.updated_inside_live = True
                    if is_live:
                        self.updated_has_live_attr = True
                if is_live:
                    self.live_depth += 1

            def handle_endtag(self, tag: str) -> None:
                if self.live_depth > 0 and tag in ("div", "span", "p", "section"):
                    self.live_depth -= 1

        live_checker = _LiveRegionChecker()
        live_checker.feed(dash.text)
        self.assertTrue(live_checker.announce_found)
        self.assertFalse(live_checker.updated_inside_live)
        self.assertFalse(live_checker.updated_has_live_attr)

        # Refresh control is a real link to "/" for no-JS fallback.
        self.assertRegex(dash.text, r'<a[^>]+id="status-refresh"[^>]+href="/"')

        # Server-side fallback values render cleanly when bot_status is absent.
        self.assertIn("no heartbeat recorded", dash.text)
        self.assertIn("Guild: not set", dash.text)
        self.assertIn("Last reconcile: not yet", dash.text)
        self.assertIn("Uptime: unknown", dash.text)

        # app.js references every dashboard target id, never writes innerHTML, never uses
        # location.assign or aria-busy, announces state transitions, bumps requestSeq when hidden,
        # and sets X-Panel-Poll only for automatic (non-manual) polls.
        app_js = self.client.get("/static/app.js")
        self.assertEqual(app_js.status_code, 200)
        for elem_id in required_ids:
            with self.subTest(app_js_id=elem_id):
                self.assertIn(f'"{elem_id}"', app_js.text)
        self.assertNotIn("innerHTML", app_js.text)
        self.assertNotIn("location.assign", app_js.text)
        dash_start = app_js.text.index('getElementById("dashboard-live")')
        features_start = app_js.text.index('querySelector("[data-features-list]")')
        dashboard_js_block = app_js.text[dash_start:features_start]
        self.assertNotIn("aria-busy", dashboard_js_block)
        self.assertIn("Status updates paused, retrying", app_js.text)
        self.assertIn("Status updates resumed", app_js.text)
        self.assertIn("Session expired. ", app_js.text)
        self.assertIn('"/login"', app_js.text)
        self.assertRegex(
            app_js.text,
            r'if\s*\(\s*!isManual\s*\)\s*\{\s*headers\["X-Panel-Poll"\]\s*=\s*"1";\s*\}',
        )
        self.assertEqual(app_js.text.count("X-Panel-Poll"), 1)
        self.assertRegex(
            app_js.text,
            r'refreshBtn\.addEventListener\("click"[\s\S]*?fetchStatus\(true\)',
        )
        self.assertRegex(
            app_js.text,
            r'if\s*\(\s*document\.hidden\s*\)\s*\{[\s\S]*?requestSeq\s*\+=\s*1;[\s\S]*?inFlight\s*=\s*false;',
        )

    def test_api_status_401_when_signed_out_and_poll_idle_expiry(self) -> None:
        # Signed out (never logged in): /api/status returns 401 JSON with or without poll header.
        for headers in ({}, {"X-Panel-Poll": "1"}):
            with self.subTest(unauth_headers=headers):
                resp = self.client.get("/api/status", headers=headers, follow_redirects=False)
                self.assertEqual(resp.status_code, 401)
                self.assertEqual(resp.json(), {"detail": "unauthorized"})

        # Login then logout: /api/status returns 401 JSON again.
        csrf = self._login()
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        logout_resp = self.client.post(
            "/logout",
            data={"csrf_token": csrf},
            follow_redirects=False,
        )
        self.assertEqual(logout_resp.status_code, 303)
        for headers in ({}, {"X-Panel-Poll": "1"}):
            with self.subTest(signed_out_headers=headers):
                resp = self.client.get("/api/status", headers=headers, follow_redirects=False)
                self.assertEqual(resp.status_code, 401)
                self.assertEqual(resp.json(), {"detail": "unauthorized"})

        # Polling with X-Panel-Poll: 1 for longer than idle timeout expires the session.
        self._login()
        initial_seen = self.conn.execute(
            "SELECT last_seen_at FROM admin_sessions"
        ).fetchone()["last_seen_at"]
        for step_minutes in (30, 30, 30, 29):
            self.clock.advance(minutes=step_minutes)
            poll = self.client.get("/api/status", headers={"X-Panel-Poll": "1"})
            self.assertEqual(poll.status_code, 200)
            current_seen = self.conn.execute(
                "SELECT last_seen_at FROM admin_sessions"
            ).fetchone()["last_seen_at"]
            self.assertEqual(current_seen, initial_seen)

        # At 120 minutes (SESSION_IDLE_TTL) of poll-only traffic, the session expires.
        self.clock.advance(minutes=1)
        expired_poll = self.client.get("/api/status", headers={"X-Panel-Poll": "1"})
        self.assertEqual(expired_poll.status_code, 401)
        self.assertEqual(expired_poll.json(), {"detail": "unauthorized"})

        # A manual fetch (no X-Panel-Poll header) before idle expiry keeps the session alive.
        self._login()
        fresh_seen = self.conn.execute(
            "SELECT last_seen_at FROM admin_sessions"
        ).fetchone()["last_seen_at"]
        self.clock.advance(minutes=60)
        self.assertEqual(
            self.client.get("/api/status", headers={"X-Panel-Poll": "1"}).status_code,
            200,
        )
        self.assertEqual(
            self.conn.execute("SELECT last_seen_at FROM admin_sessions").fetchone()["last_seen_at"],
            fresh_seen,
        )

        # Manual fetch at +90m refreshes last_seen_at.
        self.clock.advance(minutes=30)
        manual = self.client.get("/api/status")
        self.assertEqual(manual.status_code, 200)
        refreshed_seen = self.conn.execute(
            "SELECT last_seen_at FROM admin_sessions"
        ).fetchone()["last_seen_at"]
        self.assertNotEqual(refreshed_seen, fresh_seen)

        # At +150m (past original 2h window, 60m after manual fetch), polls still succeed.
        self.clock.advance(minutes=60)
        self.assertEqual(
            self.client.get("/api/status", headers={"X-Panel-Poll": "1"}).status_code,
            200,
        )

        # At +210m (2h after the manual fetch), poll-only traffic expires the session.
        self.clock.advance(minutes=60)
        final_poll = self.client.get("/api/status", headers={"X-Panel-Poll": "1"})
        self.assertEqual(final_poll.status_code, 401)
        self.assertEqual(SESSION_IDLE_TTL, timedelta(hours=2))

    def test_audit_filters_wildcards_empty_states_details_and_escaping(self) -> None:
        # Unauthenticated requests with query params still redirect to /login.
        unauth = self.client.get("/audit?action=feature.set&page=2", follow_redirects=False)
        self.assertEqual(unauth.status_code, 303)
        self.assertEqual(unauth.headers["location"], "/login")

        self._login()

        # Empty table renders "no audit events yet" even when filters are supplied.
        for empty_params in ({}, {"action": "feature.set", "target": "deadlock"}):
            with self.subTest(empty_params=empty_params):
                empty_resp = self.client.get("/audit", params=empty_params)
                self.assertEqual(empty_resp.status_code, 200)
                self.assertIn("Showing 0-0 of 0 within the last 100 events", empty_resp.text)
                self.assertIn("no audit events yet", empty_resp.text.lower())
                self.assertNotIn("no events match these filters", empty_resp.text.lower())

        seed_rows = [
            ("2026-12-06T10:00:00+00:00", "admin", "feature.set", "deadlock", '{"desired":true}'),
            ("2026-12-06T10:01:00+00:00", "admin", "feature.set", "welcome", '{"desired":false}'),
            ("2026-12-06T10:02:00+00:00", "admin", "persona.save", "persona", '{"name":"Arky"}'),
            ("2026-12-06T10:03:00+00:00", "admin", "rate_100%", "pct%target", '{"rate":100}'),
            ("2026-12-06T10:04:00+00:00", "admin", "under_score", "a_b_target", '{"kind":"underscore"}'),
            ("2026-12-06T10:05:00+00:00", "admin", "underXscore", "aXb_target", '{"kind":"letter"}'),
            (
                "2026-12-06T10:06:00+00:00",
                "admin",
                "xss.<script>alert(1)</script>",
                "tgt<b>bold</b>",
                '{"raw":"<script>evil()</script>"}',
            ),
        ]
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT INTO audit_log (at, actor, action, target, change_json) VALUES (?, ?, ?, ?, ?)",
                seed_rows,
            )

        # GET /audit needs no CSRF token and puts change_json inside <details> with hidden event context.
        all_resp = self.client.get("/audit")
        self.assertEqual(all_resp.status_code, 200)
        self.assertIn("Showing 1-7 of 7 within the last 100 events", all_resp.text)
        self.assertRegex(
            all_resp.text,
            r'<details[^>]*>\s*<summary>View change<span class="visually-hidden"> for event \d+</span></summary>\s*<pre>',
        )
        # All HTML-sensitive values are escaped.
        self.assertNotIn("<script>alert(1)</script>", all_resp.text)
        self.assertNotIn("<script>evil()</script>", all_resp.text)
        self.assertNotIn("tgt<b>bold</b>", all_resp.text)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", all_resp.text)

        # Filter values containing '"' and '<' round-trip escaped in the form inputs.
        escaped_filter = self.client.get(
            "/audit",
            params={"action": '"foo<bar>', "target": 'baz"<qux>'},
        )
        self.assertEqual(escaped_filter.status_code, 200)
        self.assertNotIn('"foo<bar>', escaped_filter.text)
        self.assertNotIn('baz"<qux>', escaped_filter.text)
        self.assertIn('name="action" value="&#34;foo&lt;bar&gt;"', escaped_filter.text)
        self.assertIn('name="target" value="baz&#34;&lt;qux&gt;"', escaped_filter.text)

        # Filter by action (case-insensitive).
        by_action = self.client.get("/audit", params={"action": "FEATURE.SET"})
        self.assertEqual(by_action.status_code, 200)
        self.assertIn("Showing 1-2 of 2 within the last 100 events", by_action.text)
        self.assertIn("<code>deadlock</code>", by_action.text)
        self.assertIn("<code>welcome</code>", by_action.text)
        self.assertNotIn("<code>persona.save</code>", by_action.text)

        # Filter by target (case-insensitive).
        by_target = self.client.get("/audit", params={"target": "DeAdLoCk"})
        self.assertEqual(by_target.status_code, 200)
        self.assertIn("Showing 1-1 of 1 within the last 100 events", by_target.text)
        self.assertIn("<code>deadlock</code>", by_target.text)
        self.assertNotIn("<code>welcome</code>", by_target.text)

        # Combined action + target filter.
        combined = self.client.get("/audit", params={"action": "feature", "target": "wel"})
        self.assertEqual(combined.status_code, 200)
        self.assertIn("Showing 1-1 of 1 within the last 100 events", combined.text)
        self.assertIn("<code>welcome</code>", combined.text)
        self.assertNotIn("<code>deadlock</code>", combined.text)

        # No-match filter renders filtered empty state with Clear link.
        no_match = self.client.get("/audit", params={"action": "does.not.exist"})
        self.assertEqual(no_match.status_code, 200)
        self.assertIn("Showing 0-0 of 0 within the last 100 events", no_match.text)
        self.assertIn("no events match these filters", no_match.text.lower())
        self.assertIn('href="/audit"', no_match.text)

        # Wildcard '%' is treated literally, matching only rows containing '%'.
        pct = self.client.get("/audit", params={"action": "%"})
        self.assertEqual(pct.status_code, 200)
        self.assertIn("Showing 1-1 of 1 within the last 100 events", pct.text)
        self.assertIn("<code>rate_100%</code>", pct.text)
        self.assertNotIn("<code>feature.set</code>", pct.text)

        # Wildcard '_' is treated literally, not matching 'underXscore'.
        underscore = self.client.get("/audit", params={"action": "under_score"})
        self.assertEqual(underscore.status_code, 200)
        self.assertIn("Showing 1-1 of 1 within the last 100 events", underscore.text)
        self.assertIn("<code>under_score</code>", underscore.text)
        self.assertNotIn("<code>underXscore</code>", underscore.text)

    def test_audit_pagination_clamping_window_and_filter_links(self) -> None:
        self._login()

        # Seed 100 rows: rows 1..60 have action='alpha.event'/target='svc-a', rows 61..100 have action='beta.event'/target='svc-b'.
        rows = []
        for idx in range(1, 101):
            action = "alpha.event" if idx <= 60 else "beta.event"
            target = "svc-a" if idx <= 60 else "svc-b"
            rows.append(
                (
                    f"2026-12-06T12:00:{idx % 60:02d}+00:00",
                    "admin",
                    action,
                    target,
                    json.dumps({"seq": idx}),
                )
            )
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT INTO audit_log (at, actor, action, target, change_json) VALUES (?, ?, ?, ?, ?)",
                rows,
            )

        # 100 rows -> 4 pages of 25 ordered by id DESC.
        p1 = self.client.get("/audit")
        self.assertEqual(p1.status_code, 200)
        self.assertIn("Showing 1-25 of 100 within the last 100 events", p1.text)
        self.assertIn("Page 1 of 4", p1.text)
        self.assertIn("{&#34;seq&#34;: 100}", p1.text)
        self.assertIn("{&#34;seq&#34;: 76}", p1.text)
        self.assertNotIn("{&#34;seq&#34;: 75}", p1.text)

        # Page 2 shows rows 26-50 (seq 75 down to 51).
        p2 = self.client.get("/audit", params={"page": "2"})
        self.assertEqual(p2.status_code, 200)
        self.assertIn("Showing 26-50 of 100 within the last 100 events", p2.text)
        self.assertIn("Page 2 of 4", p2.text)
        self.assertIn("{&#34;seq&#34;: 75}", p2.text)
        self.assertIn("{&#34;seq&#34;: 51}", p2.text)
        self.assertNotIn("{&#34;seq&#34;: 76}", p2.text)
        self.assertNotIn("{&#34;seq&#34;: 50}", p2.text)

        # Page 0 clamps to page 1.
        p0 = self.client.get("/audit", params={"page": "0"})
        self.assertEqual(p0.status_code, 200)
        self.assertIn("Showing 1-25 of 100 within the last 100 events", p0.text)
        self.assertIn("Page 1 of 4", p0.text)

        # Page 999 clamps to last page (4).
        p999 = self.client.get("/audit", params={"page": "999"})
        self.assertEqual(p999.status_code, 200)
        self.assertIn("Showing 76-100 of 100 within the last 100 events", p999.text)
        self.assertIn("Page 4 of 4", p999.text)
        self.assertIn("{&#34;seq&#34;: 25}", p999.text)
        self.assertIn("{&#34;seq&#34;: 1}", p999.text)

        # Non-numeric, negative, and very long (>4300 digit) page values fall back / clamp cleanly.
        for bad_page in ("abc", "1.5", "", "NaN", "-1", "-999", "9" * 5000, "-" + "9" * 5000):
            with self.subTest(bad_page=bad_page[:20]):
                pbad = self.client.get("/audit", params={"page": bad_page})
                self.assertEqual(pbad.status_code, 200)
                self.assertIn("Page 1 of 4", pbad.text)
                self.assertIn("Showing 1-25 of 100 within the last 100 events", pbad.text)

        # Very large valid numeric page value clamps to the last page.
        huge_page = self.client.get("/audit", params={"page": "9" * 100})
        self.assertEqual(huge_page.status_code, 200)
        self.assertIn("Page 4 of 4", huge_page.text)
        self.assertIn("Showing 76-100 of 100 within the last 100 events", huge_page.text)

        # Filtered pagination: 60 alpha.event rows -> 3 pages, Prev/Next preserve action and target.
        fp2 = self.client.get(
            "/audit",
            params={"action": "alpha.event", "target": "svc-a", "page": "2"},
        )
        self.assertEqual(fp2.status_code, 200)
        self.assertIn("Showing 26-50 of 60 within the last 100 events", fp2.text)
        self.assertIn("Page 2 of 3", fp2.text)
        self.assertIn('href="/audit?action=alpha.event&amp;target=svc-a&amp;page=1"', fp2.text)
        self.assertIn('href="/audit?action=alpha.event&amp;target=svc-a&amp;page=3"', fp2.text)

        # Adding 10 newer rows pushes the oldest 10 rows outside the 100-row window.
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT INTO audit_log (at, actor, action, target, change_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        "2026-12-06T12:05:00+00:00",
                        "admin",
                        "gamma.event",
                        "svc-g",
                        json.dumps({"seq": 100 + i}),
                    )
                    for i in range(1, 11)
                ],
            )
        windowed = self.client.get("/audit", params={"action": "alpha.event"})
        self.assertEqual(windowed.status_code, 200)
        # Rows 1..10 (alpha.event) fell outside the newest 100 rows, leaving 50 alpha.event rows.
        self.assertIn("Showing 1-25 of 50 within the last 100 events", windowed.text)
        self.assertIn("Page 1 of 2", windowed.text)

        # Special query characters '&' and '#' survive pagination links intact.
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT INTO audit_log (at, actor, action, target, change_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        "2026-12-06T12:06:00+00:00",
                        "admin",
                        "feat&a#1",
                        "tgt&b#2",
                        json.dumps({"special_seq": i}),
                    )
                    for i in range(1, 31)
                ],
            )
        sp1 = self.client.get("/audit", params={"action": "feat&a#1", "target": "tgt&b#2"})
        self.assertEqual(sp1.status_code, 200)
        self.assertIn("Showing 1-25 of 30 within the last 100 events", sp1.text)
        self.assertIn("Page 1 of 2", sp1.text)
        next_match = re.search(r'<a href="([^"]+)" class="btn btn-secondary">Next</a>', sp1.text)
        self.assertIsNotNone(next_match)
        assert next_match is not None
        next_href = html.unescape(next_match.group(1))
        self.assertIn("%26", next_href)
        self.assertIn("%23", next_href)
        self.assertNotIn("#", next_href)

        sp2 = self.client.get(next_href)
        self.assertEqual(sp2.status_code, 200)
        self.assertIn("Showing 26-30 of 30 within the last 100 events", sp2.text)
        self.assertIn("Page 2 of 2", sp2.text)
        self.assertIn('name="action" value="feat&amp;a#1"', sp2.text)
        self.assertIn('name="target" value="tgt&amp;b#2"', sp2.text)
        prev_match = re.search(r'<a href="([^"]+)" class="btn btn-secondary">Prev</a>', sp2.text)
        self.assertIsNotNone(prev_match)
        assert prev_match is not None
        prev_href = html.unescape(prev_match.group(1))
        self.assertNotIn("#", prev_href)
        sp1_back = self.client.get(prev_href)
        self.assertEqual(sp1_back.status_code, 200)
        self.assertIn("Page 1 of 2", sp1_back.text)

    def test_audit_busy_db_returns_503_with_retry_link(self) -> None:
        import aibot.panel.app as app_mod

        self._login()
        with mock.patch.object(
            app_mod,
            "_query_audit_page",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            plain = self.client.get("/audit")
            self.assertEqual(plain.status_code, 503)
            self.assertIn("Audit log temporarily unavailable", plain.text)
            self.assertIn('href="/audit"', plain.text)
            self.assertIn(">Retry</a>", plain.text)
            self.assertNotIn("Traceback", plain.text)

            filtered = self.client.get(
                "/audit",
                params={"action": "feature.set", "target": "deadlock", "page": "2"},
            )
            self.assertEqual(filtered.status_code, 503)
            self.assertIn("Audit log temporarily unavailable", filtered.text)
            self.assertIn(
                'href="/audit?action=feature.set&amp;target=deadlock&amp;page=2"',
                filtered.text,
            )
            self.assertIn(">Retry</a>", filtered.text)
            self.assertNotIn("Traceback", filtered.text)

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
        # Static CSS and JS served; traversal rejected.
        css = self.client.get("/static/style.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.headers["content-type"])
        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("javascript", js.headers["content-type"])
        settings_js = self.client.get("/static/settings.js")
        self.assertEqual(settings_js.status_code, 200)
        self.assertIn("javascript", settings_js.headers["content-type"])
        self.assertEqual(settings_js.headers.get("x-content-type-options"), "nosniff")
        self.assertNotIn("no-store", settings_js.headers.get("cache-control", ""))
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

    def test_shell_sidebar_active_links_table_labels_and_deferred_js(self) -> None:
        # The login page loads the deferred script without an inline bootstrap.
        login_page = self.client.get("/login")
        self.assertEqual(login_page.status_code, 200)
        login_dom = _inspect_html(login_page.text)
        self.assertFalse(login_dom.has_sidebar)
        self.assertFalse(login_dom.has_sidebar_close)
        self.assertFalse(login_dom.has_menu_toggle)
        self.assertTrue(login_dom.has_skip_link)
        self.assertTrue(login_dom.has_main)
        self.assertTrue(login_dom.app_js_deferred)
        self.assertEqual(login_dom.inline_script_count, 0)
        self.assertNotIn("no-js", login_dom.html_classes)

        # The deferred script still owns the sidebar close control and inert toggling.
        app_js = self.client.get("/static/app.js")
        self.assertEqual(app_js.status_code, 200)
        self.assertIn(".sidebar-close", app_js.text)
        self.assertIn("inert", app_js.text)

        csrf = self._login()

        # Save a persona entry so dashboard recent audit, audit log, and persona history all have rows.
        save = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": "Shell Test Bot",
                "system_prompt": "Be concise and helpful.",
                "examples": "User: hi\nBot: hello",
            },
            follow_redirects=False,
        )
        self.assertEqual(save.status_code, 303)

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status (id, started_at, last_beat_at, guild_id, version, gateway_connected) "
                "VALUES (1, '2026-12-06T00:00:00+00:00', '2026-12-06T12:00:00+00:00', '123456', '2.0.0', 1)"
            )
            self.conn.execute(
                "INSERT INTO guild_channels "
                "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
                "VALUES ('123456', '1001', 'general', 'text', '10', 'Main', '2026-12-06T12:00:00+00:00')"
            )

        expected_pages = [
            ("/", "/"),
            ("/features", "/features"),
            ("/channels", "/channels"),
            ("/audit", "/audit"),
            ("/settings", "/settings"),
        ]
        expected_nav = [
            "/",
            "/features",
            "/channels",
            "/audit",
            "/settings",
        ]
        for path, expected_active in expected_pages:
            with self.subTest(path=path):
                resp = self.client.get(path)
                self.assertEqual(resp.status_code, 200)
                dom = _inspect_html(resp.text)
                self.assertNotIn("no-js", dom.html_classes)
                self.assertTrue(dom.has_sidebar)
                self.assertTrue(dom.has_sidebar_close)
                self.assertTrue(dom.has_menu_toggle)
                self.assertTrue(dom.has_skip_link)
                self.assertTrue(dom.has_main)
                self.assertTrue(dom.app_js_deferred)
                self.assertEqual(dom.inline_script_count, 0)
                self.assertEqual(dom.nav_hrefs, expected_nav)
                self.assertEqual(dom.active_nav_hrefs, [expected_active])
                self.assertEqual(dom.tables_outside_wrap, 0)
                if path == "/features":
                    self.assertEqual(len(dom.table_wrap_attrs), 0)
                    self.assertIn("data-feature-card", resp.text)
                else:
                    self.assertGreater(len(dom.table_wrap_attrs), 0)
                    for tabindex, role, aria_label in dom.table_wrap_attrs:
                        self.assertEqual(tabindex, "0")
                        self.assertEqual(role, "region")
                        self.assertTrue(aria_label and aria_label.strip())
                    self.assertGreater(len(dom.td_data_labels), 0)
                    self.assertTrue(
                        all(label is not None and label.strip() != "" for label in dom.td_data_labels),
                        msg=f"{path} had table cells missing data-label: {dom.td_data_labels}",
                    )

        # Legacy /persona page still serves with the five-link sidebar and no active sidebar item.
        persona_resp = self.client.get("/persona")
        self.assertEqual(persona_resp.status_code, 200)
        persona_dom = _inspect_html(persona_resp.text)
        self.assertEqual(persona_dom.nav_hrefs, expected_nav)
        self.assertEqual(persona_dom.active_nav_hrefs, [])
        self.assertEqual(persona_dom.tables_outside_wrap, 0)
        self.assertGreater(len(persona_dom.table_wrap_attrs), 0)

    def test_chat_feature_management_links_and_off_state(self) -> None:
        csrf = self._login()
        expected_chat_links = [
            ("/chat/behavior", "Discord behavior"),
            ("/chat/model", "Model replies"),
            ("/chat/profiles", "Assistants & context"),
            ("/chat/tools", "Tools"),
            ("/chat/privacy", "Privacy"),
            ("/characters", "Manage characters"),
        ]

        def _extract_card(html_text: str, key: str) -> str:
            match = re.search(
                rf'<article\b[^>]*data-feature-key="{re.escape(key)}"[^>]*>(.*?)</article>',
                html_text,
                re.DOTALL,
            )
            self.assertIsNotNone(match, msg=f"feature card {key!r} not found")
            assert match is not None
            return match.group(1)

        def _extract_links(card_html: str) -> list[tuple[str, str]]:
            return [
                (href, html.unescape(label).strip())
                for href, label in re.findall(r'<a\s+href="([^"]+)"[^>]*>([^<]+)</a>', card_html)
            ]

        def _assert_chat_card_links(card_html: str) -> None:
            self.assertEqual(_extract_links(card_html), expected_chat_links)
            self.assertNotIn('href="/chat"', card_html)
            self.assertNotIn("Manage chat settings", card_html)
            self.assertNotIn('href="/reaction-roles"', card_html)

        off_page = self.client.get("/features")
        self.assertEqual(off_page.status_code, 200)
        chat_card_off = _extract_card(off_page.text, "chat")
        rr_card = _extract_card(off_page.text, "reaction_roles")
        dl_card = _extract_card(off_page.text, "deadlock")

        # Default Chat card is unchecked at rev 0 and shows the six ordered links.
        switch_match = re.search(r'<input[^>]+id="feature-switch-chat"[^>]*>', chat_card_off)
        self.assertIsNotNone(switch_match)
        assert switch_match is not None
        self.assertNotIn("checked", switch_match.group(0))
        self.assertIn("disabled (rev 0)", chat_card_off)
        _assert_chat_card_links(chat_card_off)

        # Reaction roles link stays scoped to its own card; Deadlock has none of these links.
        self.assertEqual(_extract_links(rr_card), [("/reaction-roles", "Manage reaction role boards")])
        self.assertEqual(_extract_links(dl_card), [])
        for path, _ in expected_chat_links:
            self.assertNotIn(f'href="{path}"', rr_card)
            self.assertNotIn(f'href="{path}"', dl_card)
        self.assertNotIn('href="/chat"', rr_card)
        self.assertNotIn('href="/chat"', dl_card)

        # Pending state after toggling Chat on keeps all six links.
        on_resp = self.client.post(
            "/features/chat",
            data={"csrf_token": csrf, "desired": "1"},
            follow_redirects=False,
        )
        self.assertEqual(on_resp.status_code, 303)
        pending_page = self.client.get("/features")
        self.assertEqual(pending_page.status_code, 200)
        chat_card_pending = _extract_card(pending_page.text, "chat")
        pending_switch_match = re.search(r'<input[^>]+id="feature-switch-chat"[^>]*>', chat_card_pending)
        self.assertIsNotNone(pending_switch_match)
        assert pending_switch_match is not None
        self.assertIn("checked", pending_switch_match.group(0))
        self.assertIn(">pending<", chat_card_pending)
        _assert_chat_card_links(chat_card_pending)

        # Applied-on state keeps all six links.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 1, revision = 1, applied_revision = 1, "
                "status = 'applied', reason = NULL WHERE key = 'chat'"
            )
        applied_page = self.client.get("/features")
        self.assertEqual(applied_page.status_code, 200)
        chat_card_applied = _extract_card(applied_page.text, "chat")
        self.assertIn(">applied<", chat_card_applied)
        _assert_chat_card_links(chat_card_applied)

        # Failed state keeps all six links.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 1, revision = 2, applied_revision = 1, "
                "status = 'failed', reason = 'load failed' WHERE key = 'chat'"
            )
        failed_page = self.client.get("/features")
        self.assertEqual(failed_page.status_code, 200)
        chat_card_failed = _extract_card(failed_page.text, "chat")
        self.assertIn(">failed<", chat_card_failed)
        _assert_chat_card_links(chat_card_failed)

        # Legacy DB with only deadlock and reaction_roles gets the Chat card after production seeding.
        legacy_db = Path(self._tmpdir.name) / "legacy.db"
        legacy_conn = self._connect_panel(legacy_db)
        try:
            migrate(legacy_conn)
            with transaction(legacy_conn):
                legacy_conn.execute(
                    "INSERT INTO features (key, desired, revision, applied_revision, status, reason) "
                    "VALUES ('deadlock', 1, 2, 2, 'applied', NULL)"
                )
                legacy_conn.execute(
                    "INSERT INTO features (key, desired, revision, applied_revision, status, reason) "
                    "VALUES ('reaction_roles', 0, 0, 0, 'disabled', NULL)"
                )
            create_credential(legacy_conn, self.password, actor=PANEL_ACTOR, n=1024, r=8, p=1)
            legacy_cfg = Config(
                env="test",
                db_path=legacy_db,
                guild_id=None,
                discord_token=None,
                log_level="INFO",
                session_secret=Secret(self.session_secret),
            )
            self.assertEqual(seed_features(legacy_conn, MANIFESTS), 1)
            legacy_app = self._create_app(legacy_cfg, legacy_conn, now_fn=self.clock)
            with TestClient(legacy_app) as legacy_client:
                self._login(legacy_client)
                upgraded_page = legacy_client.get("/features")
                self.assertEqual(upgraded_page.status_code, 200)
                upgraded_chat = _extract_card(upgraded_page.text, "chat")
                self.assertIn("disabled (rev 0)", upgraded_chat)
                _assert_chat_card_links(upgraded_chat)
                upgraded_dl = _extract_card(upgraded_page.text, "deadlock")
                self.assertIn("enabled (rev 2)", upgraded_dl)
        finally:
            legacy_conn.close()

    def test_features_cards_switch_fallback_empty_state_and_json_toggle(self) -> None:
        llm_manifest = FeatureManifest(
            key="ai_chat",
            name="AI Chat",
            description="Requires LLM capability",
            extension=None,
            requires_llm=True,
        )
        custom_manifests = (*MANIFESTS, llm_manifest)
        seed_features(self.conn, custom_manifests)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 1, revision = 0, applied_revision = 0, "
                "status = 'applied', reason = 'synced on startup' WHERE key = 'deadlock'"
            )
        app = self._create_app(
            self.config,
            self.conn,
            manifests=custom_manifests,
            now_fn=self.clock,
        )
        with TestClient(app) as client:
            csrf = self._login(client)

            page = client.get("/features")
            self.assertEqual(page.status_code, 200)
            # Card layout (no table), name, key, status pill, description, command roots, revisions, reason.
            self.assertNotIn("<table", page.text)
            self.assertIn("data-feature-card", page.text)
            self.assertIn('data-feature-key="deadlock"', page.text)
            self.assertIn("Deadlock stats", page.text)
            self.assertIn("<code>/dl</code>", page.text)
            self.assertIn("enabled (rev 0)", page.text)
            self.assertIn("rev 0", page.text)
            self.assertIn("synced on startup", page.text)
            # Switch markup with accessible feature name (no aria-checked on native checkbox),
            # no-JS Enable/Disable fallback buttons, polite progress, and assertive card errors.
            self.assertRegex(
                page.text,
                r'<input[^>]+id="feature-switch-deadlock"[^>]+type="checkbox"[^>]+role="switch"',
            )
            self.assertNotIn("aria-checked", page.text)
            self.assertIn('<label class="switch" for="feature-switch-deadlock">', page.text)
            self.assertIn('<span class="visually-hidden">Deadlock stats</span>', page.text)
            self.assertIn(">Disable</button>", page.text)
            self.assertIn(">Enable</button>", page.text)
            self.assertRegex(
                page.text,
                r'<div[^>]+id="features-announce"[^>]+role="status"[^>]+aria-live="polite"',
            )
            self.assertIn(
                '<div class="alert alert-error feature-error" data-feature-error role="alert" aria-live="assertive"></div>',
                page.text,
            )

            # JSON toggle happy path: 200, expected fields, no redirect, uses registry.toggle, writes audit.
            with mock.patch.object(registry, "toggle", wraps=registry.toggle) as wrapped:
                ok_json = client.post(
                    "/features/deadlock",
                    data={"csrf_token": csrf, "desired": "0"},
                    headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                    follow_redirects=False,
                )
            self.assertEqual(ok_json.status_code, 200)
            self.assertEqual(wrapped.call_count, 1)
            payload = ok_json.json()
            self.assertEqual(
                set(payload.keys()),
                {
                    "key",
                    "desired",
                    "applied",
                    "revision",
                    "applied_revision",
                    "status",
                    "reason",
                    "error",
                },
            )
            self.assertEqual(payload["key"], "deadlock")
            self.assertFalse(payload["desired"])
            self.assertFalse(payload["applied"])
            self.assertEqual(payload["revision"], 1)
            self.assertEqual(payload["applied_revision"], 0)
            self.assertEqual(payload["status"], "pending")
            self.assertIsNone(payload["reason"])
            self.assertIsNone(payload["error"])

            audit_count_after_ok = self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'feature.set' AND target = 'deadlock'"
            ).fetchone()[0]
            self.assertEqual(audit_count_after_ok, 1)

            # No-change JSON toggle returns 200 without bumping revision or writing audit.
            noop_json = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "0"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(noop_json.status_code, 200)
            self.assertEqual(noop_json.json()["revision"], 1)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'feature.set' AND target = 'deadlock'"
                ).fetchone()[0],
                1,
            )

            # JSON toggle capability rejection (ToggleError): 400 with error reason, row unchanged, no new audit.
            rej_json = client.post(
                "/features/ai_chat",
                data={"csrf_token": csrf, "desired": "1"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(rej_json.status_code, 400)
            rej_payload = rej_json.json()
            self.assertEqual(rej_payload["key"], "ai_chat")
            self.assertFalse(rej_payload["desired"])
            self.assertFalse(rej_payload["applied"])
            self.assertEqual(rej_payload["revision"], 0)
            self.assertEqual(rej_payload["applied_revision"], 0)
            self.assertEqual(rej_payload["status"], "disabled")
            self.assertIn("LLM capability is required", rej_payload["error"])
            ai_row = self.conn.execute(
                "SELECT desired, revision, status FROM features WHERE key = 'ai_chat'"
            ).fetchone()
            self.assertEqual(ai_row["desired"], 0)
            self.assertEqual(ai_row["revision"], 0)
            self.assertEqual(ai_row["status"], "disabled")

            # Unknown feature key on JSON path returns 404.
            unknown_json = client.post(
                "/features/nonexistent_feature",
                data={"csrf_token": csrf, "desired": "1"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(unknown_json.status_code, 404)
            unknown_payload = unknown_json.json()
            self.assertEqual(unknown_payload["key"], "nonexistent_feature")
            self.assertEqual(unknown_payload["status"], "unknown")
            self.assertIn("unknown feature", unknown_payload["error"])

            # JSON toggle invalid desired: 400 with error reason, row unchanged.
            bad_json = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "maybe"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(bad_json.status_code, 400)
            bad_payload = bad_json.json()
            self.assertEqual(bad_payload["key"], "deadlock")
            self.assertFalse(bad_payload["desired"])
            self.assertEqual(bad_payload["revision"], 1)
            self.assertIn("Invalid toggle value", bad_payload["error"])

            # JSON toggle missing CSRF returns 403 and writes csrf.rejected audit.
            csrf_missing = client.post(
                "/features/deadlock",
                data={"desired": "1"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(csrf_missing.status_code, 403)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
                ).fetchone()[0],
                1,
            )

            # JSON toggle wrong (non-empty) CSRF returns 403, writes csrf.rejected audit,
            # and leaves the feature row unchanged.
            csrf_wrong = client.post(
                "/features/deadlock",
                data={"csrf_token": "wrong-csrf-token-value", "desired": "1"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(csrf_wrong.status_code, 403)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
                ).fetchone()[0],
                2,
            )
            dl_row = self.conn.execute(
                "SELECT desired, revision, status FROM features WHERE key = 'deadlock'"
            ).fetchone()
            self.assertEqual(dl_row["desired"], 0)
            self.assertEqual(dl_row["revision"], 1)
            self.assertEqual(dl_row["status"], "pending")

            # Reconcile failure stores a fixed user-facing reason and never exposes exception text in toggle JSON.
            import asyncio
            from aibot.bot.reconcile import LOAD_FAILURE_REASON, reconcile_once
            from aibot.core.registry import Capabilities

            class _FailingBot:
                guild_id = 123
                loaded_extensions: set[str] = set()

                async def load_extension(self, _name: str) -> None:
                    raise RuntimeError("secret-internal-db-path /var/private/token")

            registry.set_desired(
                self.conn, "deadlock", True, actor="admin", manifests=custom_manifests
            )
            reconcile_caps = Capabilities(
                has_llm=False,
                intents=frozenset({"guilds"}),
                available_extensions=frozenset({"modules.deadlock.cog"}),
            )
            asyncio.run(reconcile_once(_FailingBot(), self.conn, custom_manifests, reconcile_caps))
            failed_json = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "1"},
                headers={"X-Panel-Toggle": "1", "Accept": "application/json"},
                follow_redirects=False,
            )
            self.assertEqual(failed_json.status_code, 200)
            failed_payload = failed_json.json()
            self.assertEqual(failed_payload["status"], "failed")
            self.assertEqual(failed_payload["reason"], LOAD_FAILURE_REASON)
            self.assertNotIn("RuntimeError", failed_json.text)
            self.assertNotIn("secret-internal-db-path", failed_json.text)

            failed_form = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "1"},
                follow_redirects=False,
            )
            self.assertEqual(failed_form.status_code, 303)
            self.assertEqual(failed_form.headers["location"], "/features?notice=feature-failed")
            failure_page = client.get(failed_form.headers["location"])
            self.assertRegex(
                failure_page.text,
                r'<div class="alert toast alert-warn" data-toast data-severity="warning"[^>]*>'
                r'<span class="toast-text">Could not apply the feature change\.</span>',
            )
            self.assertIn(LOAD_FAILURE_REASON, failure_page.text)

            # Non-JSON POST still redirects 303 to /features.
            form_post = client.post(
                "/features/deadlock",
                data={"csrf_token": csrf, "desired": "0"},
                follow_redirects=False,
            )
            self.assertEqual(form_post.status_code, 303)
            self.assertEqual(form_post.headers["location"], "/features?notice=feature-pending")

            # Empty registry state renders short explanation.
            with transaction(self.conn):
                self.conn.execute("DELETE FROM features")
            empty_page = client.get("/features")
            self.assertEqual(empty_page.status_code, 200)
            self.assertNotIn("data-feature-card", empty_page.text)
            self.assertIn("No features are registered", empty_page.text)

    def test_deadlock_card_theme_control_audit_rollback_and_validation(self) -> None:
        # Unauthenticated POST is rejected and writes nothing.
        unauth = self.client.post(
            "/features/deadlock/card-theme",
            data={"card_theme": "christmas"},
            follow_redirects=False,
        )
        self.assertEqual(unauth.status_code, 303)
        self.assertEqual(unauth.headers["location"], "/login")
        self.assertIsNone(
            self.conn.execute(
                "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
            ).fetchone()
        )

        csrf = self._login()

        # Missing and invalid CSRF tokens are rejected before DB writes.
        for bad_data in (
            {"card_theme": "christmas"},
            {"csrf_token": "not-valid-csrf", "card_theme": "christmas"},
        ):
            resp = self.client.post(
                "/features/deadlock/card-theme",
                data=bad_data,
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 403)
            self.assertIsNone(
                self.conn.execute(
                    "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
                ).fetchone()
            )

        # GET /features shows dedicated Card theme form with Default selected and Save button.
        initial_page = self.client.get("/features")
        self.assertEqual(initial_page.status_code, 200)
        self.assertIn('action="/features/deadlock/card-theme"', initial_page.text)
        self.assertIn('data-card-theme-form', initial_page.text)
        self.assertIn('data-card-theme-select', initial_page.text)
        self.assertIn('<label for="deadlock-card-theme">Card theme</label>', initial_page.text)
        self.assertIn('<option value="default" selected>Default</option>', initial_page.text)
        self.assertIn('<option value="christmas">Christmas</option>', initial_page.text)
        self.assertIn(">Save</button>", initial_page.text)

        # String-check app.js for form-scoped change handler and requestSubmit().
        app_js = self.client.get("/static/app.js")
        self.assertEqual(app_js.status_code, 200)
        theme_js_start = app_js.text.index('querySelector("[data-card-theme-form]")')
        theme_js_block = app_js.text[theme_js_start : theme_js_start + 500]
        self.assertIn('themeForm.querySelector("[data-card-theme-select]")', theme_js_block)
        self.assertIn('addEventListener("change"', theme_js_block)
        self.assertIn("themeForm.requestSubmit()", theme_js_block)

        before_feature = self.conn.execute(
            "SELECT desired, revision, applied_revision FROM features WHERE key = 'deadlock'"
        ).fetchone()

        # Switch Default -> Christmas: 303 redirect, visible toast, config upsert, exact audit row.
        save_xmas = self.client.post(
            "/features/deadlock/card-theme",
            data={"csrf_token": csrf, "card_theme": "christmas"},
            follow_redirects=False,
        )
        self.assertEqual(save_xmas.status_code, 303)
        self.assertEqual(save_xmas.headers["location"], "/features?notice=card-theme-saved")

        xmas_page = self.client.get(save_xmas.headers["location"], follow_redirects=False)
        self.assertEqual(xmas_page.status_code, 200)
        self.assertIn('data-toast data-severity="success"', xmas_page.text)
        self.assertIn('class="toast-text">Card theme saved</span>', xmas_page.text)
        self.assertIn('<option value="christmas" selected>Christmas</option>', xmas_page.text)
        self.assertIn('<option value="default">Default</option>', xmas_page.text)

        cfg_row = self.conn.execute(
            "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
        ).fetchone()
        self.assertIsNotNone(cfg_row)
        self.assertEqual(json.loads(cfg_row["value_json"]), "christmas")

        audit_rows = self.conn.execute(
            "SELECT at, actor, action, target, change_json FROM audit_log "
            "WHERE action = 'deadlock.card_theme.set' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(audit_rows), 1)
        self.assertEqual(audit_rows[0]["actor"], PANEL_ACTOR)
        self.assertEqual(audit_rows[0]["action"], "deadlock.card_theme.set")
        self.assertEqual(audit_rows[0]["target"], "dl.card_theme")
        self.assertEqual(
            json.loads(audit_rows[0]["change_json"]),
            {"previous": "default", "selected": "christmas"},
        )
        parsed_at = datetime.fromisoformat(audit_rows[0]["at"])
        self.assertEqual(parsed_at.tzinfo, timezone.utc)

        # Feature revisions remain unchanged.
        after_xmas_feature = self.conn.execute(
            "SELECT desired, revision, applied_revision FROM features WHERE key = 'deadlock'"
        ).fetchone()
        self.assertEqual(tuple(after_xmas_feature), tuple(before_feature))

        # Disable Deadlock and verify GET and Features HTML error re-renders keep saved selection.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 0, status = 'disabled' WHERE key = 'deadlock'"
            )
        disabled_get = self.client.get("/features")
        self.assertEqual(disabled_get.status_code, 200)
        self.assertIn('<option value="christmas" selected>Christmas</option>', disabled_get.text)

        toggle_err = self.client.post(
            "/features/deadlock",
            data={"csrf_token": csrf, "desired": "not-a-bool"},
            follow_redirects=False,
        )
        self.assertEqual(toggle_err.status_code, 400)
        self.assertIn('<option value="christmas" selected>Christmas</option>', toggle_err.text)

        # Missing, duplicate, and unknown card_theme values return 400 with saved selection and no writes.
        before_audit_count = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'deadlock.card_theme.set'"
        ).fetchone()[0]
        for bad_payload in (
            {"csrf_token": csrf},
            {"csrf_token": csrf, "card_theme": ["default", "christmas"]},
            {"csrf_token": csrf, "card_theme": "easter"},
        ):
            bad_resp = self.client.post(
                "/features/deadlock/card-theme",
                data=bad_payload,
                follow_redirects=False,
            )
            self.assertEqual(bad_resp.status_code, 400)
            self.assertIn("alert-error", bad_resp.text)
            self.assertIn('<option value="christmas" selected>Christmas</option>', bad_resp.text)
            self.assertEqual(
                json.loads(
                    self.conn.execute(
                        "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
                    ).fetchone()["value_json"]
                ),
                "christmas",
            )
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'deadlock.card_theme.set'"
                ).fetchone()[0],
                before_audit_count,
            )

        # Audit-failure rollback reverts both config and audit writes.
        self.conn.execute(
            "CREATE TRIGGER fail_card_theme_audit "
            "BEFORE INSERT ON audit_log "
            "WHEN NEW.action = 'deadlock.card_theme.set' "
            "BEGIN SELECT RAISE(ABORT, 'simulated audit failure'); END;"
        )
        try:
            failed = self.client.post(
                "/features/deadlock/card-theme",
                data={"csrf_token": csrf, "card_theme": "default"},
                follow_redirects=False,
            )
            self.assertEqual(failed.status_code, 500)
            self.assertIn("alert-error", failed.text)
            self.assertIn('<option value="christmas" selected>Christmas</option>', failed.text)
            self.assertEqual(
                json.loads(
                    self.conn.execute(
                        "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
                    ).fetchone()["value_json"]
                ),
                "christmas",
            )
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'deadlock.card_theme.set'"
                ).fetchone()[0],
                before_audit_count,
            )
        finally:
            self.conn.execute("DROP TRIGGER IF EXISTS fail_card_theme_audit")

        # Revert Christmas -> Default: 303 redirect, visible toast, exact audit row, unchanged revisions.
        before_revert_feature = self.conn.execute(
            "SELECT desired, revision, applied_revision FROM features WHERE key = 'deadlock'"
        ).fetchone()
        save_default = self.client.post(
            "/features/deadlock/card-theme",
            data={"csrf_token": csrf, "card_theme": "default"},
            follow_redirects=False,
        )
        self.assertEqual(save_default.status_code, 303)
        self.assertEqual(save_default.headers["location"], "/features?notice=card-theme-saved")
        default_page = self.client.get(save_default.headers["location"], follow_redirects=False)
        self.assertEqual(default_page.status_code, 200)
        self.assertIn('data-toast data-severity="success"', default_page.text)
        self.assertIn('class="toast-text">Card theme saved</span>', default_page.text)
        self.assertIn('<option value="default" selected>Default</option>', default_page.text)
        self.assertEqual(
            json.loads(
                self.conn.execute(
                    "SELECT value_json FROM config WHERE key = 'dl.card_theme'"
                ).fetchone()["value_json"]
            ),
            "default",
        )
        audit_rows = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'deadlock.card_theme.set' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(audit_rows), 2)
        self.assertEqual(
            json.loads(audit_rows[1]["change_json"]),
            {"previous": "christmas", "selected": "default"},
        )
        after_revert_feature = self.conn.execute(
            "SELECT desired, revision, applied_revision FROM features WHERE key = 'deadlock'"
        ).fetchone()
        self.assertEqual(tuple(after_revert_feature), tuple(before_revert_feature))

        # SQLite busy error returns 503.
        with mock.patch(
            "aibot.panel.app.transaction",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            busy = self.client.post(
                "/features/deadlock/card-theme",
                data={"csrf_token": csrf, "card_theme": "christmas"},
                follow_redirects=False,
            )
        self.assertEqual(busy.status_code, 503)

    def test_persona_field_errors_preserved_values_counters_guard_restore_and_notices(
        self,
    ) -> None:
        csrf = self._login()

        # Initial empty persona page: empty history, byte-counter hooks, unsaved-guard hooks, polite live region.
        initial = self.client.get("/persona")
        self.assertEqual(initial.status_code, 200)
        self.assertIn("No persona history yet.", initial.text)
        self.assertIn('data-max-bytes="64"', initial.text)
        self.assertIn('data-max-bytes="20000"', initial.text)
        self.assertIn('data-max-lines="50"', initial.text)
        self.assertIn('data-max-line-bytes="500"', initial.text)
        self.assertIn('data-byte-counter="name"', initial.text)
        self.assertIn('data-byte-counter="system_prompt"', initial.text)
        self.assertIn('data-byte-counter="examples"', initial.text)
        self.assertIn("data-unsaved-guard", initial.text)
        self.assertIn("data-dirty-indicator", initial.text)
        self.assertRegex(
            initial.text,
            r'<div[^>]+id="toast-live"[^>]+role="status"[^>]+aria-live="polite"',
        )
        self.assertNotIn("data-toast", initial.text)

        # Verify app.js contains TextEncoder, beforeunload, dialog upgrade, and fix hooks (no aria-checked).
        app_js = self.client.get("/static/app.js")
        self.assertEqual(app_js.status_code, 200)
        self.assertIn("TextEncoder", app_js.text)
        self.assertIn("beforeunload", app_js.text)
        self.assertIn("X-Panel-Toggle", app_js.text)
        self.assertIn("showModal", app_js.text)
        self.assertIn("features-enhanced", app_js.text)
        self.assertIn("aria-disabled", app_js.text)
        self.assertIn("pageshow", app_js.text)
        self.assertIn("replaceState", app_js.text)
        self.assertNotIn("aria-checked", app_js.text)

        # Multi-field invalid submission: field-level errors on all three fields, no global alert-error, values preserved.
        over_name = "N" * 65
        over_prompt = "P" * 20001
        over_examples = "E" * 501
        all_bad = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": over_name,
                "system_prompt": over_prompt,
                "examples": over_examples,
            },
            follow_redirects=False,
        )
        self.assertEqual(all_bad.status_code, 400)
        self.assertNotIn("alert-error", all_bad.text)
        self.assertIn('id="name-error"', all_bad.text)
        self.assertIn('id="system_prompt-error"', all_bad.text)
        self.assertIn('id="examples-error"', all_bad.text)
        self.assertIn(f'value="{over_name}"', all_bad.text)
        self.assertIn(over_prompt, all_bad.text)
        self.assertIn(over_examples, all_bad.text)
        self.assertRegex(
            all_bad.text,
            r'<input[^>]+id="name"[^>]+aria-invalid="true"[^>]+aria-describedby="name-error name-help name-counter"',
        )
        self.assertRegex(
            all_bad.text,
            r'<textarea[^>]+id="system_prompt"[^>]+aria-invalid="true"[^>]+aria-describedby="system_prompt-error system_prompt-help system_prompt-counter"',
        )
        self.assertRegex(
            all_bad.text,
            r'<textarea[^>]+id="examples"[^>]+aria-invalid="true"[^>]+aria-describedby="examples-error examples-help examples-counter"',
        )

        # Single-field error preserves valid sibling fields without marking valid fields aria-invalid.
        partial_bad = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": "Kept & <Name>",
                "system_prompt": "   ",
                "examples": "Line one\nLine two",
            },
            follow_redirects=False,
        )
        self.assertEqual(partial_bad.status_code, 400)
        self.assertNotIn('id="name-error"', partial_bad.text)
        self.assertIn('id="system_prompt-error"', partial_bad.text)
        self.assertNotIn('id="examples-error"', partial_bad.text)
        self.assertIn('value="Kept &amp; &lt;Name&gt;"', partial_bad.text)
        self.assertIn("Line one\nLine two", partial_bad.text)
        self.assertEqual(partial_bad.text.count('aria-invalid="true"'), 1)

        # Valid save redirects with notice=saved and renders polite status notice + two-step restore markup.
        saved = self.client.post(
            "/persona",
            data={
                "csrf_token": csrf,
                "name": "Arky v1",
                "system_prompt": "First prompt body.",
                "examples": "User: hi\nBot: hey",
            },
            follow_redirects=False,
        )
        self.assertEqual(saved.status_code, 303)
        self.assertEqual(saved.headers["location"], "/persona?notice=persona-saved")

        after_save = self.client.get(saved.headers["location"])
        self.assertEqual(after_save.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', after_save.text), ["success"])
        self.assertIn("Persona saved.", after_save.text)
        self.assertIn("alert-success", after_save.text)
        self.assertIn("<details class=\"restore-disclosure\"", after_save.text)
        self.assertIn("data-restore-trigger", after_save.text)
        self.assertIn(">Confirm restore</button>", after_save.text)
        self.assertIn('id="restore-dialog"', after_save.text)
        self.assertIn("replaces the active persona and any unsaved edits", after_save.text)

        # Unknown notice query parameter is ignored (never reflected).
        weird_notice = self.client.get("/persona?notice=<script>alert(1)</script>")
        self.assertEqual(weird_notice.status_code, 200)
        self.assertNotIn("<script>alert(1)</script>", weird_notice.text)
        self.assertNotIn("alert-success", weird_notice.text)

        # Restore redirects with notice=restored and renders polite status notice.
        history_id = self.conn.execute("SELECT id FROM persona_history ORDER BY id ASC LIMIT 1").fetchone()["id"]
        restored = self.client.post(
            f"/persona/restore/{history_id}",
            data={"csrf_token": csrf},
            follow_redirects=False,
        )
        self.assertEqual(restored.status_code, 303)
        self.assertEqual(restored.headers["location"], "/persona?notice=persona-restored")
        after_restore = self.client.get(restored.headers["location"])
        self.assertEqual(after_restore.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', after_restore.text), ["success"])
        self.assertIn("Persona restored from history.", after_restore.text)
        self.assertIn("alert-success", after_restore.text)


    def test_panel_shows_bot_name_from_status_and_falls_back(self) -> None:
        anon = TestClient(self.app)
        fallback = anon.get("/login")
        self.assertIn("Login | Bot Admin", fallback.text)
        self.assertIn("Bot Admin Login", fallback.text)

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, guild_id, version, gateway_connected, "
                "bot_user_id, bot_username, bot_global_name) "
                "VALUES (1, '2026-12-06T00:00:00+00:00', '123', '2.0.0', 1, "
                "'42', 'arky_bot', 'Arky')"
            )
        login = anon.get("/login")
        self.assertIn("Login | Arky", login.text)
        self.assertIn("Arky Login", login.text)

        self._login()
        dashboard = self.client.get("/")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn('<a class="brand" href="/">Arky</a>', dashboard.text)
        self.assertIn("Dashboard | Arky", dashboard.text)

        with transaction(self.conn):
            self.conn.execute(
                "UPDATE bot_status SET bot_global_name = NULL WHERE id = 1"
            )
        login2 = anon.get("/login")
        self.assertIn("Login | arky_bot", login2.text)

        with transaction(self.conn):
            self.conn.execute(
                "UPDATE bot_status SET bot_username = '   ', bot_global_name = '' WHERE id = 1"
            )
        login3 = anon.get("/login")
        self.assertIn("Login | Bot Admin", login3.text)

        with transaction(self.conn):
            self.conn.execute(
                "UPDATE bot_status SET bot_global_name = ? WHERE id = 1",
                ("<b>Bad</b>",),
            )
        escaped = anon.get("/login")
        self.assertIn("&lt;b&gt;Bad&lt;/b&gt;", escaped.text)
        self.assertNotIn("<b>Bad</b>", escaped.text)

        from aibot.panel.app import DEFAULT_PANEL_BOT_NAME, read_panel_bot_name

        self.assertEqual(
            read_panel_bot_name(Path(self._tmpdir.name) / "missing.db"),
            DEFAULT_PANEL_BOT_NAME,
        )
        empty_db = Path(self._tmpdir.name) / "empty.db"
        empty_conn = sqlite3.connect(empty_db)
        empty_conn.close()
        self.assertEqual(read_panel_bot_name(empty_db), DEFAULT_PANEL_BOT_NAME)
        anon.close()

    def test_settings_requires_auth_and_setup_gate(self) -> None:
        # Unauthenticated GET /settings and POST routes redirect to /login.
        for method, path in (
            ("GET", "/settings"),
            ("POST", "/settings/password"),
            ("POST", "/settings/sessions/revoke"),
            ("POST", "/settings/sessions/revoke-all"),
        ):
            with self.subTest(method=method, path=path):
                resp = self.client.request(method, path, follow_redirects=False)
                self.assertEqual(resp.status_code, 303)
                self.assertEqual(resp.headers["location"], "/login")

        # In first-run setup mode, /settings redirects to /setup and POST returns 403.
        with transaction(self.conn):
            self.conn.execute("DELETE FROM admin_credentials")
        self.assertEqual(
            self.client.get("/settings", follow_redirects=False).headers["location"],
            "/setup",
        )
        self.assertEqual(
            self.client.post("/settings/password", data={}, follow_redirects=False).status_code,
            403,
        )

    def test_settings_password_validation_errors_preserve_no_values_and_change_nothing(self) -> None:
        csrf = self._login()
        initial_hash = get_credential_hash(self.conn)
        initial_sessions = self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0]

        cases = [
            (
                "wrong_current",
                {
                    "csrf_token": csrf,
                    "current_password": "wrong-current-password-999",
                    "new_password": "new-valid-password-1234",
                    "confirm": "new-valid-password-1234",
                },
                "Current password is incorrect.",
                "current_password",
            ),
            (
                "mismatched_confirm",
                {
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": "new-valid-password-1234",
                    "confirm": "different-password-5678",
                },
                "Passwords do not match.",
                "confirm",
            ),
            (
                "short_new_password",
                {
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": "too-short",
                    "confirm": "too-short",
                },
                "at least 12 characters",
                "new_password",
            ),
            (
                "whitespace_new_password",
                {
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": "            ",
                    "confirm": "            ",
                },
                "whitespace only",
                "new_password",
            ),
        ]

        for label, payload, expected_err, field_name in cases:
            with self.subTest(case=label):
                resp = self.client.post("/settings/password", data=payload)
                self.assertEqual(resp.status_code, 400)
                self.assertIn(expected_err, resp.text)
                self.assertIn(f'id="{field_name}-error"', resp.text)
                self.assertIn('aria-invalid="true"', resp.text)
                # Never echo submitted password values back into HTML.
                for secret_key in ("current_password", "new_password", "confirm"):
                    val = payload[secret_key]
                    if val.strip():
                        self.assertNotIn(val, resp.text)
                # No credential or session change, no password audit row.
                self.assertEqual(get_credential_hash(self.conn), initial_hash)
                self.assertEqual(
                    self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                    initial_sessions,
                )
                self.assertEqual(
                    self.conn.execute(
                        "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.password.set'"
                    ).fetchone()[0],
                    0,
                )

        # Wrong current password wrote exactly one admin.password.failed audit row with counts only;
        # policy/confirm failures with a valid current password wrote none.
        failed_audits = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'admin.password.failed'"
        ).fetchall()
        self.assertEqual(len(failed_audits), 1)
        self.assertEqual(failed_audits[0]["actor"], PANEL_ACTOR)
        self.assertEqual(failed_audits[0]["target"], "admin_credentials")
        self.assertEqual(
            json.loads(failed_audits[0]["change_json"]),
            {"failure_count": 1, "max_failures": SETTINGS_PASSWORD_MAX_FAILURES},
        )
        self.assertNotIn("wrong-current-password-999", failed_audits[0]["change_json"])

    def test_settings_password_change_success_rotates_revokes_audits_and_notices(self) -> None:
        new_pw = "brand-new-secure-password-2026"
        csrf = self._login()

        # Open a second session in another client.
        with TestClient(self.app) as client2:
            self._login(client2)
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                2,
            )

            log_stream = io.StringIO()
            http_logger = logging.getLogger("aibot.panel.http")
            handler = logging.StreamHandler(log_stream)
            http_logger.addHandler(handler)
            try:
                resp = self.client.post(
                    "/settings/password",
                    data={
                        "csrf_token": csrf,
                        "current_password": self.password,
                        "new_password": new_pw,
                        "confirm": new_pw,
                    },
                    follow_redirects=False,
                )
            finally:
                http_logger.removeHandler(handler)

            self.assertEqual(resp.status_code, 303)
            self.assertEqual(resp.headers["location"], "/login?notice=password-changed")
            self.assertNotIn(self.password, log_stream.getvalue())
            self.assertNotIn(new_pw, log_stream.getvalue())

            # Every session is revoked; both clients are now signed out.
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                0,
            )
            self.assertEqual(self.client.get("/api/status").status_code, 401)
            self.assertEqual(client2.get("/api/status").status_code, 401)

            # Exactly one admin.password.set audit row with counts only (no hashes/passwords).
            audit_rows = self.conn.execute(
                "SELECT actor, action, target, change_json FROM audit_log "
                "WHERE action = 'admin.password.set'"
            ).fetchall()
            self.assertEqual(len(audit_rows), 1)
            self.assertEqual(audit_rows[0]["actor"], PANEL_ACTOR)
            self.assertEqual(audit_rows[0]["target"], "admin_credentials")
            change = json.loads(audit_rows[0]["change_json"])
            self.assertEqual(change, {"rotated": True, "sessions_revoked": 2})
            self.assertNotIn(new_pw, audit_rows[0]["change_json"])
            self.assertNotIn(self.password, audit_rows[0]["change_json"])

            # Login renders a neutral notice for password-changed and ignores unknown keys.
            login_page = self.client.get(resp.headers["location"])
            self.assertEqual(login_page.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', login_page.text), ["info"])
            self.assertIn("Password updated. Sign in with your new password.", login_page.text)
            self.assertIn("alert-info", login_page.text)

            unknown_notice = self.client.get("/login?notice=unknown-injected-text")
            self.assertEqual(unknown_notice.status_code, 200)
            self.assertNotIn("unknown-injected-text", unknown_notice.text)
            self.assertNotIn("alert-info", unknown_notice.text)

            # Old password fails; new password signs in.
            old_login = self.client.post(
                "/login", data={"password": self.password}, follow_redirects=False
            )
            self.assertEqual(old_login.status_code, 401)
            new_login = self.client.post(
                "/login", data={"password": new_pw}, follow_redirects=False
            )
            self.assertEqual(new_login.status_code, 303)
            self.assertEqual(new_login.headers["location"], "/?notice=signed-in")

    def test_settings_password_throttle_returns_429_after_5_failures(self) -> None:
        csrf = self._login()
        initial_hash = get_credential_hash(self.conn)

        for i in range(5):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": f"wrong-attempt-{i}-password",
                    "new_password": "valid-new-password-1234",
                    "confirm": "valid-new-password-1234",
                },
            )
            self.assertEqual(resp.status_code, 400, msg=f"attempt {i + 1}")

        # Failures recorded under fixed account settings-password.
        failure_rows = self.conn.execute(
            "SELECT account FROM login_failures WHERE account = ?",
            (SETTINGS_PASSWORD_ACCOUNT,),
        ).fetchall()
        self.assertEqual(len(failure_rows), 5)

        # 6th attempt returns 429 even if the submitted current_password is now correct.
        throttled = self.client.post(
            "/settings/password",
            data={
                "csrf_token": csrf,
                "current_password": self.password,
                "new_password": "valid-new-password-1234",
                "confirm": "valid-new-password-1234",
            },
            follow_redirects=False,
        )
        self.assertEqual(throttled.status_code, 429)
        self.assertIn("Too many failed password attempts", throttled.text)
        self.assertEqual(get_credential_hash(self.conn), initial_hash)

        # After 15 minutes, the throttle window expires and password change succeeds.
        self.clock.advance(minutes=16)
        ok_resp = self.client.post(
            "/settings/password",
            data={
                "csrf_token": csrf,
                "current_password": self.password,
                "new_password": "valid-new-password-after-wait",
                "confirm": "valid-new-password-after-wait",
            },
            follow_redirects=False,
        )
        self.assertEqual(ok_resp.status_code, 303)
        self.assertEqual(ok_resp.headers["location"], "/login?notice=password-changed")

    def test_settings_sessions_list_prune_revoke_single_current_and_all(self) -> None:
        csrf1 = self._login(self.client)
        tok1 = self.client.cookies.get(self.cookie_name) or ""
        hash1 = hash_session_token(self.session_secret, tok1)

        self.clock.advance(minutes=2)
        with TestClient(self.app) as client2:
            self._login(client2)
            tok2 = client2.cookies.get(self.cookie_name) or ""
            hash2 = hash_session_token(self.session_secret, tok2)

            # Insert an already-expired session directly so GET /settings must prune it.
            expired_tok = "e" * 64
            expired_hash = hash_session_token(self.session_secret, expired_tok)
            expired_iso = (self.clock() - SESSION_IDLE_TTL - timedelta(minutes=10)).isoformat()
            with transaction(self.conn):
                self.conn.execute(
                    "INSERT INTO admin_sessions (token_hash, created_at, last_seen_at, expires_at) "
                    "VALUES (?, ?, ?, ?)",
                    (expired_hash, expired_iso, expired_iso, expired_iso),
                )
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                3,
            )

            page = self.client.get("/settings")
            self.assertEqual(page.status_code, 200)
            # Pruned expired row; shows 2 active sessions; marks current session.
            self.assertIn("2 active sessions", page.text)
            self.assertIn("current session", page.text)
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                2,
            )
            # No raw tokens or stored hashes anywhere in HTML.
            for secret_val in (expired_tok, expired_hash, tok1, hash1, tok2, hash2):
                self.assertNotIn(secret_val, page.text)

            # Extract the two session_id hidden inputs from the rendered forms (newest first -> client2 first).
            session_ids = re.findall(
                r'name="session_id"\s+value="([^"]+)"', page.text
            )
            self.assertEqual(len(session_ids), 2)
            other_session_id = session_ids[0]
            current_session_id = session_ids[1]

            # Settings loads /static/settings.js with defer; other routes do not.
            self.assertIn('<script src="/static/settings.js" defer></script>', page.text)
            for other_path in ("/", "/features", "/persona", "/audit"):
                other_resp = self.client.get(other_path)
                self.assertEqual(other_resp.status_code, 200)
                self.assertNotIn("/static/settings.js", other_resp.text)

            # Unknown notice query parameter on /settings is ignored and never reflected.
            weird_settings = self.client.get("/settings?notice=<script>alert(1)</script>")
            self.assertEqual(weird_settings.status_code, 200)
            self.assertNotIn("<script>alert(1)</script>", weird_settings.text)
            self.assertNotIn("alert-success", weird_settings.text)

            # Submitting a raw stored token_hash as session_id is rejected with 404,
            # leaves client2 signed in, and writes no audit row.
            raw_hash_rev = self.client.post(
                "/settings/sessions/revoke",
                data={"csrf_token": csrf1, "session_id": hash2},
            )
            self.assertEqual(raw_hash_rev.status_code, 404)
            self.assertEqual(client2.get("/api/status").status_code, 200)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.session.revoke'"
                ).fetchone()[0],
                0,
            )

            # Revoke the other session (client2).
            rev_other = self.client.post(
                "/settings/sessions/revoke",
                data={"csrf_token": csrf1, "session_id": other_session_id},
                follow_redirects=False,
            )
            self.assertEqual(rev_other.status_code, 303)
            self.assertEqual(rev_other.headers["location"], "/settings?notice=session-revoked-other")

            # client2 is now unauthorized; client1 stays signed in and sees polite notice.
            self.assertEqual(client2.get("/api/status").status_code, 401)
            self.assertEqual(
                client2.get("/", follow_redirects=False).headers["location"], "/login"
            )
            after_other = self.client.get(rev_other.headers["location"])
            self.assertEqual(after_other.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', after_other.text), ["success"])
            self.assertIn("Session revoked.", after_other.text)
            self.assertIn("1 active session", after_other.text)
            self.assertIn("Only your current session is active.", after_other.text)

            # Revoking an already-revoked session returns 404 and writes no extra audit row.
            rev_missing = self.client.post(
                "/settings/sessions/revoke",
                data={"csrf_token": csrf1, "session_id": other_session_id},
            )
            self.assertEqual(rev_missing.status_code, 404)
            self.assertIn("Session not found", rev_missing.text)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.session.revoke'"
                ).fetchone()[0],
                1,
            )

            # Revoke current session -> redirects to /login and invalidates session.
            rev_self = self.client.post(
                "/settings/sessions/revoke",
                data={"csrf_token": csrf1, "session_id": current_session_id},
                follow_redirects=False,
            )
            self.assertEqual(rev_self.status_code, 303)
            self.assertEqual(rev_self.headers["location"], "/login?notice=session-revoked")
            after_self = self.client.get(rev_self.headers["location"])
            self.assertEqual(after_self.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', after_self.text), ["success"])
            self.assertEqual(self.client.get("/api/status").status_code, 401)

            # Check two admin.session.revoke audit rows with counts only, never hashes.
            revoke_audits = self.conn.execute(
                "SELECT action, target, change_json FROM audit_log "
                "WHERE action = 'admin.session.revoke' ORDER BY id ASC"
            ).fetchall()
            self.assertEqual(len(revoke_audits), 2)
            self.assertEqual(
                json.loads(revoke_audits[0]["change_json"]),
                {"current_session": False, "sessions_revoked": 1},
            )
            self.assertEqual(
                json.loads(revoke_audits[1]["change_json"]),
                {"current_session": True, "sessions_revoked": 1},
            )
            for row in revoke_audits:
                for secret_val in (tok1, hash1, tok2, hash2):
                    self.assertNotIn(secret_val, row["change_json"])

            # Sign both clients in again, add an expired session, and test revoke-all.
            csrf_a = self._login(self.client)
            self._login(client2)
            stale_hash = hash_session_token(self.session_secret, "d" * 64)
            stale_iso = (self.clock() - SESSION_IDLE_TTL - timedelta(minutes=15)).isoformat()
            with transaction(self.conn):
                self.conn.execute(
                    "INSERT INTO admin_sessions (token_hash, created_at, last_seen_at, expires_at) "
                    "VALUES (?, ?, ?, ?)",
                    (stale_hash, stale_iso, stale_iso, stale_iso),
                )
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                3,
            )

            rev_all = self.client.post(
                "/settings/sessions/revoke-all",
                data={"csrf_token": csrf_a},
                follow_redirects=False,
            )
            self.assertEqual(rev_all.status_code, 303)
            self.assertEqual(
                rev_all.headers["location"], "/login?notice=signed-out-everywhere"
            )
            self.assertEqual(self.client.get("/api/status").status_code, 401)
            self.assertEqual(client2.get("/api/status").status_code, 401)
            self.assertEqual(
                self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                0,
            )

            # Login renders the signed-out-everywhere notice.
            signed_out_login = self.client.get(rev_all.headers["location"])
            self.assertEqual(signed_out_login.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', signed_out_login.text), ["info"])
            self.assertIn(
                "All sessions were signed out. Sign in again to continue.",
                signed_out_login.text,
            )

            # Exactly one admin.sessions.revoke_all audit row with active-only count (2, not 3).
            all_audits = self.conn.execute(
                "SELECT target, change_json FROM audit_log "
                "WHERE action = 'admin.sessions.revoke_all'"
            ).fetchall()
            self.assertEqual(len(all_audits), 1)
            self.assertEqual(all_audits[0]["target"], "admin_sessions")
            self.assertEqual(
                json.loads(all_audits[0]["change_json"]), {"sessions_revoked": 2}
            )

    def test_settings_csrf_failure_on_all_posts_changes_nothing(self) -> None:
        self._login()
        initial_hash = get_credential_hash(self.conn)
        initial_sessions = self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0]

        for path, body in (
            (
                "/settings/password",
                {
                    "csrf_token": "bad-csrf",
                    "current_password": self.password,
                    "new_password": "new-valid-password-1234",
                    "confirm": "new-valid-password-1234",
                },
            ),
            (
                "/settings/sessions/revoke",
                {"csrf_token": "bad-csrf", "session_id": "anything"},
            ),
            (
                "/settings/sessions/revoke-all",
                {"csrf_token": "bad-csrf"},
            ),
        ):
            with self.subTest(path=path):
                resp = self.client.post(path, data=body, follow_redirects=False)
                self.assertEqual(resp.status_code, 403)
                self.assertEqual(get_credential_hash(self.conn), initial_hash)
                self.assertEqual(
                    self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
                    initial_sessions,
                )

    def test_settings_password_rotation_and_concurrent_old_login_no_surviving_session(self) -> None:
        csrf = self._login()
        new_pw = "concurrent-rotated-password-99"
        old_pw = self.password

        async def _run_concurrent() -> tuple[httpx.Response, httpx.Response]:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                cookies={self.cookie_name: self.client.cookies.get(self.cookie_name, "")},
            ) as admin_c, httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as login_c:
                rotate_task = asyncio.create_task(
                    admin_c.post(
                        "/settings/password",
                        data={
                            "csrf_token": csrf,
                            "current_password": old_pw,
                            "new_password": new_pw,
                            "confirm": new_pw,
                        },
                        follow_redirects=False,
                    )
                )
                login_task = asyncio.create_task(
                    login_c.post(
                        "/login",
                        data={"password": old_pw},
                        follow_redirects=False,
                    )
                )
                return await asyncio.gather(rotate_task, login_task)

        rotate_resp, login_resp = asyncio.run(_run_concurrent())
        self.assertEqual(rotate_resp.status_code, 303)
        self.assertEqual(rotate_resp.headers["location"], "/login?notice=password-changed")
        # Regardless of scheduling order, zero sessions may survive using the old password.
        self.assertIn(login_resp.status_code, (303, 401))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
            0,
        )

    def test_settings_password_parallel_wrong_current_serialized_and_throttled(self) -> None:
        import aibot.panel.app as app_mod

        csrf = self._login()
        cookie_val = self.client.cookies.get(self.cookie_name, "")
        real_verify = app_mod.verify_password

        active_verifies = 0
        max_concurrent_verifies = 0
        verify_calls = 0
        db_lock_held_during_verify = False
        events: list[tuple[str, float | int]] = []
        state_lock = threading.Lock()

        async def _tracking_sleep(seconds: float) -> None:
            events.append(("sleep_start", seconds))
            # Yield so any other task waiting on login_lock gets a chance to run if unlocked.
            await asyncio.sleep(0.01)
            events.append(("sleep_end", seconds))
            self.sleeps.append(seconds)

        app_parallel = self._create_app(
            self.config,
            self.conn,
            now_fn=self.clock,
            sleep_fn=_tracking_sleep,
        )

        def _tracking_verify(password: str, encoded: str) -> bool:
            nonlocal active_verifies, max_concurrent_verifies, verify_calls, db_lock_held_during_verify
            with state_lock:
                active_verifies += 1
                verify_calls += 1
                call_idx = verify_calls
                if active_verifies > max_concurrent_verifies:
                    max_concurrent_verifies = active_verifies
                if app_parallel.state.db_lock.locked():
                    db_lock_held_during_verify = True
                events.append(("verify_start", call_idx))
            try:
                time.sleep(0.01)
                return real_verify(password, encoded)
            finally:
                with state_lock:
                    events.append(("verify_end", call_idx))
                    active_verifies -= 1

        async def _run_burst() -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=app_parallel)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                cookies={self.cookie_name: cookie_val},
            ) as async_client:
                tasks = [
                    asyncio.create_task(
                        async_client.post(
                            "/settings/password",
                            data={
                                "csrf_token": csrf,
                                "current_password": f"parallel-wrong-guess-{i}",
                                "new_password": "valid-new-password-1234",
                                "confirm": "valid-new-password-1234",
                            },
                            follow_redirects=False,
                        )
                    )
                    for i in range(8)
                ]
                return list(await asyncio.gather(*tasks))

        with mock.patch.object(app_mod, "verify_password", side_effect=_tracking_verify):
            responses = asyncio.run(_run_burst())

        statuses = sorted(r.status_code for r in responses)
        self.assertEqual(statuses, [400, 400, 400, 400, 400, 429, 429, 429])
        for resp in responses:
            if resp.status_code == 429:
                self.assertEqual(resp.headers.get("retry-after"), "900")
        self.assertEqual(verify_calls, SETTINGS_PASSWORD_MAX_FAILURES)
        self.assertEqual(max_concurrent_verifies, 1)
        self.assertFalse(db_lock_held_during_verify)
        self.assertEqual(self.sleeps, [0.5, 1.0, 2.0])

        # Verify strict serialization: no verify starts while a sleep or another verify is active.
        in_sleep = False
        in_verify = False
        for kind, _val in events:
            if kind == "sleep_start":
                self.assertFalse(in_sleep)
                self.assertFalse(in_verify)
                in_sleep = True
            elif kind == "sleep_end":
                self.assertTrue(in_sleep)
                in_sleep = False
            elif kind == "verify_start":
                self.assertFalse(in_sleep)
                self.assertFalse(in_verify)
                in_verify = True
            elif kind == "verify_end":
                self.assertTrue(in_verify)
                in_verify = False

        # Exactly 5 failure rows and 5 counts-only admin.password.failed audit rows.
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (SETTINGS_PASSWORD_ACCOUNT,),
            ).fetchone()[0],
            5,
        )
        failed_audits = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'admin.password.failed' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(failed_audits), 5)
        self.assertEqual(
            [json.loads(r["change_json"])["failure_count"] for r in failed_audits],
            [1, 2, 3, 4, 5],
        )
        for row in failed_audits:
            self.assertEqual(row["actor"], PANEL_ACTOR)
            self.assertNotIn("parallel-wrong-guess", row["change_json"])

    def test_settings_password_verify_does_not_hold_db_lock(self) -> None:
        import aibot.panel.app as app_mod

        csrf = self._login()
        cookie_val = self.client.cookies.get(self.cookie_name, "")
        real_verify = app_mod.verify_password
        entered = threading.Event()
        release = threading.Event()

        def _blocking_verify(password: str, encoded: str) -> bool:
            entered.set()
            release.wait(timeout=5.0)
            return real_verify(password, encoded)

        async def _run_check() -> tuple[httpx.Response, httpx.Response]:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                cookies={self.cookie_name: cookie_val},
            ) as async_client:
                pw_task = asyncio.create_task(
                    async_client.post(
                        "/settings/password",
                        data={
                            "csrf_token": csrf,
                            "current_password": "wrong-while-checking-lock",
                            "new_password": "valid-new-password-1234",
                            "confirm": "valid-new-password-1234",
                        },
                        follow_redirects=False,
                    )
                )
                deadline = time.monotonic() + 5.0
                while not entered.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.005)
                self.assertTrue(entered.is_set(), "verify_password did not start")
                self.assertFalse(self.app.state.db_lock.locked())
                # Other DB-backed requests succeed while scrypt verification is in progress.
                status_resp = await async_client.get("/api/status")
                release.set()
                pw_resp = await pw_task
                return pw_resp, status_resp

        with mock.patch.object(app_mod, "verify_password", side_effect=_blocking_verify):
            pw_resp, status_resp = asyncio.run(_run_check())

        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(pw_resp.status_code, 400)

    def test_settings_password_success_clears_failure_window(self) -> None:
        csrf = self._login()
        # Record a separate login failure under PANEL_ACTOR to confirm it is untouched.
        record_login_failure(self.conn, "127.0.0.1", PANEL_ACTOR, now=self.clock())

        for i in range(4):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": f"typo-before-success-{i}",
                    "new_password": "new-password-after-typos",
                    "confirm": "new-password-after-typos",
                },
            )
            self.assertEqual(resp.status_code, 400)

        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (SETTINGS_PASSWORD_ACCOUNT,),
            ).fetchone()[0],
            4,
        )

        # Successful rotation deletes this account's login_failures rows inside the transaction.
        new_pw = "fresh-password-clears-window"
        ok_resp = self.client.post(
            "/settings/password",
            data={
                "csrf_token": csrf,
                "current_password": self.password,
                "new_password": new_pw,
                "confirm": new_pw,
            },
            follow_redirects=False,
        )
        self.assertEqual(ok_resp.status_code, 303)
        self.assertEqual(ok_resp.headers["location"], "/login?notice=password-changed")
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (SETTINGS_PASSWORD_ACCOUNT,),
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (PANEL_ACTOR,),
            ).fetchone()[0],
            1,
        )

        # Sign back in with the new password; a single typo must return 400 (not 429).
        csrf2 = self._login(password=new_pw)
        typo_after = self.client.post(
            "/settings/password",
            data={
                "csrf_token": csrf2,
                "current_password": "one-typo-after-signin",
                "new_password": "another-valid-password-99",
                "confirm": "another-valid-password-99",
            },
        )
        self.assertEqual(typo_after.status_code, 400)
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (SETTINGS_PASSWORD_ACCOUNT,),
            ).fetchone()[0],
            1,
        )

    def test_settings_password_rotated_false_race_path(self) -> None:
        import aibot.panel.app as app_mod

        csrf = self._login()
        real_hash = app_mod.hash_password
        winner_pw = "cli-winner-rotated-password-1"
        loser_pw = "panel-loser-password-2"

        def _rotate_during_hash(password: str) -> str:
            # Simulate a concurrent rotation winning between verification and rotation lock.
            set_credential(
                self.conn,
                winner_pw,
                actor="cli",
                overwrite=True,
                now=self.clock(),
                n=1024,
                r=8,
                p=1,
            )
            return real_hash(password, n=1024, r=8, p=1)

        with mock.patch.object(app_mod, "hash_password", side_effect=_rotate_during_hash):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": loser_pw,
                    "confirm": loser_pw,
                },
                follow_redirects=False,
            )

        self.assertEqual(resp.status_code, 400)
        self.assertIn("Current password is incorrect.", resp.text)
        self.assertNotIn(self.password, resp.text)
        self.assertNotIn(loser_pw, resp.text)
        # Winner's password remains intact; loser did not overwrite it.
        self.assertTrue(verify_credential(self.conn, winner_pw))
        self.assertFalse(verify_credential(self.conn, loser_pw))
        set_audits = self.conn.execute(
            "SELECT actor FROM audit_log WHERE action = 'admin.password.set'"
        ).fetchall()
        self.assertEqual([r["actor"] for r in set_audits], ["cli"])
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE account = ?",
                (SETTINGS_PASSWORD_ACCOUNT,),
            ).fetchone()[0],
            1,
        )
        failed_audits = self.conn.execute(
            "SELECT actor, change_json FROM audit_log WHERE action = 'admin.password.failed'"
        ).fetchall()
        self.assertEqual(len(failed_audits), 1)
        self.assertEqual(failed_audits[0]["actor"], PANEL_ACTOR)
        self.assertEqual(
            json.loads(failed_audits[0]["change_json"]),
            {"failure_count": 1, "max_failures": SETTINGS_PASSWORD_MAX_FAILURES},
        )

    def test_settings_db_busy_paths_return_503(self) -> None:
        import aibot.panel.app as app_mod

        csrf = self._login()
        busy_err = sqlite3.OperationalError("database is locked")

        # GET /settings -> 503 when session listing fails with locked DB.
        with mock.patch.object(app_mod, "list_sessions", side_effect=busy_err):
            resp = self.client.get("/settings", follow_redirects=False)
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

        # POST /settings/password -> 503 during throttle read, failure record, and rotation write.
        with mock.patch.object(app_mod, "prune_login_failures", side_effect=busy_err):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": "busy-db-new-password-1",
                    "confirm": "busy-db-new-password-1",
                },
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

        with mock.patch.object(app_mod, "record_login_failure", side_effect=busy_err):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": "wrong-password-busy-db",
                    "new_password": "busy-db-new-password-1",
                    "confirm": "busy-db-new-password-1",
                },
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

        with mock.patch.object(app_mod, "set_credential", side_effect=busy_err):
            resp = self.client.post(
                "/settings/password",
                data={
                    "csrf_token": csrf,
                    "current_password": self.password,
                    "new_password": "busy-db-new-password-1",
                    "confirm": "busy-db-new-password-1",
                },
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

        # POST /settings/sessions/revoke -> 503 on DB busy.
        with mock.patch.object(app_mod, "revoke_session_by_id", side_effect=busy_err):
            resp = self.client.post(
                "/settings/sessions/revoke",
                data={"csrf_token": csrf, "session_id": "0" * 24},
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

        # POST /settings/sessions/revoke-all -> 503 on DB busy.
        with mock.patch.object(app_mod, "revoke_all_sessions_audited", side_effect=busy_err):
            resp = self.client.post(
                "/settings/sessions/revoke-all",
                data={"csrf_token": csrf},
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("Traceback", resp.text)

    def _seed_guild_and_channels(
        self,
        guild_id: str = "555111",
        channels: list[tuple[str, str, str, str | None, str | None]] | None = None,
    ) -> None:
        rows = (
            [
                ("1001", "general", "text", "10", "Community"),
                ("1002", "announcements", "announcement", "10", "Community"),
                ("1003", "voice-lounge", "voice", None, None),
            ]
            if channels is None
            else channels
        )
        now_iso = self.clock().astimezone(timezone.utc).isoformat()
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, last_beat_at, guild_id, version, gateway_connected) "
                "VALUES (1, ?, ?, ?, '2.0.0', 1) "
                "ON CONFLICT(id) DO UPDATE SET guild_id = excluded.guild_id",
                (now_iso, now_iso, guild_id),
            )
            for cid, name, kind, cat_id, cat_name in rows:
                self.conn.execute(
                    "INSERT INTO guild_channels "
                    "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (guild_id, cid, name, kind, cat_id, cat_name, now_iso),
                )

    def test_channels_page_requires_login(self) -> None:
        resp = self.client.get("/channels", follow_redirects=False)
        self.assertEqual(resp.status_code, 303)
        self.assertEqual(resp.headers["location"], "/login")

    def test_channels_allow_persists_and_audits(self) -> None:
        self._seed_guild_and_channels()
        csrf = self._login()

        empty_page = self.client.get("/channels")
        self.assertEqual(empty_page.status_code, 200)
        self.assertIn("No channels are selected", empty_page.text)
        self.assertIn("will not respond anywhere", empty_page.text)
        self.assertIn("Community", empty_page.text)
        self.assertIn("Uncategorized", empty_page.text)
        self.assertIn("general", empty_page.text)

        resp = self.client.post(
            "/channels/allow",
            data={"csrf_token": csrf, "channel_id": "1001"},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 303)
        self.assertEqual(resp.headers["location"], "/channels?notice=channel-allowed")

        selections = self.conn.execute(
            "SELECT guild_id, channel_id, added_by FROM channel_allowlist"
        ).fetchall()
        self.assertEqual(len(selections), 1)
        self.assertEqual(selections[0]["guild_id"], "555111")
        self.assertEqual(selections[0]["channel_id"], "1001")
        self.assertEqual(selections[0]["added_by"], PANEL_ACTOR)

        audits = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'channel.allow'"
        ).fetchall()
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0]["actor"], PANEL_ACTOR)
        self.assertEqual(audits[0]["target"], "555111:1001")
        change = json.loads(audits[0]["change_json"])
        self.assertEqual(change["channel_name"], "general")
        self.assertEqual(change["before"], "denied")
        self.assertEqual(change["after"], "allowed")

    def test_channels_allow_rejects_unknown_channel(self) -> None:
        self._seed_guild_and_channels()
        csrf = self._login()

        resp = self.client.post(
            "/channels/allow",
            data={"csrf_token": csrf, "channel_id": "999999"},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0],
            0,
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action LIKE 'channel.%'"
            ).fetchone()[0],
            0,
        )

    def test_channels_remove_catalog_unavailable_and_csrf_audit(self) -> None:
        self._seed_guild_and_channels()
        csrf = self._login()

        # Allow a catalog channel, then remove it.
        allow_resp = self.client.post(
            "/channels/allow",
            data={"csrf_token": csrf, "channel_id": "1001"},
            follow_redirects=False,
        )
        self.assertEqual(allow_resp.status_code, 303)

        # Bad CSRF on /channels/remove returns 403 and writes csrf.rejected without deleting.
        bad_csrf = self.client.post(
            "/channels/remove",
            data={"csrf_token": "wrong-token", "channel_id": "1001"},
            follow_redirects=False,
        )
        self.assertEqual(bad_csrf.status_code, 403)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0],
            1,
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
            ).fetchone()[0],
            1,
        )

        # Valid remove deletes the selection and writes one channel.remove audit row.
        rem_resp = self.client.post(
            "/channels/remove",
            data={"csrf_token": csrf, "channel_id": "1001"},
            follow_redirects=False,
        )
        self.assertEqual(rem_resp.status_code, 303)
        self.assertEqual(rem_resp.headers["location"], "/channels?notice=channel-removed")
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0],
            0,
        )
        rem_audit = self.conn.execute(
            "SELECT action, target, change_json FROM audit_log WHERE action = 'channel.remove'"
        ).fetchall()
        self.assertEqual(len(rem_audit), 1)
        self.assertEqual(rem_audit[0]["target"], "555111:1001")
        rem_change = json.loads(rem_audit[0]["change_json"])
        self.assertEqual(rem_change["channel_name"], "general")
        self.assertEqual(rem_change["before"], "allowed")
        self.assertEqual(rem_change["after"], "denied")

        # Deleted channel still in allowlist renders under Unavailable channels and can be removed.
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('555111', '888888', '2026-12-06T12:00:00+00:00', 'panel')"
            )
        page = self.client.get("/channels")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Unavailable channels", page.text)
        self.assertIn("888888", page.text)

        rem_unavail = self.client.post(
            "/channels/remove",
            data={"csrf_token": csrf, "channel_id": "888888"},
            follow_redirects=False,
        )
        self.assertEqual(rem_unavail.status_code, 303)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_allowlist").fetchone()[0],
            0,
        )

    def test_channels_ordering_legacy_and_discord_positions(self) -> None:
        # Insert channels in scrambled order that disagrees with both legacy and Discord order.
        channels = [
            ("401", "z-top", "text", None, None),
            ("204", "b-stage-one", "stage", "30", "Zeta Mixed"),
            ("501", "in-cat-10", "text", "10", "Alpha Tied Cat"),
            ("10", "alpha-tie", "text", "30", "Zeta Mixed"),
            ("601", "in-beta-null", "text", "80", "Beta Null Cat"),
            ("203", "a-voice-zero", "voice", "30", "Zeta Mixed"),
            ("29", "A-NULL-DUP", "text", "30", "Zeta Mixed"),
            ("502", "in-cat-9", "text", "9", "Zeta Tied Cat"),
            ("202", "a-text-one", "text", "30", "Zeta Mixed"),
            ("402", "a-voice-top", "voice", None, None),
            ("603", "in-alpha-null-90", "text", "90", "Alpha Null Cat"),
            ("205", "a-voice-null", "voice", "30", "Zeta Mixed"),
            ("9", "zeta-tie", "text", "30", "Zeta Mixed"),
            ("602", "z-alpha-null-100", "text", "100", "Alpha Null Cat"),
            ("301", "b-null-text", "text", "30", "Zeta Mixed"),
            ("100", "a-null-dup", "text", "30", "Zeta Mixed"),
            ("201", "z-text-zero", "text", "30", "Zeta Mixed"),
        ]
        self._seed_guild_and_channels(guild_id="555111", channels=channels)
        self._login()

        def _rendered_ids() -> list[str]:
            page = self.client.get("/channels")
            self.assertEqual(page.status_code, 200)
            return re.findall(
                r'<td data-label="Channel">.*?<code>([^<]+)</code>',
                page.text,
                flags=re.DOTALL,
            )

        # All positions NULL: legacy alphabetical order with uncategorized last.
        self.assertEqual(
            _rendered_ids(),
            [
                "602",
                "603",
                "501",
                "601",
                "100",
                "29",
                "202",
                "205",
                "203",
                "10",
                "301",
                "204",
                "201",
                "9",
                "502",
                "402",
                "401",
            ],
        )

        # Populate positions disagreeing with name and insertion order.
        position_updates = [
            (0, None, "401"),
            (0, None, "402"),
            (0, 0, "201"),
            (1, 0, "202"),
            (2, 0, "10"),
            (2, 0, "9"),
            (None, 0, "100"),
            (None, 0, "29"),
            (None, 0, "301"),
            (0, 0, "203"),
            (1, 0, "204"),
            (None, 0, "205"),
            (0, 1, "502"),
            (0, 1, "501"),
            (0, None, "602"),
            (0, None, "603"),
            (0, None, "601"),
        ]
        with transaction(self.conn):
            self.conn.executemany(
                "UPDATE guild_channels SET position = ?, category_position = ? "
                "WHERE guild_id = '555111' AND channel_id = ?",
                position_updates,
            )

        # Discord order: uncategorized first, text bucket before voice/stage,
        # known positions before NULL within a bucket, numeric ID tie-break for
        # positioned channels (9 before 10) and categories (9 before 10), and
        # name then stored-ID tie-break for NULL-position rows.
        self.assertEqual(
            _rendered_ids(),
            [
                "401",
                "402",
                "201",
                "202",
                "9",
                "10",
                "100",
                "29",
                "301",
                "203",
                "204",
                "205",
                "502",
                "501",
                "602",
                "603",
                "601",
            ],
        )


class TestPanelSetupFlow(unittest.TestCase):
    def setUp(self) -> None:
        if not HAS_FASTAPI:
            raise unittest.SkipTest("fastapi not installed in this environment")

        from aibot.panel.app import connect_panel, create_app

        self._create_app = create_app
        self._connect_panel = connect_panel
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "setup.db"
        self.conn = connect_panel(self.db_path)
        migrate(self.conn)
        seed_features(self.conn, MANIFESTS)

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
            session_secret=None,
        )
        self.app = create_app(
            self.config,
            self.conn,
            now_fn=self.clock,
            sleep_fn=self._sleep_fn,
        )
        secret_row = self.conn.execute(
            "SELECT value_json FROM config WHERE key = ?",
            (SESSION_SECRET_CONFIG_KEY,),
        ).fetchone()
        assert secret_row is not None
        self.session_secret = json.loads(secret_row["value_json"])
        self.cookie_name = session_cookie_name(self.config.env, self.session_secret)
        self.setup_cookie_name = setup_cookie_name(self.session_secret)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "client"):
            self.client.close()
        if hasattr(self, "conn"):
            self.conn.close()
        if hasattr(self, "_tmpdir"):
            self._tmpdir.cleanup()

    def test_fresh_db_redirects_to_setup_and_allows_healthz_and_css(self) -> None:
        for path in ("/", "/login", "/features", "/persona", "/audit", "/api/status"):
            with self.subTest(path=path):
                resp = self.client.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 303)
                self.assertEqual(resp.headers["location"], "/setup")

        for path in ("/login", "/features/deadlock", "/persona", "/logout"):
            with self.subTest(post_path=path):
                resp = self.client.post(path, data={}, follow_redirects=False)
                self.assertEqual(resp.status_code, 403)

        health = self.client.get("/healthz")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok", "db": True})

        css = self.client.get("/static/style.css")
        self.assertEqual(css.status_code, 200)

        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("javascript", js.headers["content-type"])

        settings_js = self.client.get("/static/settings.js")
        self.assertEqual(settings_js.status_code, 200)
        self.assertIn("javascript", settings_js.headers["content-type"])

        setup_page = self.client.get("/setup")
        self.assertEqual(setup_page.status_code, 200)
        self.assertNotIn("/static/settings.js", setup_page.text)
        setup_dom = _inspect_html(setup_page.text)
        self.assertFalse(setup_dom.has_sidebar)
        self.assertFalse(setup_dom.has_sidebar_close)
        self.assertFalse(setup_dom.has_menu_toggle)
        self.assertTrue(setup_dom.has_skip_link)
        self.assertTrue(setup_dom.has_main)
        self.assertTrue(setup_dom.app_js_deferred)
        self.assertEqual(setup_dom.inline_script_count, 0)
        self.assertIn('name="password"', setup_page.text)
        self.assertIn('name="confirm"', setup_page.text)
        self.assertTrue(_extract_csrf(setup_page.text))
        set_cookie = setup_page.headers.get("set-cookie", "")
        self.assertIn(f"{self.setup_cookie_name}=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)

    def test_setup_page_shows_bot_name(self) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status "
                "(id, started_at, guild_id, version, gateway_connected, bot_username) "
                "VALUES (1, '2026-12-06T00:00:00+00:00', '1', '2.0.0', 0, 'SetupBot')"
            )
        page = self.client.get("/setup")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Initial Setup | SetupBot", page.text)
        self.assertNotIn("Bot Admin", page.text)

    def test_setup_validation_csrf_success_and_subsequent_login(self) -> None:
        # Missing nonce cookie -> 403.
        no_nonce = self.client.post(
            "/setup",
            data={
                "csrf_token": "0" * 64,
                "password": "valid-password-1234",
                "confirm": "valid-password-1234",
            },
            follow_redirects=False,
        )
        self.assertEqual(no_nonce.status_code, 403)

        setup_page = self.client.get("/setup")
        self.assertEqual(setup_page.status_code, 200)
        csrf = _extract_csrf(setup_page.text)

        # Bad HMAC -> 403.
        bad_hmac = self.client.post(
            "/setup",
            data={
                "csrf_token": "0" * 64,
                "password": "valid-password-1234",
                "confirm": "valid-password-1234",
            },
            follow_redirects=False,
        )
        self.assertEqual(bad_hmac.status_code, 403)

        # Setup CSRF failures must never write audit rows (prevents unauthenticated log spam).
        csrf_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
        ).fetchone()[0]
        self.assertEqual(csrf_audits, 0)

        # Weak passwords rejected with rule named.
        weak_cases = [
            ("short12345", "12"),
            (" " * 12, "whitespace"),
            ("a" * 1025, "1024"),
        ]
        for bad_pw, expected_rule in weak_cases:
            with self.subTest(expected_rule=expected_rule):
                resp = self.client.post(
                    "/setup",
                    data={"csrf_token": csrf, "password": bad_pw, "confirm": bad_pw},
                    follow_redirects=False,
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn(expected_rule, resp.text.lower())

        # Mismatched confirmation -> 400.
        mismatch = self.client.post(
            "/setup",
            data={
                "csrf_token": csrf,
                "password": "valid-password-1234",
                "confirm": "different-password-1",
            },
            follow_redirects=False,
        )
        self.assertEqual(mismatch.status_code, 400)
        self.assertIn("match", mismatch.text.lower())

        # Valid setup redirects to the dashboard with a notice and sets the session cookie.
        pw = "initial-admin-password-42"
        ok = self.client.post(
            "/setup",
            data={"csrf_token": csrf, "password": pw, "confirm": pw},
            follow_redirects=False,
        )
        self.assertEqual(ok.status_code, 303)
        self.assertEqual(ok.headers["location"], "/?notice=setup-complete")
        self.assertIn(f"{self.cookie_name}=", ok.headers.get("set-cookie", ""))

        cred_count = self.conn.execute("SELECT COUNT(*) FROM admin_credentials").fetchone()[0]
        self.assertEqual(cred_count, 1)
        audit = self.conn.execute(
            "SELECT actor, action, target FROM audit_log WHERE action = 'admin.setup'"
        ).fetchone()
        self.assertIsNotNone(audit)
        self.assertEqual(audit["actor"], PANEL_ACTOR)

        # Session cookie works on dashboard.
        dash = self.client.get(ok.headers["location"])
        self.assertEqual(dash.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', dash.text), ["success"])
        self.assertIn("Setup complete.", dash.text)
        self.assertNotIn("Initial setup is not complete", dash.text)

        # After setup: GET /setup returns 404, repeat POST /setup returns 403.
        self.assertEqual(self.client.get("/setup", follow_redirects=False).status_code, 404)
        repeat = self.client.post(
            "/setup",
            data={"csrf_token": csrf, "password": pw, "confirm": pw},
            follow_redirects=False,
        )
        self.assertEqual(repeat.status_code, 403)

        # Fresh client can log in with the new password; wrong password fails and throttles.
        with TestClient(self.app) as fresh_client:
            for _ in range(3):
                bad_login = fresh_client.post(
                    "/login", data={"password": "wrong-password-123"}, follow_redirects=False
                )
                self.assertEqual(bad_login.status_code, 401)
            self.assertEqual(self.sleeps, [0.5])

            good_login = fresh_client.post(
                "/login", data={"password": pw}, follow_redirects=False
            )
            self.assertEqual(good_login.status_code, 303)
            self.assertEqual(good_login.headers["location"], "/?notice=signed-in")
            self.assertEqual(fresh_client.get("/api/status").status_code, 200)

    def test_concurrent_setup_allows_exactly_one_winner(self) -> None:
        import aibot.panel.app as app_mod

        real_hash = app_mod.hash_password
        barrier = threading.Barrier(2, timeout=5.0)

        def _synchronized_hash(password: str) -> str:
            barrier.wait()
            return real_hash(password, n=1024, r=8, p=1)

        async def _run_race() -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=self.app)
            async with (
                httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
                httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
            ):
                r1 = await c1.get("/setup")
                r2 = await c2.get("/setup")
                csrf1 = _extract_csrf(r1.text)
                csrf2 = _extract_csrf(r2.text)
                with mock.patch.object(app_mod, "hash_password", side_effect=_synchronized_hash):
                    return list(
                        await asyncio.gather(
                            c1.post(
                                "/setup",
                                data={
                                    "csrf_token": csrf1,
                                    "password": "race-winner-password-1",
                                    "confirm": "race-winner-password-1",
                                },
                                follow_redirects=False,
                            ),
                            c2.post(
                                "/setup",
                                data={
                                    "csrf_token": csrf2,
                                    "password": "race-winner-password-2",
                                    "confirm": "race-winner-password-2",
                                },
                                follow_redirects=False,
                            ),
                        )
                    )

        responses = asyncio.run(_run_race())
        statuses = sorted(r.status_code for r in responses)
        self.assertEqual(statuses, [303, 409])

        loser = next(r for r in responses if r.status_code == 409)
        self.assertIn("setup already completed", loser.text.lower())
        self.assertIn('href="/login"', loser.text)

        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_credentials").fetchone()[0],
            1,
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.setup'"
            ).fetchone()[0],
            1,
        )

    def test_cli_set_password_and_reset_password_affect_live_panel(self) -> None:
        # Complete setup through HTTP first.
        setup_page = self.client.get("/setup")
        csrf = _extract_csrf(setup_page.text)
        pw1 = "original-panel-password-1"
        self.assertEqual(
            self.client.post(
                "/setup",
                data={"csrf_token": csrf, "password": pw1, "confirm": pw1},
                follow_redirects=False,
            ).status_code,
            303,
        )
        self.assertEqual(self.client.get("/api/status").status_code, 200)

        repo_root = Path(__file__).resolve().parent.parent
        cli_env = os.environ.copy()
        for k in list(cli_env):
            if k.startswith("AIBOT_") or k == "DISCORD_TOKEN":
                del cli_env[k]
        cli_env["AIBOT_DB_PATH"] = str(self.db_path)

        # Rotate password via CLI --stdin: existing session revoked, old password fails, new works.
        pw2 = "rotated-panel-password-2"
        rot = subprocess.run(
            [sys.executable, "-m", "aibot", "admin", "set-password", "--stdin"],
            cwd=repo_root,
            env=cli_env,
            input=f"{pw2}\n",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(rot.returncode, 0, msg=rot.stderr)
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        self.assertEqual(
            self.client.post("/login", data={"password": pw1}, follow_redirects=False).status_code,
            401,
        )
        self.assertEqual(
            self.client.post("/login", data={"password": pw2}, follow_redirects=False).status_code,
            303,
        )
        self.assertEqual(self.client.get("/api/status").status_code, 200)

        # Reset without --force exits 1 and leaves session & login working.
        dry = subprocess.run(
            [sys.executable, "-m", "aibot", "admin", "reset-password"],
            cwd=repo_root,
            env=cli_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 1)
        self.assertEqual(self.client.get("/api/status").status_code, 200)

        old_session_cookie = self.client.cookies.get(self.cookie_name)
        self.assertTrue(old_session_cookie)

        # Reset with --force removes row, revokes sessions, and returns panel to setup mode.
        reset = subprocess.run(
            [sys.executable, "-m", "aibot", "admin", "reset-password", "--force"],
            cwd=repo_root,
            env=cli_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(reset.returncode, 0, msg=reset.stderr)

        for path in ("/", "/login"):
            redir = self.client.get(path, follow_redirects=False)
            self.assertEqual(redir.status_code, 303)
            self.assertEqual(redir.headers["location"], "/setup")
        self.assertEqual(self.client.get("/setup").status_code, 200)

        # Re-run setup, then confirm the pre-reset session cookie returns 401.
        with TestClient(self.app) as resetup_client:
            re_setup_page = resetup_client.get("/setup")
            self.assertEqual(re_setup_page.status_code, 200)
            re_csrf = _extract_csrf(re_setup_page.text)
            pw3 = "post-reset-panel-password-3"
            re_done = resetup_client.post(
                "/setup",
                data={"csrf_token": re_csrf, "password": pw3, "confirm": pw3},
                follow_redirects=False,
            )
            self.assertEqual(re_done.status_code, 303)
            self.assertEqual(resetup_client.get("/api/status").status_code, 200)

        with TestClient(self.app) as stale_client:
            stale_client.cookies.set(self.cookie_name, old_session_cookie)
            self.assertEqual(stale_client.get("/api/status").status_code, 401)

    def test_setup_csrf_cross_client_missing_field_and_post_after_configured(self) -> None:
        # Client A's nonce cookie with client B's CSRF token is rejected without auditing.
        with TestClient(self.app) as client_a, TestClient(self.app) as client_b:
            page_a = client_a.get("/setup")
            page_b = client_b.get("/setup")
            self.assertEqual(page_a.status_code, 200)
            self.assertEqual(page_b.status_code, 200)
            csrf_b = _extract_csrf(page_b.text)

            cross = client_a.post(
                "/setup",
                data={
                    "csrf_token": csrf_b,
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(cross.status_code, 403)

            # Setup POST with a valid nonce and a missing csrf_token field is rejected.
            missing_field = client_a.post(
                "/setup",
                data={
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(missing_field.status_code, 403)

            csrf_audits = self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
            ).fetchone()[0]
            self.assertEqual(csrf_audits, 0)

            # Complete setup with client B's matching nonce and token.
            done = client_b.post(
                "/setup",
                data={
                    "csrf_token": csrf_b,
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(done.status_code, 303)

        # Setup POST after a credential exists returns 403 even without the nonce cookie.
        with TestClient(self.app) as no_cookie_client:
            self.assertNotIn(self.setup_cookie_name, no_cookie_client.cookies)
            after_done = no_cookie_client.post(
                "/setup",
                data={
                    "password": "another-password-5678",
                    "confirm": "another-password-5678",
                },
                follow_redirects=False,
            )
            self.assertEqual(after_done.status_code, 403)

    def test_setup_get_reuses_valid_nonce_and_first_token_succeeds_after_second_get(
        self,
    ) -> None:
        first = self.client.get("/setup")
        self.assertEqual(first.status_code, 200)
        first_set_cookie = first.headers.get("set-cookie", "")
        self.assertIn(f"{self.setup_cookie_name}=", first_set_cookie)
        self.assertIn("Max-Age=3600", first_set_cookie)
        self.assertIn("HttpOnly", first_set_cookie)
        self.assertIn("SameSite=lax", first_set_cookie)

        first_nonce = self.client.cookies.get(self.setup_cookie_name)
        self.assertIsNotNone(first_nonce)
        assert first_nonce is not None
        self.assertRegex(first_nonce, r"^[0-9a-f]{64}$")
        first_csrf = _extract_csrf(first.text)

        second = self.client.get("/setup")
        self.assertEqual(second.status_code, 200)
        second_set_cookie = second.headers.get("set-cookie", "")
        self.assertIn(f"{self.setup_cookie_name}={first_nonce}", second_set_cookie)
        self.assertIn("Max-Age=3600", second_set_cookie)
        self.assertIn("Path=/", second_set_cookie)
        self.assertIn("HttpOnly", second_set_cookie)
        self.assertIn("SameSite=lax", second_set_cookie)
        self.assertEqual(second.cookies.get(self.setup_cookie_name), first_nonce)
        self.assertEqual(self.client.cookies.get(self.setup_cookie_name), first_nonce)
        second_csrf = _extract_csrf(second.text)
        self.assertEqual(second_csrf, first_csrf)

        done = self.client.post(
            "/setup",
            data={
                "csrf_token": first_csrf,
                "password": "double-load-password-1234",
                "confirm": "double-load-password-1234",
            },
            follow_redirects=False,
        )
        self.assertEqual(done.status_code, 303)
        self.assertEqual(done.headers["location"], "/?notice=setup-complete")
        self.assertFalse(needs_setup(self.conn))
        self.assertIsNotNone(get_credential_hash(self.conn))

    def test_setup_get_replaces_malformed_nonce_cookie(self) -> None:
        malformed_values = [
            "",
            "not-a-valid-nonce",
            "a" * 63,
            "a" * 65,
            "g" * 64,
            " " * 64,
        ]
        for bad_nonce in malformed_values:
            with self.subTest(bad_nonce=bad_nonce):
                with TestClient(self.app) as client:
                    resp = client.get(
                        "/setup",
                        headers={"Cookie": f"{self.setup_cookie_name}={bad_nonce}"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertIn('name="password"', resp.text)
                    set_cookie = resp.headers.get("set-cookie", "")
                    self.assertIn(f"{self.setup_cookie_name}=", set_cookie)
                    self.assertIn("Max-Age=3600", set_cookie)
                    self.assertIn("HttpOnly", set_cookie)
                    self.assertIn("SameSite=lax", set_cookie)
                    fresh_nonce = resp.cookies.get(self.setup_cookie_name)
                    self.assertIsNotNone(fresh_nonce)
                    assert fresh_nonce is not None
                    self.assertNotEqual(fresh_nonce, bad_nonce)
                    self.assertRegex(fresh_nonce, r"^[0-9a-f]{64}$")
                    self.assertEqual(client.cookies.get(self.setup_cookie_name), fresh_nonce)
                    self.assertTrue(_extract_csrf(resp.text))

        # Submitting with the freshly issued nonce and token completes setup.
        with TestClient(self.app) as client:
            resp = client.get(
                "/setup",
                headers={"Cookie": f"{self.setup_cookie_name}=malformed!"},
            )
            self.assertEqual(resp.status_code, 200)
            csrf = _extract_csrf(resp.text)
            done = client.post(
                "/setup",
                data={
                    "csrf_token": csrf,
                    "password": "recovered-nonce-password-1",
                    "confirm": "recovered-nonce-password-1",
                },
                follow_redirects=False,
            )
            self.assertEqual(done.status_code, 303)
            self.assertFalse(needs_setup(self.conn))
            self.assertIsNotNone(get_credential_hash(self.conn))

    def test_setup_busy_db_returns_503_and_rolls_back_credential_on_session_failure(self) -> None:
        import aibot.panel.app as app_mod

        setup_page = self.client.get("/setup")
        self.assertEqual(setup_page.status_code, 200)
        csrf = _extract_csrf(setup_page.text)

        # Busy DB during needs_setup check on GET /setup returns 503, not 500.
        with mock.patch.object(
            app_mod,
            "needs_setup",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            busy_get = self.client.get("/setup", follow_redirects=False)
            self.assertEqual(busy_get.status_code, 503)
            self.assertIn("unavailable", busy_get.text.lower())
            self.assertNotIn("Traceback", busy_get.text)

            busy_post = self.client.post(
                "/setup",
                data={
                    "csrf_token": csrf,
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(busy_post.status_code, 503)
            self.assertNotIn("Traceback", busy_post.text)

        # Busy DB during set_credential returns 503, not 500, and leaves no credential.
        with mock.patch.object(
            app_mod,
            "set_credential",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            busy_cred = self.client.post(
                "/setup",
                data={
                    "csrf_token": csrf,
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(busy_cred.status_code, 503)
            self.assertNotIn("Traceback", busy_cred.text)
        self.assertTrue(needs_setup(self.conn))

        # Busy DB during create_session returns 503 and rolls back the credential + setup audit.
        with mock.patch.object(
            app_mod,
            "create_session",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            busy_sess = self.client.post(
                "/setup",
                data={
                    "csrf_token": csrf,
                    "password": "valid-password-1234",
                    "confirm": "valid-password-1234",
                },
                follow_redirects=False,
            )
            self.assertEqual(busy_sess.status_code, 503)
            self.assertNotIn("Traceback", busy_sess.text)

        self.assertTrue(needs_setup(self.conn))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_credentials").fetchone()[0],
            0,
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.setup'"
            ).fetchone()[0],
            0,
        )

    def test_generated_session_secret_reused_across_two_create_app_calls(self) -> None:
        fresh_db = Path(self._tmpdir.name) / "shared_secret.db"
        init_conn = self._connect_panel(fresh_db)
        try:
            migrate(init_conn)
            seed_features(init_conn, MANIFESTS)
        finally:
            init_conn.close()

        cfg = Config(
            env="test",
            db_path=fresh_db,
            guild_id=None,
            discord_token=None,
            log_level="INFO",
            session_secret=None,
        )

        app1 = self._create_app(cfg, now_fn=self.clock)
        with TestClient(app1) as client1:
            row1 = app1.state.db_conn.execute(
                "SELECT value_json FROM config WHERE key = ?",
                (SESSION_SECRET_CONFIG_KEY,),
            ).fetchone()
            self.assertIsNotNone(row1)
            secret1 = json.loads(row1["value_json"])
            cookie_name1 = session_cookie_name(cfg.env, secret1)

            setup_page = client1.get("/setup")
            self.assertEqual(setup_page.status_code, 200)
            csrf = _extract_csrf(setup_page.text)
            done = client1.post(
                "/setup",
                data={
                    "csrf_token": csrf,
                    "password": "reused-secret-password-1",
                    "confirm": "reused-secret-password-1",
                },
                follow_redirects=False,
            )
            self.assertEqual(done.status_code, 303)
            session_cookie = client1.cookies.get(cookie_name1)
            self.assertTrue(session_cookie)

        app2 = self._create_app(cfg, now_fn=self.clock)
        with TestClient(app2) as client2:
            row2 = app2.state.db_conn.execute(
                "SELECT value_json FROM config WHERE key = ?",
                (SESSION_SECRET_CONFIG_KEY,),
            ).fetchone()
            self.assertIsNotNone(row2)
            self.assertEqual(json.loads(row2["value_json"]), secret1)

            client2.cookies.set(cookie_name1, session_cookie)
            self.assertEqual(client2.get("/api/status").status_code, 200)


if __name__ == "__main__":
    unittest.main()
