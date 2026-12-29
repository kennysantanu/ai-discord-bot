"""Authenticated chat settings tests with isolated databases and fake providers."""

import asyncio
from dataclasses import replace
from html.parser import HTMLParser
import json
import re
import shutil
import sqlite3
import stat
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from urllib.parse import urlencode
from unittest.mock import AsyncMock, patch

try:
    from cryptography.fernet import Fernet
    import httpx
    from aibot.bot.chat import FAILURE_REPLY, MentionChat
    from aibot.core.chat_privacy import _phone_library
    from aibot.core.chat_provider import ChatProvider, ChatProviderError, PROBE_PROMPT, SYSTEM_INSTRUCTION
    from aibot.panel.app import connect_panel, create_app

    HAS_PANEL_DEPS = True
except ModuleNotFoundError:
    HAS_PANEL_DEPS = False

from aibot.core.chat_settings import (
    PRIVACY_FIELDS, ChatSettingsUpdate, KeyAction, load_chat_settings_row, load_runtime_chat_settings,
    update_chat_settings,
)
from aibot.core.config import Config, Secret, load_config
from aibot.core.db import transaction
from aibot.core.migrate import default_migrations_dir, migrate
from aibot.core.registry import MANIFESTS, seed_features, set_desired
from aibot.panel.auth import create_credential, create_session, csrf_token, session_cookie_name


class _ChatPanelFixture(unittest.IsolatedAsyncioTestCase):
    """Disposable migrated database, fixture credentials, and a fake provider."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.key_file = self.path / "fixture.key"
        self.key_file.write_bytes(Fernet.generate_key())
        self.config = Config("test", self.path / "panel.db", 7, None, "WARNING",
                             session_secret=Secret("fixture-session-secret"), chat_key_file=self.key_file)
        self.conn = connect_panel(self.config.db_path)
        migrate(self.conn)
        create_credential(self.conn, "fixture-password-123", actor="test", n=1024, r=8, p=1)
        self.app = create_app(self.config, self.conn)
        self.provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())
        self.app.state.chat_provider = self.provider
        token = create_session(self.conn, "fixture-session-secret")
        self.csrf = csrf_token("fixture-session-secret", token)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.client.cookies.set(
            session_cookie_name("test", "fixture-session-secret"),
            token,
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.app.state.chat_provider.close()
        self.conn.close()
        self.tmp.cleanup()

    def form(self, *, include_enabled: bool = True, **changes):
        row = load_chat_settings_row(self.conn)
        data = dict(csrf_token=self.csrf, revision=str(row.revision), fallback_reply=row.fallback_reply,
                    base_url=row.base_url or "", model=row.model or "", api_key="")
        if include_enabled and row.enabled:
            data["enabled"] = "on"
        data.update(changes)
        return data

    async def save_provider(self, **changes):
        return await self.client.post("/chat/model", data=self.form(
            base_url="HTTPS://PROVIDER.EXAMPLE:443/v1/", model="fixture-model", enabled="on", **changes))

    def _set_chat_feature(
        self,
        *,
        desired: bool,
        status: str,
        revision: int = 0,
        applied_revision: int = 0,
        reason: str | None = None,
    ) -> None:
        seed_features(self.conn, MANIFESTS)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features "
                "SET desired = ?, revision = ?, applied_revision = ?, status = ?, reason = ? "
                "WHERE key = 'chat'",
                (1 if desired else 0, revision, applied_revision, status, reason),
            )

    def _enable_chat_feature(self) -> None:
        self._set_chat_feature(desired=True, status="applied", revision=1, applied_revision=1)


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatPanel(_ChatPanelFixture):
    async def test_chat_route_auth_and_cache_control(self):
        pages = ("/chat/behavior", "/chat/model", "/chat/profiles", "/chat/tools", "/chat/privacy")

        legacy = await self.client.get("/chat?notice=chat-saved&extra=1", follow_redirects=False)
        self.assertEqual(legacy.status_code, 303)
        self.assertEqual(legacy.headers["location"], "/features")
        self.assertEqual(legacy.headers["cache-control"], "no-store")

        for path in pages:
            with self.subTest(authenticated_get=path):
                resp = await self.client.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers["cache-control"], "no-store")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test") as anon:
            for path in ("/chat", *pages):
                for method in (anon.get, anon.post):
                    with self.subTest(anon=method.__name__, path=path):
                        resp = await method(path, follow_redirects=False)
                        self.assertEqual(resp.status_code, 303)
                        self.assertEqual(resp.headers["location"], "/login")
                        self.assertEqual(resp.headers["cache-control"], "no-store")

        saved = await self.save_provider(api_key="fixture-key")
        self.assertEqual(saved.status_code, 303)
        self.provider.probe.reset_mock()
        before = load_chat_settings_row(self.conn)
        legacy_post = await self.client.post(
            "/chat",
            data={"csrf_token": self.csrf, "revision": str(before.revision), "action": "disable"},
            follow_redirects=False,
        )
        self.assertEqual(legacy_post.status_code, 405)
        self.assertEqual(legacy_post.headers.get("allow"), "GET")
        self.assertEqual(legacy_post.headers["cache-control"], "no-store")
        self.assertEqual(load_chat_settings_row(self.conn), before)
        self.provider.probe.assert_not_awaited()

    async def test_auth_csrf_no_store_and_get_no_probe(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test") as anon:
            for method in (anon.get, anon.post):
                r = await method("/chat/model", follow_redirects=False)
                self.assertEqual(r.status_code, 303)
                self.assertEqual(r.headers["location"], "/login")
                self.assertEqual(r.headers["cache-control"], "no-store")
        before = load_chat_settings_row(self.conn)
        r = await self.client.post("/chat/model", data={"revision": "0", "api_key": "DO_NOT_ECHO"})
        self.assertEqual(r.status_code, 403)
        self.assertNotIn("DO_NOT_ECHO", r.text)
        self.assertEqual(load_chat_settings_row(self.conn), before)
        csrf_audit = self.conn.execute(
            "SELECT target, change_json FROM audit_log WHERE action = 'csrf.rejected' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertIsNotNone(csrf_audit)
        self.assertEqual(csrf_audit["target"], "/chat/model")
        self.assertEqual(json.loads(csrf_audit["change_json"]), {"method": "POST", "path": "/chat/model"})
        page = await self.client.get("/chat/model?api_key=DO_NOT_ECHO")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertIn('name="api_key" type="password"', page.text)
        self.assertNotIn("DO_NOT_ECHO", page.text)
        self.provider.probe.assert_not_awaited()

    async def test_encrypted_write_only_persistence_redacted_page_and_audit(self):
        secret = "fixture-only-provider-secret"
        r = await self.save_provider(api_key=secret)
        self.assertEqual(r.status_code, 303, r.text)
        self.assertEqual(r.headers["location"], "/chat/model?notice=chat-saved")
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", Secret(secret))
        row = load_chat_settings_row(self.conn)
        self.assertEqual(row.revision, 1)
        self.assertTrue(row.enabled)
        self.assertIsNotNone(row.api_key_ciphertext)
        dump = "\n".join(self.conn.iterdump())
        self.assertNotIn(secret, dump)
        self.assertNotIn(self.key_file.read_text(), dump)
        audit = self.conn.execute("SELECT change_json FROM audit_log WHERE action='chat.settings.update'").fetchone()[0]
        self.assertNotIn(row.api_key_ciphertext, audit)
        page = await self.client.get("/chat/model")
        self.assertIn("configured", page.text)
        self.assertNotIn(secret, page.text)
        self.assertNotIn(row.api_key_ciphertext, page.text)

    async def test_failed_probe_keeps_live_settings_and_redacts_candidate_and_error(self):
        await self.save_provider()
        before = load_chat_settings_row(self.conn)
        async def failed(*_):
            raise ChatProviderError("upstream_status")
        self.provider.probe.side_effect = failed
        r = await self.client.post(
            "/chat/model?notice=chat-saved", data=self.form(model="new-model", api_key="PRIVATE_CANDIDATE"),
        )
        self.assertEqual(r.status_code, 400)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', r.text), ["error"])
        self.assertIn(
            'class="alert alert-error chat-error" role="alert">Provider verification failed.',
            r.text,
        )
        self.assertNotIn("PRIVATE_CANDIDATE", r.text)
        self.assertNotIn("PRIVATE_CANDIDATE", "\n".join(self.conn.iterdump()))
        self.assertEqual(load_chat_settings_row(self.conn), before)

    async def test_missing_chat_schema_get_and_post_fail_closed(self):
        old_migrations = self.path / "migrations-005"
        old_migrations.mkdir()
        with default_migrations_dir() as source:
            for migration in source.glob("*.sql"):
                if int(migration.name.split("_", 1)[0]) <= 5:
                    shutil.copyfile(migration, old_migrations / migration.name)
        old_config = replace(self.config, db_path=self.path / "old.db")
        old_conn = connect_panel(old_config.db_path)
        try:
            self.assertEqual(migrate(old_conn, old_migrations), [1, 2, 3, 4, 5])
            create_credential(old_conn, "fixture-password-123", actor="test", n=1024, r=8, p=1)
            token = create_session(old_conn, "fixture-session-secret")
            old_app = create_app(old_config, old_conn)
            old_app.state.chat_provider = self.provider
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=old_app),
                                         base_url="http://test") as client:
                client.cookies.set(session_cookie_name("test", "fixture-session-secret"), token)
                form = dict(csrf_token=csrf_token("fixture-session-secret", token),
                            revision="0", fallback_reply="zzz", api_key="PRIVATE_CANDIDATE")
                for path in ("/chat/behavior", "/chat/model", "/chat/profiles", "/chat/tools", "/chat/privacy"):
                    with self.subTest(method="get", path=path):
                        response = await client.get(path)
                        self.assertEqual(response.status_code, 503)
                        self.assertEqual(response.text, "Chat settings unavailable.")
                        self.assertEqual(response.headers["cache-control"], "no-store")
                response = await client.post("/chat/model", data=form)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.text, "Chat settings unavailable.")
                self.assertEqual(response.headers["cache-control"], "no-store")
            self.provider.probe.assert_not_awaited()
        finally:
            old_conn.close()

    async def test_error_redraw_unavailable_returns_generic_503(self):
        cases = (
            ({"revision": "1"}, None),
            ({"revision": "invalid"}, None),
            ({"enabled": "on", "base_url": "https://provider.example/v1", "model": "fixture"},
             ChatProviderError("upstream_status")),
        )
        for changes, probe_error in cases:
            with self.subTest(changes=changes):
                before = load_chat_settings_row(self.conn)
                self.provider.probe.side_effect = probe_error
                with patch("aibot.panel.app.load_chat_settings_view",
                           side_effect=sqlite3.OperationalError("PRIVATE_DB_DETAIL")):
                    response = await self.client.post("/chat/model", data=self.form(**changes))
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.text, "Chat settings unavailable.")
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(load_chat_settings_row(self.conn), before)

    async def test_missing_chat_row_error_redraw_returns_generic_503(self):
        form = self.form()
        self.conn.execute("DELETE FROM chat_settings")
        response = await self.client.post("/chat/model", data=form)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.text, "Chat settings unavailable.")

    async def test_probe_diagnostics_fixed_categories_and_generic_public_error(self):
        before = load_chat_settings_row(self.conn)
        for category, expected in (("destination_rejected", "destination_rejected"),
                                   ("deadline", "deadline"),
                                   ("upstream_status", "upstream_status"),
                                   ("local_credentials_rejected", "local_credentials_rejected"),
                                   ("PRIVATE_DIAGNOSTIC", "transport_error")):
            with self.subTest(category=category):
                self.provider.probe.side_effect = ChatProviderError(category)
                with self.assertLogs("aibot.panel.http", level="WARNING") as logs:
                    response = await self.save_provider(api_key="PRIVATE_CANDIDATE")
                self.assertEqual(response.status_code, 400)
                self.assertIn("Provider verification failed. Settings were not saved.", response.text)
                self.assertNotIn(category, response.text)
                self.assertNotIn("PRIVATE_CANDIDATE", response.text)
                self.assertEqual([record.category for record in logs.records], [expected])
                for record in logs.records:
                    self.assertIsNone(record.exc_info)
                self.assertNotIn("PRIVATE_", repr([record.__dict__ for record in logs.records]))
                self.assertEqual(load_chat_settings_row(self.conn), before)

    async def test_probe_outside_transaction_and_lock_then_cas_rejects_race(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(*_):
            self.assertFalse(self.conn.in_transaction)
            self.assertTrue(self.app.state.db_lock.acquire(blocking=False))
            self.app.state.db_lock.release()
            entered.set()
            await release.wait()
        self.provider.probe.side_effect = delayed
        pending = asyncio.create_task(self.save_provider())
        await entered.wait()
        # A separate connection models an independent admin or bot process.
        other = connect_panel(self.config.db_path)
        try:
            update_chat_settings(other, ChatSettingsUpdate(0, False, "changed while probing", None, None),
                                 key_file=None, actor="other")
        finally:
            other.close()
        release.set()
        result = await pending
        self.assertEqual(result.status_code, 409)
        row = load_chat_settings_row(self.conn)
        self.assertFalse(row.enabled)
        self.assertIsNone(row.base_url)
        self.assertEqual(row.fallback_reply, "changed while probing")

    async def test_busy_chat_writes_do_not_stall_health_handler(self):
        await self.save_provider()
        before = load_chat_settings_row(self.conn)
        self.conn.execute("PRAGMA busy_timeout=500")
        loop = asyncio.get_running_loop()
        other = connect_panel(self.config.db_path)
        try:
            for label, form in (
                ("fallback_edit", self.form(fallback_reply="busy edit")),
                ("disable_checkbox", self.form(include_enabled=False)),
            ):
                with self.subTest(case=label):
                    entered = asyncio.Event()

                    def trace(statement):
                        if statement == "BEGIN IMMEDIATE":
                            loop.call_soon_threadsafe(entered.set)

                    other.execute("BEGIN IMMEDIATE")
                    self.conn.set_trace_callback(trace)
                    pending = asyncio.create_task(self.client.post("/chat/model", data=form))
                    try:
                        await asyncio.wait_for(entered.wait(), 2)
                        self.assertFalse(pending.done(), "chat exhausted the busy timeout before the event loop resumed")
                        health = await asyncio.wait_for(self.client.get("/healthz"), 0.25)
                        self.assertEqual(health.status_code, 200)
                        self.assertFalse(pending.done())
                    finally:
                        response = await asyncio.wait_for(pending, 2)
                        self.conn.set_trace_callback(None)
                        other.execute("ROLLBACK")
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.text, "Chat settings unavailable.")
                    self.assertEqual(load_chat_settings_row(self.conn), before)
        finally:
            self.conn.set_trace_callback(None)
            other.close()

    async def test_chat_page_redraw_and_preparation_do_not_stall_health_handler(self):
        import threading
        from aibot.panel import app as panel_app

        cases = (
            ("load_chat_settings_view", None, 200),
            ("load_chat_settings_view", {"revision": "invalid"}, 400),
            ("prepare_chat_settings_update", {"fallback_reply": "new reply"}, 303),
        )
        loop = asyncio.get_running_loop()
        for target, changes, expected_status in cases:
            with self.subTest(target=target, changes=changes):
                entered, release = asyncio.Event(), threading.Event()
                original = getattr(panel_app, target)
                form = self.form(**changes) if changes is not None else None

                def delayed(*args, **kwargs):
                    loop.call_soon_threadsafe(entered.set)
                    if not release.wait(2):
                        raise AssertionError("chat settings work blocked the event loop")
                    return original(*args, **kwargs)

                with patch.object(panel_app, target, side_effect=delayed):
                    request = (
                        self.client.get("/chat/model")
                        if form is None
                        else self.client.post("/chat/model", data=form)
                    )
                    pending = asyncio.create_task(request)
                    try:
                        await asyncio.wait_for(entered.wait(), 2)
                        self.assertFalse(pending.done())
                        health = await asyncio.wait_for(self.client.get("/healthz"), 1)
                        self.assertEqual(health.status_code, 200)
                        self.assertFalse(pending.done())
                    finally:
                        release.set()
                        response = await asyncio.wait_for(pending, 2)
                self.assertEqual(response.status_code, expected_status)

    async def test_stale_before_probe_and_invalid_input_preserve_live_settings(self):
        await self.save_provider()
        self.provider.probe.reset_mock()
        for changes, status in [({"revision": "0"}, 409), ({"revision": "-1"}, 400),
                                ({"fallback_reply": "x" * 2001}, 400),
                                ({"base_url": "https://user:pass@provider.example/v1"}, 400),
                                ({"api_key": "candidate", "clear_key": "on"}, 400)]:
            before = load_chat_settings_row(self.conn)
            r = await self.client.post("/chat/model", data=self.form(**changes))
            self.assertEqual(r.status_code, status, r.text)
            self.assertEqual(load_chat_settings_row(self.conn), before)
        self.provider.probe.assert_not_awaited()

    async def test_origin_change_requires_replace_or_clear_never_sends_retained_key(self):
        await self.save_provider(api_key="old-fixture-key")
        self.provider.probe.reset_mock()
        r = await self.client.post("/chat/model", data=self.form(base_url="https://other.example/v1"))
        self.assertEqual(r.status_code, 400)
        self.provider.probe.assert_not_awaited()
        same_origin = await self.client.post("/chat/model", data=self.form(base_url="https://provider.example/v2"))
        self.assertEqual(same_origin.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v2", "fixture-model", Secret("old-fixture-key"))
        self.provider.probe.reset_mock()
        switched = await self.client.post("/chat/model", data=self.form(base_url="https://other.example/v1", clear_key="on"))
        self.assertEqual(switched.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://other.example/v1", "fixture-model", None)
        self.assertIsNone(load_chat_settings_row(self.conn).api_key_ciphertext)

    async def test_off_and_fallback_edits_work_without_secret_or_healthy_provider(self):
        seed_features(self.conn, MANIFESTS)
        await self.save_provider(api_key="fixture-key")
        stored_ciphertext = load_chat_settings_row(self.conn).api_key_ciphertext
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")
        page = await self.client.get("/chat/model")
        self.assertIn("unreadable", page.text)
        self.assertIn("Replacing the key requires a readable encryption file. Clearing the key does not.", page.text)
        edited = await self.client.post("/chat/model", data=self.form(fallback_reply="offline reply"))
        self.assertEqual(edited.status_code, 303)
        self.assertEqual(edited.headers["location"], "/chat/model?notice=chat-saved")
        disabled = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(disabled.status_code, 303)
        self.assertEqual(disabled.headers["location"], "/chat/model?notice=chat-saved")
        after_disable = load_chat_settings_row(self.conn)
        self.assertFalse(after_disable.enabled)
        self.assertEqual(after_disable.api_key_ciphertext, stored_ciphertext)
        self.assertEqual(after_disable.fallback_reply, "offline reply")
        self.provider.probe.assert_not_awaited()
        enabled = await self.client.post("/chat/model", data=self.form(enabled="on"))
        self.assertEqual(enabled.status_code, 400)
        changed = await self.client.post("/chat/model", data=self.form(model="new-model"))
        self.assertEqual(changed.status_code, 400)
        self.provider.probe.assert_not_awaited()
        self.provider.probe.side_effect = None
        cleared = await self.client.post("/chat/model", data=self.form(clear_key="on", enabled="on"))
        self.assertEqual(cleared.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", None)

    async def test_unreadable_ciphertext_can_be_replaced(self):
        await self.save_provider(api_key="old-key")
        self.key_file.write_bytes(Fernet.generate_key())
        r = await self.client.post("/chat/model", data=self.form(api_key="replacement-fixture"))
        self.assertEqual(r.status_code, 303)
        self.assertEqual(load_runtime_chat_settings(self.conn, key_file=self.key_file).api_key,
                         Secret("replacement-fixture"))

    async def test_panel_key_status_does_not_guarantee_bot_mount_readability(self):
        from tests.test_chat_listener import message

        await self.save_provider(api_key="fixture-key")
        self.conn.execute("INSERT INTO channel_allowlist VALUES ('7','10','now','test')")
        different_key = self.path / "different.key"
        different_key.write_bytes(Fernet.generate_key())
        for bot_key in (different_key, self.path / "missing.key"):
            with self.subTest(bot_key=bot_key.name):
                page = await self.client.get("/chat/model")
                self.assertIn("configured", page.text)
                provider = SimpleNamespace(complete=AsyncMock())
                chat = MentionChat(replace(self.config, chat_key_file=bot_key), self.conn, provider)
                msg = message()
                with self.assertLogs("aibot.bot.chat", level="WARNING") as logs:
                    await chat.handle(msg, 99)
                self.assertEqual(msg.reply.call_args.args, (FAILURE_REPLY,))
                self.assertEqual(msg.reply.call_args.kwargs["allowed_mentions"].to_dict(), {"parse": []})
                self.assertFalse(msg.reply.call_args.kwargs["mention_author"])
                provider.complete.assert_not_awaited()
                self.assertNotIn("fixture-key", repr([record.__dict__ for record in logs.records]))

    async def test_save_disabling_with_changed_tuple_skips_unhealthy_provider(self):
        await self.save_provider()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")
        r = await self.client.post("/chat/model", data=self.form(include_enabled=False, model="changed-model"))
        self.assertEqual(r.status_code, 303)
        self.assertFalse(load_chat_settings_row(self.conn).enabled)
        self.provider.probe.assert_not_awaited()

    async def test_disable_with_unreadable_key_and_same_origin_provider_edit(self):
        await self.save_provider(api_key="fixture-key")
        stored = load_chat_settings_row(self.conn).api_key_ciphertext
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("deadline")
        response = await self.client.post("/chat/model", data=self.form(
            include_enabled=False, base_url="https://provider.example/v2", model="changed-model"))
        self.assertEqual(response.status_code, 303)
        row = load_chat_settings_row(self.conn)
        self.assertFalse(row.enabled)
        self.assertEqual(row.base_url, "https://provider.example/v2")
        self.assertEqual(row.model, "changed-model")
        self.assertEqual(row.api_key_ciphertext, stored)
        self.provider.probe.assert_not_awaited()
        response = await self.client.post("/chat/model", data=self.form(model="another-model"))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn), row)
        self.provider.probe.assert_not_awaited()

    async def test_tampered_row_origin_never_probed_with_old_key(self):
        await self.save_provider(api_key="old-key")
        self.conn.execute("UPDATE chat_settings SET base_url='https://other.example/v1'")
        self.provider.probe.reset_mock()
        page = await self.client.get("/chat/model")
        self.assertIn("unreadable", page.text)
        r = await self.client.post("/chat/model", data=self.form(model="new-model"))
        self.assertEqual(r.status_code, 400)
        self.provider.probe.assert_not_awaited()

    async def test_malformed_tampered_origin_shows_unreadable_and_can_disable_or_clear(self):
        # 1. Enabled row with stored key and malformed URL: blanking only Base URL disables while retaining key.
        await self.save_provider(api_key="fixture-key")
        stored_ciphertext = load_chat_settings_row(self.conn).api_key_ciphertext
        self.conn.execute("UPDATE chat_settings SET base_url='http://[bad'")
        self.provider.probe.reset_mock()

        page = await self.client.get("/chat/model")
        self.assertEqual(page.status_code, 200)
        text = " ".join(page.text.split())
        self.assertIn("unreadable", text)
        self.assertIn("If the saved base URL is invalid, blank it in the same save.", text)
        self.assertIn(
            "If you enter a valid URL in its place, clear or replace the stored key in the same save.",
            text,
        )

        before_bad = load_chat_settings_row(self.conn)
        rejected = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn), before_bad)
        self.provider.probe.assert_not_awaited()

        disabled_blank_url = await self.client.post(
            "/chat/model", data=self.form(include_enabled=False, base_url=""),
        )
        self.assertEqual(disabled_blank_url.status_code, 303)
        self.assertEqual(disabled_blank_url.headers["location"], "/chat/model?notice=chat-saved")
        after_blank_url = load_chat_settings_row(self.conn)
        self.assertFalse(after_blank_url.enabled)
        self.assertIsNone(after_blank_url.base_url)
        self.assertEqual(after_blank_url.api_key_ciphertext, stored_ciphertext)
        self.provider.probe.assert_not_awaited()

        # 2. Fresh enabled fixture: blanking both provider fields and clearing key in one disable save.
        r_re = await self.save_provider(api_key="fixture-key-2")
        self.assertEqual(r_re.status_code, 303)
        self.conn.execute("UPDATE chat_settings SET base_url='http://[bad'")
        self.provider.probe.reset_mock()
        cleared_one_save = await self.client.post(
            "/chat/model",
            data=self.form(include_enabled=False, base_url="", model="", clear_key="on"),
        )
        self.assertEqual(cleared_one_save.status_code, 303)
        self.assertEqual(cleared_one_save.headers["location"], "/chat/model?notice=chat-saved")
        after_one_save = load_chat_settings_row(self.conn)
        self.assertFalse(after_one_save.enabled)
        self.assertIsNone(after_one_save.base_url)
        self.assertIsNone(after_one_save.model)
        self.assertIsNone(after_one_save.api_key_ciphertext)
        self.provider.probe.assert_not_awaited()

        # 3. Fresh malformed row: substituting a valid URL while retaining key fails (400);
        # substituting a valid URL and clearing the key succeeds on the on-to-off save without a probe.
        r_re2 = await self.save_provider(api_key="fixture-key-3")
        self.assertEqual(r_re2.status_code, 303)
        self.conn.execute("UPDATE chat_settings SET base_url='http://[bad'")
        self.provider.probe.reset_mock()
        before_sub = load_chat_settings_row(self.conn)
        sub_retain = await self.client.post(
            "/chat/model",
            data=self.form(include_enabled=False, base_url="https://provider.example/v1"),
        )
        self.assertEqual(sub_retain.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn), before_sub)
        self.provider.probe.assert_not_awaited()

        sub_clear = await self.client.post(
            "/chat/model",
            data=self.form(include_enabled=False, base_url="https://provider.example/v1", clear_key="on"),
        )
        self.assertEqual(sub_clear.status_code, 303)
        self.assertEqual(sub_clear.headers["location"], "/chat/model?notice=chat-saved")
        after_sub_clear = load_chat_settings_row(self.conn)
        self.assertFalse(after_sub_clear.enabled)
        self.assertEqual(after_sub_clear.base_url, "https://provider.example/v1")
        self.assertIsNone(after_sub_clear.api_key_ciphertext)
        self.provider.probe.assert_not_awaited()

        # 4. Distinct already-off fixture with malformed URL and stored key: blank both fields and clear key.
        r_re3 = await self.save_provider(api_key="fixture-key-4")
        self.assertEqual(r_re3.status_code, 303)
        r_off = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(r_off.status_code, 303)
        self.conn.execute("UPDATE chat_settings SET base_url='http://[bad'")
        self.provider.probe.reset_mock()
        off_cleared = await self.client.post(
            "/chat/model",
            data=self.form(include_enabled=False, base_url="", model="", clear_key="on"),
        )
        self.assertEqual(off_cleared.status_code, 303)
        self.assertEqual(off_cleared.headers["location"], "/chat/model?notice=chat-saved")
        after_off_cleared = load_chat_settings_row(self.conn)
        self.assertFalse(after_off_cleared.enabled)
        self.assertIsNone(after_off_cleared.base_url)
        self.assertIsNone(after_off_cleared.model)
        self.assertIsNone(after_off_cleared.api_key_ciphertext)
        self.provider.probe.assert_not_awaited()

    async def test_off_clear_with_complete_provider_probes_keyless_and_failure_preserves_key(self):
        await self.save_provider(api_key="fixture-key")
        disabled = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(disabled.status_code, 303)
        before = load_chat_settings_row(self.conn)
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")

        response = await self.client.post("/chat/model", data=self.form(clear_key="on"))

        self.assertEqual(response.status_code, 400)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", None)
        self.assertEqual(load_chat_settings_row(self.conn), before)

        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = None
        response = await self.client.post("/chat/model", data=self.form(clear_key="on"))
        self.assertEqual(response.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", None)
        after = load_chat_settings_row(self.conn)
        self.assertFalse(after.enabled)
        self.assertIsNone(after.api_key_ciphertext)
        self.assertEqual(after.base_url, before.base_url)
        self.assertEqual(after.model, before.model)

    async def test_off_clear_with_blank_provider_removes_unreadable_key_without_probe(self):
        await self.save_provider(api_key="fixture-key")
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")
        disabled = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(disabled.status_code, 303)
        before = load_chat_settings_row(self.conn)

        response = await self.client.post("/chat/model", data=self.form(
            include_enabled=False, base_url="", model="", clear_key="on"))

        self.assertEqual(response.status_code, 303)
        self.provider.probe.assert_not_awaited()
        after = load_chat_settings_row(self.conn)
        self.assertFalse(after.enabled)
        self.assertIsNone(after.api_key_ciphertext)
        self.assertIsNone(after.base_url)
        self.assertIsNone(after.model)
        self.assertEqual(after.revision, before.revision + 1)
        self.assertEqual(after.fallback_reply, before.fallback_reply)
        self.assertIn("none", (await self.client.get("/chat/model")).text)

    async def test_isolated_panel_and_bot_share_transport_with_fake_upstream_counter(self):
        from aibot.bot.client import AIBot
        from aibot.bot.reconcile import reconcile_once
        from tests.test_chat_listener import message

        calls = []
        class Response:
            status = 200
            headers = {}
            async def __aenter__(self):
                return self
            async def __aexit__(self, *_):
                pass
            @property
            def content(self):
                return self
            async def iter_chunked(self, _):
                yield json.dumps({"choices": [{"message": {"content": "@everyone <@1> fixture reply"}}]}).encode()

        def fake_upstream(_session, url, **kwargs):
            calls.append((url, kwargs))
            return Response()

        self.app.state.chat_provider = ChatProvider(self.config)
        self.conn.execute("UPDATE chat_settings SET context_messages = 0 WHERE id = 1")
        self.conn.execute("INSERT INTO channel_allowlist VALUES ('7','10','now','test')")
        seed_features(self.conn, MANIFESTS)
        set_desired(self.conn, "chat", True, actor="test")
        bot = AIBot(self.config, self.conn)
        bot._connection.user = SimpleNamespace(id=99)
        try:
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            listeners = bot.extra_events.get("on_message", [])
            self.assertEqual(len(listeners), 1)
            listener = listeners[0]
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_upstream):
                off = message("<@99>")
                await listener(off)
                off.reply.assert_awaited_once()
                self.assertEqual(calls, [])
                saved = await self.save_provider(api_key="fixture-only-key")
                self.assertEqual(saved.status_code, 303)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["json"]["messages"][1]["content"], PROBE_PROMPT)
                msg = message("<@99> current question <@123> <#456> <@&789>", user=2, channel=11, parent=10)
                await listener(msg)
                self.assertEqual(len(calls), 2)
                msg.reply.assert_awaited_once()
                self.assertEqual(msg.reply.call_args.args, ("[redacted] [redacted] fixture reply",))
                self.assertEqual(msg.reply.call_args.kwargs["allowed_mentions"].to_dict(), {"parse": []})
                self.assertFalse(msg.reply.call_args.kwargs["mention_author"])
                self.assertEqual(calls[1][0], "https://provider.example/v1/chat/completions")
                system, user = calls[1][1]["json"]["messages"]
                self.assertEqual(system["role"], "system")
                self.assertRegex(system["content"], rf"^{re.escape(SYSTEM_INSTRUCTION)}\n\n.*[0-9a-f]{{32}}$")
                self.assertEqual(user, {"role": "user", "content": "current question <@123> <#456> <@&789>"})
                self.assertEqual(calls[1][1]["headers"]["Authorization"], "Bearer fixture-only-key")
                await listener(message(user=2, channel=12, parent=10))
                self.assertEqual(len(calls), 2)
        finally:
            await bot.close()

    def _seed_guild_catalog_and_allow(self, channel_id="10", name="general"):
        self.conn.execute(
            "INSERT OR REPLACE INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected) "
            "VALUES (1, '2026-12-07T00:00:00+00:00', '2026-12-07T00:00:00+00:00', '7', 0, '1.0', 1)"
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO guild_channels "
            "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
            "VALUES ('7', ?, ?, 'text', '1', 'Community', '2026-12-07T00:00:00+00:00')",
            (channel_id, name),
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
            "VALUES ('7', ?, '2026-12-07T00:00:00+00:00', 'test')",
            (channel_id,),
        )

    def _import_card(self, name="Archivist"):
        from aibot.core.character_cards import import_character_card

        payload = json.dumps(
            {
                "name": name,
                "description": f"{name} description.",
                "personality": "Concise.",
                "scenario": "Library.",
                "first_mes": "Hello.",
                "mes_example": "",
            }
        ).encode("utf-8")
        return import_character_card(self.conn, payload, actor="test").card_id

    async def test_profiles_controls_render_save_independent_of_provider_zero_probes_csrf_and_audit(self):
        import re
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            get_character_card_by_catalog_key,
            list_character_cards,
        )
        from aibot.core.chat_prompt import (
            effective_content_byte_ceiling,
            estimate_usable_content_bytes,
        )
        from aibot.core.chat_settings import load_channel_chat_override

        seed = get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY)
        assert seed is not None

        self._seed_guild_catalog_and_allow("10", "general")
        self._seed_guild_catalog_and_allow("20", "lounge")
        card_a = self._import_card("Archivist")
        card_b = self._import_card("Navigator")

        # Remove key file and leave provider blank/unconfigured and unhealthy: profile saves must still work with zero probes.
        self.key_file.unlink()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")

        page = await self.client.get("/chat/profiles")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Default assistant", page.text)
        self.assertIn("Model context size", page.text)
        self.assertIn("estimate", page.text.lower())
        default_usable = estimate_usable_content_bytes(4096, context_messages=10)
        self.assertLess(default_usable, effective_content_byte_ceiling(4096))
        self.assertIn(f"up to {default_usable:,} ASCII characters", page.text)
        self.assertNotIn(f"up to {effective_content_byte_ceiling(4096):,} ASCII characters", page.text)
        self.assertIn("No card selected", page.text)
        self.assertIn("uses the stock prompt", page.text)
        self.assertIn("Stock assistant", page.text)
        self.assertIn("Inherit", page.text)
        self.assertNotIn("Built-in assistant", page.text)
        self.assertIn("#general", page.text)
        self.assertIn("#lounge", page.text)
        self.assertIn("Archivist", page.text)
        self.assertIn("Navigator", page.text)
        self.assertIn("Assistant", page.text)
        self.assertIn("Threads inherit their parent channel", page.text)
        self.assertNotIn("arky", page.text.lower())

        # Every numeric picker includes every card (seed + imports) exactly once, with seed selected as initial default.
        all_card_ids = [str(c.id) for c in list_character_cards(self.conn)]
        self.assertIn(str(seed.id), all_card_ids)
        for select_id in ("default_character_id", "channel-override-10", "channel-override-20"):
            m_sel = re.search(
                rf'<select[^>]*id="{re.escape(select_id)}"[^>]*>(.*?)</select>',
                page.text,
                re.DOTALL,
            )
            assert m_sel is not None, select_id
            opt_values = re.findall(r'<option value="([^"]*)"', m_sel.group(1))
            numeric_opts = [v for v in opt_values if v.isdigit()]
            self.assertEqual(sorted(numeric_opts), sorted(all_card_ids))
            self.assertEqual(len(numeric_opts), len(set(numeric_opts)))

        # Seed starts selected as global default and inherited separately in channel rows.
        self.assertIn('data-effective-selection="10">Assistant<', page.text)
        self.assertIn('data-effective-inherited="10">Inherited<', page.text)

        # Bad CSRF rejected with 403 and no change.
        bad_csrf = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": "wrong",
                "revision": "0",
                "default_character_id": str(card_a),
                "context_tokens": "8192",
                "context_messages": "0",
            },
        )
        self.assertEqual(bad_csrf.status_code, 403)
        self.assertEqual(load_chat_settings_row(self.conn).revision, 0)

        # Valid save updates default card, context_tokens, context_messages, and channel overrides with zero probes.
        saved = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": "0",
                "guild_id": "7",
                "default_character_id": str(card_a),
                "context_tokens": "8192",
                "context_messages": "0",
                "channel_override:10": str(card_b),
                "channel_override:20": "builtin",
            },
        )
        self.assertEqual(saved.status_code, 303, saved.text)
        self.assertEqual(saved.headers["location"], "/chat/profiles?notice=chat-profiles-saved")
        self.provider.probe.assert_not_awaited()

        row = load_chat_settings_row(self.conn)
        self.assertEqual(row.revision, 1)
        self.assertEqual(row.default_character_id, card_a)
        self.assertEqual(row.context_tokens, 8192)
        self.assertIsNone(row.base_url)
        self.assertIsNone(row.model)

        ov10 = load_channel_chat_override(self.conn, guild_id="7", channel_id="10")
        ov20 = load_channel_chat_override(self.conn, guild_id="7", channel_id="20")
        assert ov10 is not None and ov20 is not None
        self.assertEqual(ov10.character_id, card_b)
        self.assertIsNone(ov20.character_id)

        audit = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.profiles.update'"
        ).fetchone()
        assert audit is not None
        self.assertEqual(
            json.loads(audit["change_json"]),
            {
                "context_messages": 0,
                "context_tokens": 8192,
                "default_character_id": card_a,
                "override_count": 2,
                "overrides_submitted": 2,
                "revision": 1,
            },
        )

        # Effective selections and subtracted usable-size estimate render accurately on reload.
        reloaded = await self.client.get("/chat/profiles")
        self.assertEqual(reloaded.status_code, 200)
        self.assertIn('data-effective-selection="10">Navigator<', reloaded.text)
        self.assertIn('data-effective-selection="20">Stock assistant<', reloaded.text)
        saved_usable = estimate_usable_content_bytes(8192, char_name="Archivist", context_messages=0)
        self.assertIn(f"up to {saved_usable:,} ASCII characters", reloaded.text)

        # Numeric seed saves succeed for both global default and channel override.
        saved_seed = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": "1",
                "guild_id": "7",
                "default_character_id": str(seed.id),
                "context_tokens": "4096",
                "context_messages": "0",
                "channel_override:10": str(seed.id),
                "channel_override:20": "inherit",
            },
        )
        self.assertEqual(saved_seed.status_code, 303, saved_seed.text)
        row_seed = load_chat_settings_row(self.conn)
        self.assertEqual(row_seed.revision, 2)
        self.assertEqual(row_seed.default_character_id, seed.id)
        ov10_seed = load_channel_chat_override(self.conn, guild_id="7", channel_id="10")
        assert ov10_seed is not None
        self.assertEqual(ov10_seed.character_id, seed.id)
        self.assertIsNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="20"))

        # Duplicate name disambiguation applies uniformly to the seed too (no special seed label).
        dup_assistant_id = self._import_card("Assistant")
        dup_page = await self.client.get("/chat/profiles")
        self.assertEqual(dup_page.status_code, 200)
        self.assertIn(f"Assistant (#{seed.id})", dup_page.text)
        self.assertIn(f"Assistant (#{dup_assistant_id})", dup_page.text)

        # Stale revision -> 409; out-of-range context_tokens / context_messages / unknown card / unallowed channel -> 400.
        stale = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": "0",
                "default_character_id": "",
                "context_tokens": "4096",
                "context_messages": "0",
            },
        )
        self.assertEqual(stale.status_code, 409)
        for bad_form in (
            {"revision": "2", "default_character_id": "", "context_tokens": "2047", "context_messages": "0"},
            {"revision": "2", "default_character_id": "", "context_tokens": "32769", "context_messages": "0"},
            {"revision": "2", "default_character_id": "", "context_tokens": "4096", "context_messages": "-1"},
            {"revision": "2", "default_character_id": "", "context_tokens": "4096", "context_messages": "26"},
            {"revision": "2", "default_character_id": "", "context_tokens": "4096"},
            {"revision": "2", "default_character_id": "99999", "context_tokens": "4096", "context_messages": "0"},
            {"revision": "2", "default_character_id": "", "context_tokens": "4096", "context_messages": "0", "channel_override:999": str(card_a)},
        ):
            r = await self.client.post("/chat/profiles", data={"csrf_token": self.csrf, **bad_form})
            self.assertEqual(r.status_code, 400, bad_form)

        # Unavailable selection keeps configured ID visible with factory-prompt explanation.
        from aibot.core.db import transaction

        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with transaction(self.conn):
                self.conn.execute("UPDATE chat_settings SET default_character_id = 7777 WHERE id = 1")
                self.conn.execute(
                    "UPDATE channel_chat_overrides SET character_id = 8888 "
                    "WHERE guild_id = '7' AND channel_id = '10'"
                )
        finally:
            self.conn.execute("PRAGMA foreign_keys = ON")

        unavail_page = await self.client.get("/chat/profiles")
        self.assertEqual(unavail_page.status_code, 200)
        self.assertIn("Stock assistant (selected character unavailable)", unavail_page.text)
        self.assertIn("#7777", unavail_page.text)
        self.assertIn("#8888", unavail_page.text)
        self.assertIn("factory prompt for that turn", unavail_page.text)
        self.provider.probe.assert_not_awaited()

    async def test_allowlist_remove_clears_override_and_readd_starts_with_inherit(self):
        from aibot.core.chat_settings import load_channel_chat_override

        self._seed_guild_catalog_and_allow("10", "general")
        card_a = self._import_card("Archivist")

        saved = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": "0",
                "guild_id": "7",
                "default_character_id": "",
                "context_tokens": "4096",
                "context_messages": "0",
                "channel_override:10": str(card_a),
            },
        )
        self.assertEqual(saved.status_code, 303)
        self.assertIsNotNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="10"))
        rev_before_remove = load_chat_settings_row(self.conn).revision

        # Removing from allowlist removes override and bumps chat_settings.revision in same transaction.
        removed = await self.client.post(
            "/channels/remove",
            data={"csrf_token": self.csrf, "guild_id": "7", "channel_id": "10"},
        )
        self.assertEqual(removed.status_code, 303)
        self.assertIsNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="10"))
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev_before_remove + 1)

        # Re-adding starts with Inherit and bumps revision.
        readded = await self.client.post(
            "/channels/allow",
            data={"csrf_token": self.csrf, "guild_id": "7", "channel_id": "10"},
        )
        self.assertEqual(readded.status_code, 303)
        self.assertIsNone(load_channel_chat_override(self.conn, guild_id="7", channel_id="10"))
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev_before_remove + 2)
        page = await self.client.get("/chat/profiles")
        self.assertIn('data-effective-selection="10">Stock assistant<', page.text)
        self.assertIn('data-effective-inherited="10">Inherited<', page.text)
        self.provider.probe.assert_not_awaited()

    async def test_separate_bot_and_panel_connections_suppress_inflight_reply_on_profile_change(self):
        from aibot.core.db import connect
        from tests.test_chat_listener import message

        self._seed_guild_catalog_and_allow("10", "general")
        card_a = self._import_card("Alpha")
        card_b = self._import_card("Beta")

        saved = await self.save_provider()
        self.assertEqual(saved.status_code, 303)
        self.provider.probe.reset_mock()

        rev = load_chat_settings_row(self.conn).revision
        set_a = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev),
                "guild_id": "7",
                "default_character_id": str(card_a),
                "context_tokens": "4096",
                "context_messages": "0",
            },
        )
        self.assertEqual(set_a.status_code, 303)
        self.provider.probe.assert_not_awaited()

        bot_conn = connect(self.config.db_path)
        try:
            entered, release = asyncio.Event(), asyncio.Event()

            async def delayed_complete(*_args, **_kwargs):
                entered.set()
                await release.wait()
                return "stale card reply"

            bot_provider = SimpleNamespace(complete=AsyncMock(side_effect=delayed_complete))
            chat = MentionChat(self.config, bot_conn, bot_provider)
            msg = message("<@99> hello from discord", display_name="Alex")
            task = asyncio.create_task(chat.handle(msg, 99))
            await entered.wait()

            # Panel updates default assistant while bot awaits provider on its separate connection.
            cur_rev = load_chat_settings_row(self.conn).revision
            switched = await self.client.post(
                "/chat/profiles",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(cur_rev),
                    "guild_id": "7",
                    "default_character_id": str(card_b),
                    "context_tokens": "4096",
                    "context_messages": "0",
                },
            )
            self.assertEqual(switched.status_code, 303)
            self.provider.probe.assert_not_awaited()

            release.set()
            await task
            msg.reply.assert_not_awaited()
        finally:
            bot_conn.close()

    async def test_recent_channel_context_control_default_save_and_zero_probes(self):
        page = await self.client.get("/chat/profiles")
        self.assertEqual(page.status_code, 200)
        text = " ".join(page.text.split())
        self.assertIn("Recent channel context", text)
        context = next(c for c in _parse_chat_page(page.text).controls if c.get("name") == "context_messages")
        self.assertEqual((context["min"], context["max"], context["value"]), ("0", "25", "10"))
        self.assertIn("default 10", text)
        self.assertIn("recent messages from the same allowed channel or thread to the configured provider", text)
        self.assertIn("people who have never interacted with the bot", text)
        self.assertIn("bot keeps no transcript", text)
        self.assertIn("provider's retention policy applies", text)
        self.assertIn("Message Content", text)
        self.assertIn("Read Message History", text)

        # An explicit 0 turns off context and is saved with a revision and audit entry.
        saved = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": "0",
                "default_character_id": "",
                "context_tokens": "4096",
                "context_messages": "0",
            },
        )
        self.assertEqual(saved.status_code, 303, saved.text)
        self.assertEqual(saved.headers["location"], "/chat/profiles?notice=chat-profiles-saved")
        self.provider.probe.assert_not_awaited()

        row = load_chat_settings_row(self.conn)
        self.assertEqual(row.revision, 1)
        self.assertEqual(row.context_messages, 0)
        audit = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.profiles.update' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert audit is not None
        self.assertEqual(json.loads(audit["change_json"])["context_messages"], 0)

        reloaded = await self.client.get("/chat/profiles")
        self.assertEqual(reloaded.status_code, 200)
        context = next(c for c in _parse_chat_page(reloaded.text).controls if c.get("name") == "context_messages")
        self.assertEqual(context["value"], "0")
        self.assertNotIn("arky", reloaded.text.lower())

        # Out-of-range values rejected with 400 and zero probes.
        for bad in ("-1", "26", "abc", ""):
            r = await self.client.post(
                "/chat/profiles",
                data={
                    "csrf_token": self.csrf,
                    "revision": "1",
                    "default_character_id": "",
                    "context_tokens": "4096",
                    "context_messages": bad,
                },
            )
            self.assertEqual(r.status_code, 400, bad)
        self.assertEqual(load_chat_settings_row(self.conn).context_messages, 0)
        self.provider.probe.assert_not_awaited()

    async def test_panel_driven_import_assignment_and_mention_activates_lore_with_fake_upstream(self):
        from aibot.bot.client import AIBot
        from aibot.bot.reconcile import reconcile_once
        from aibot.core.character_cards import list_character_cards
        from aibot.core.chat_prompt import (
            AFTER_LORE_SECTION_HEADER,
            BEFORE_LORE_SECTION_HEADER,
            TRANSCRIPT_SECTION_HEADER,
            aggregate_content_bytes,
            estimate_tokens,
        )
        from aibot.core.chat_provider import ChatMessage, MAX_MESSAGE_BYTES
        from tests.test_chat_listener import message

        self._seed_guild_catalog_and_allow("10", "general")

        # 1. Import a card with embedded before/after lore through POST /characters/import.
        card_json = json.dumps(
            {
                "spec": "chara_card_v3",
                "spec_version": "3.0",
                "data": {
                    "name": "Clockwork Archivist",
                    "description": "Maintains the star charts for {{user}}.",
                    "personality": "Dry wit and precision.",
                    "scenario": "Observatory dome.",
                    "first_mes": "Welcome.",
                    "mes_example": "<START>\n{{user}}: Check shelf two.\n{{char}}: Found the logbook.",
                    "system_prompt": "Stay concise as {{char}}.",
                    "post_history_instructions": "Finish cleanly for {{user}}.",
                    "character_book": {
                        "entries": [
                            {
                                "keys": ["comet"],
                                "content": "Before lore: track comet bearings for {{user}}.",
                                "enabled": True,
                                "position": "before_char",
                                "insertion_order": 30,
                                "extensions": {"scan_depth": 2},
                            },
                            {
                                "keys": ["beacon"],
                                "secondary_keys": ["harbor"],
                                "content": "After lore: harbor beacon shines for {{char}}.",
                                "enabled": True,
                                "selective": True,
                                "position": "after_char",
                                "insertion_order": 20,
                                "extensions": {
                                    "selectiveLogic": 3,
                                    "scan_depth": 2,
                                    "useProbability": False,
                                    "probability": 40,
                                },
                            },
                            {
                                "keys": ["comet"],
                                "content": "Disabled lore must not appear.",
                                "enabled": False,
                                "position": "after_char",
                                "insertion_order": 50,
                            },
                        ]
                    },
                },
            }
        ).encode("utf-8")

        imp = await self.client.post(
            "/characters/import",
            data={"csrf_token": self.csrf},
            files={"file": ("archivist.json", card_json, "application/json")},
            follow_redirects=False,
        )
        self.assertEqual(imp.status_code, 303)
        detail = await self.client.get(imp.headers["location"])
        self.assertEqual(detail.status_code, 200)
        self.assertIn("Clockwork Archivist", detail.text)
        self.assertIn("probability: off (40%)", detail.text)
        self.assertIn("selective: AND_ALL", detail.text)
        card_id = next(c.id for c in list_character_cards(self.conn) if c.name == "Clockwork Archivist")

        # 2. Wire real ChatProvider with fake upstream HTTP transport.
        calls: list[tuple[str, dict]] = []

        class _FakeResponse:
            status = 200
            headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            @property
            def content(self):
                return self

            async def iter_chunked(self, _):
                yield json.dumps({"choices": [{"message": {"content": "archivist reply"}}]}).encode()

        def fake_upstream(_session, url, **kwargs):
            calls.append((url, kwargs))
            return _FakeResponse()

        self.app.state.chat_provider = ChatProvider(self.config)
        seed_features(self.conn, MANIFESTS)
        set_desired(self.conn, "chat", True, actor="test")
        bot = AIBot(self.config, self.conn)
        bot._connection.user = SimpleNamespace(id=99)
        try:
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            listeners = bot.extra_events.get("on_message", [])
            self.assertEqual(len(listeners), 1)
            listener = listeners[0]
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_upstream):
                # 3. Enable provider via /chat/model (1 probe call).
                saved = await self.save_provider(api_key="fixture-only-key")
                self.assertEqual(saved.status_code, 303)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["json"]["messages"][1]["content"], PROBE_PROMPT)

                # 4. Assign imported card and enable context_messages=5 via /chat/profiles (0 probes).
                rev = load_chat_settings_row(self.conn).revision
                assigned = await self.client.post(
                    "/chat/profiles",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "guild_id": "7",
                        "default_character_id": str(card_id),
                        "context_tokens": "4096",
                        "context_messages": "5",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(assigned.status_code, 303, assigned.text)
                self.assertEqual(len(calls), 1)

                # 5. Send a Discord mention with an ambient message from another author.
                ambient_msg = SimpleNamespace(
                    content="The harbor beacon lit up.",
                    clean_content="The harbor beacon lit up.",
                    author=SimpleNamespace(id=2, bot=False, display_name="Bob"),
                    webhook_id=None,
                    type=None,
                )

                def _history(**_kwargs):
                    async def _gen():
                        yield ambient_msg

                    return _gen()

                mention_msg = message("<@99> Track the comet tonight.", user=1, channel=10, display_name="Alice")
                mention_msg.guild.me = SimpleNamespace(id=99)
                mention_msg.channel.permissions_for = lambda _me: SimpleNamespace(read_message_history=True)
                mention_msg.channel.history = _history

                await listener(mention_msg)
                self.assertEqual(len(calls), 2)
                mention_msg.reply.assert_awaited_once()
                self.assertEqual(mention_msg.reply.call_args.args, ("archivist reply",))
                self.assertFalse(mention_msg.reply.call_args.kwargs["mention_author"])
                self.assertEqual(mention_msg.reply.call_args.kwargs["allowed_mentions"].to_dict(), {"parse": []})

                sent_payload = calls[1][1]["json"]["messages"]
                self.assertEqual([m["role"] for m in sent_payload], ["system", "user"])
                self.assertEqual([set(m.keys()) for m in sent_payload], [{"role", "content"}, {"role", "content"}])
                self.assertEqual(sent_payload[1]["content"], "Alice: Track the comet tonight.")

                sys_text = sent_payload[0]["content"]
                self.assertIn("Before lore: track comet bearings for Alice.", sys_text)
                self.assertIn("After lore: harbor beacon shines for Clockwork Archivist.", sys_text)
                self.assertNotIn("Disabled lore must not appear.", sys_text)

                order_markers = [
                    "System guidance:\n",
                    f"{BEFORE_LORE_SECTION_HEADER}\n",
                    "Description:\n",
                    "Personality:\n",
                    "Scenario:\n",
                    f"{AFTER_LORE_SECTION_HEADER}\n",
                    "Example dialogue:\n",
                    f"{TRANSCRIPT_SECTION_HEADER}\n",
                    "Reply guidance:\n",
                ]
                positions = [sys_text.index(marker) for marker in order_markers]
                self.assertEqual(positions, sorted(positions))

                typed_msgs = [ChatMessage(m["role"], m["content"]) for m in sent_payload]
                self.assertLessEqual(aggregate_content_bytes(typed_msgs), MAX_MESSAGE_BYTES)
                self.assertLessEqual(estimate_tokens(typed_msgs), 4096 - 1024)
        finally:
            await bot.close()

    async def test_panel_startup_auto_creates_default_key_saves_provider_and_guards_missing_key(self):
        auto_dir = self.path / "auto-panel"
        db_path = auto_dir / "panel.db"
        cfg = load_config(
            {
                "AIBOT_ENV": "test",
                "AIBOT_DB_PATH": str(db_path),
                "AIBOT_SESSION_SECRET": "fixture-session-secret",
            },
            require_panel=True,
        )
        key_path = auto_dir / "chat.key"
        self.assertEqual(cfg.chat_key_file, key_path)
        self.assertTrue(cfg.chat_key_file_is_default)
        self.assertFalse(key_path.exists())

        conn = connect_panel(db_path)
        try:
            migrate(conn)
            create_credential(conn, "fixture-password-123", actor="test", n=1024, r=8, p=1)
            token = create_session(conn, "fixture-session-secret")
            csrf = csrf_token("fixture-session-secret", token)

            # First startup creates a valid 0600 Fernet key at <db directory>/chat.key.
            app1 = create_app(cfg, conn)
            app1.state.chat_provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())
            self.assertTrue(key_path.is_file())
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
            first_bytes = key_path.read_bytes()
            Fernet(first_bytes)

            # Second startup leaves the existing key file bytes unchanged.
            app2 = create_app(cfg, conn)
            app2.state.chat_provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())
            self.assertEqual(key_path.read_bytes(), first_bytes)

            # Panel save with a provider API key succeeds using the auto-created key.
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://test"
            ) as client:
                client.cookies.set(session_cookie_name("test", "fixture-session-secret"), token)
                before_page = await client.get("/chat/model")
                self.assertEqual(before_page.status_code, 200)
                self.assertIn(">ready<", before_page.text)
                self.assertIn(">none<", before_page.text)

                saved = await client.post(
                    "/chat/model",
                    data={
                        "csrf_token": csrf,
                        "revision": "0",
                        "enabled": "on",
                        "fallback_reply": "zzz",
                        "base_url": "https://provider.example/v1",
                        "model": "fixture-model",
                        "api_key": "auto-created-provider-key",
                    },
                )
                self.assertEqual(saved.status_code, 303, saved.text)
                app2.state.chat_provider.probe.assert_awaited_once_with(
                    "https://provider.example/v1",
                    "fixture-model",
                    Secret("auto-created-provider-key"),
                )
                after_page = await client.get("/chat/model")
                self.assertIn(">configured<", after_page.text)
                self.assertEqual(
                    load_runtime_chat_settings(conn, key_file=key_path).api_key,
                    Secret("auto-created-provider-key"),
                )

            # Deleting the default key while ciphertext exists refuses replacement and shows unreadable.
            key_path.unlink()
            with self.assertLogs("aibot.core.chat_settings", level="WARNING") as logs:
                app3 = create_app(cfg, conn)
            self.assertFalse(key_path.exists())
            self.assertEqual(
                [r.category for r in logs.records],
                ["default_key_missing_with_ciphertext"],
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app3), base_url="http://test"
            ) as client:
                client.cookies.set(session_cookie_name("test", "fixture-session-secret"), token)
                unreadable_page = await client.get("/chat/model")
                self.assertEqual(unreadable_page.status_code, 200)
                self.assertIn(">unreadable<", unreadable_page.text)
                self.assertIn(">unavailable<", unreadable_page.text)
        finally:
            conn.close()

    async def test_panel_startup_never_auto_creates_explicit_missing_key_file(self):
        explicit_dir = self.path / "explicit-panel"
        db_path = explicit_dir / "panel.db"
        missing_explicit = explicit_dir / "custom-missing.key"
        cfg = load_config(
            {
                "AIBOT_ENV": "test",
                "AIBOT_DB_PATH": str(db_path),
                "AIBOT_SESSION_SECRET": "fixture-session-secret",
                "AIBOT_CHAT_KEY_FILE": str(missing_explicit),
            },
            require_panel=True,
        )
        self.assertEqual(cfg.chat_key_file, missing_explicit)
        self.assertFalse(cfg.chat_key_file_is_default)

        conn = connect_panel(db_path)
        try:
            migrate(conn)
            create_credential(conn, "fixture-password-123", actor="test", n=1024, r=8, p=1)
            token = create_session(conn, "fixture-session-secret")
            csrf = csrf_token("fixture-session-secret", token)
            app = create_app(cfg, conn)
            app.state.chat_provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())

            self.assertFalse(missing_explicit.exists())
            self.assertFalse((explicit_dir / "chat.key").exists())

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                client.cookies.set(session_cookie_name("test", "fixture-session-secret"), token)
                page = await client.get("/chat/model")
                self.assertEqual(page.status_code, 200)
                self.assertIn(">unavailable<", page.text)

                failed = await client.post(
                    "/chat/model",
                    data={
                        "csrf_token": csrf,
                        "revision": "0",
                        "enabled": "on",
                        "fallback_reply": "zzz",
                        "base_url": "https://provider.example/v1",
                        "model": "fixture-model",
                        "api_key": "should-fail-closed",
                    },
                )
                self.assertEqual(failed.status_code, 400)
                self.assertFalse(missing_explicit.exists())
                app.state.chat_provider.probe.assert_not_awaited()
        finally:
            conn.close()

    async def test_opencode_probe_sends_probe_session_header_and_non_opencode_omits_it(self):
        calls = []

        class _FakeResponse:
            status = 200
            headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            @property
            def content(self):
                return self

            async def iter_chunked(self, _):
                yield json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode()

        def fake_post(_session, url, **kwargs):
            calls.append((url, kwargs))
            return _FakeResponse()

        self.app.state.chat_provider = ChatProvider(self.config)
        with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_post):
            opencode_save = await self.client.post(
                "/chat/model",
                data=self.form(
                    base_url="https://opencode.ai/inference/go/openai/v1",
                    model="deepseek-v4.1-flash",
                    api_key="fixture-only-key",
                    enabled="on",
                ),
            )
            self.assertEqual(opencode_save.status_code, 303, opencode_save.text)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "https://opencode.ai/inference/go/openai/v1/chat/completions")
            self.assertEqual(
                calls[0][1]["headers"],
                {
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                    "Authorization": "Bearer fixture-only-key",
                    "User-Agent": "ai-discord-bot/1.0",
                    "x-opencode-session": "aibot-probe",
                },
            )
            self.assertEqual(set(calls[0][1]["json"].keys()), {"model", "messages", "stream", "max_tokens"})

            other_save = await self.client.post(
                "/chat/model",
                data=self.form(
                    base_url="https://provider.example/v1",
                    model="fixture-model",
                    clear_key="on",
                    enabled="on",
                ),
            )
            self.assertEqual(other_save.status_code, 303, other_save.text)
            self.assertEqual(len(calls), 2)
            self.assertEqual(
                calls[1][1]["headers"],
                {
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
            )
            self.assertEqual(set(calls[1][1]["json"].keys()), {"model", "messages", "stream", "max_tokens"})

    async def test_dangling_selection_shows_unavailable_label_and_explanation(self):
        from aibot.core.db import transaction

        self._seed_guild_catalog_and_allow("10", "general")
        self._seed_guild_catalog_and_allow("20", "ops")

        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with transaction(self.conn):
                self.conn.execute("UPDATE chat_settings SET default_character_id = 4444 WHERE id = 1")
                self.conn.execute(
                    "INSERT INTO channel_chat_overrides (guild_id, channel_id, character_id) "
                    "VALUES ('7', '20', 5555)"
                )
        finally:
            self.conn.execute("PRAGMA foreign_keys = ON")

        page = await self.client.get("/chat/profiles")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Stock assistant (selected character unavailable) (#4444)", page.text)
        self.assertIn("Stock assistant (selected character unavailable) (#5555)", page.text)
        self.assertIn("Configured character ID #4444 is unavailable. The bot uses the factory prompt for that turn.", page.text)
        self.assertIn("Configured character ID #5555 is unavailable. The bot uses the factory prompt for that turn.", page.text)
        self.assertIn('data-effective-selection="10">Stock assistant (selected character unavailable)<', page.text)
        self.assertIn('data-effective-inherited="10">Inherited<', page.text)
        self.assertIn('data-effective-selection="20">Stock assistant (selected character unavailable)<', page.text)
        self.provider.probe.assert_not_awaited()

    async def test_character_save_reaches_next_mention_without_reload(self):
        from aibot.bot.chat import MentionCooldowns
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            get_character_card_by_catalog_key,
            list_character_cards,
        )
        from aibot.core.chat_prompt import aggregate_content_bytes, estimate_tokens
        from aibot.core.chat_provider import ChatMessage, MAX_MESSAGE_BYTES
        from aibot.core.db import connect
        from tests.test_chat_listener import message

        self.conn.execute("UPDATE chat_settings SET context_messages = 0 WHERE id = 1")
        self._seed_guild_catalog_and_allow("10", "general")
        seed = get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY)
        assert seed is not None
        self.assertEqual(load_chat_settings_row(self.conn).default_character_id, seed.id)

        calls: list[tuple[str, dict]] = []

        class _FakeResponse:
            status = 200
            headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            @property
            def content(self):
                return self

            async def iter_chunked(self, _):
                yield json.dumps({"choices": [{"message": {"content": "live reply"}}]}).encode()

        def fake_upstream(_session, url, **kwargs):
            calls.append((url, kwargs))
            return _FakeResponse()

        now_mono = [100.0]
        self.app.state.chat_provider = ChatProvider(self.config)
        bot_conn = connect(self.config.db_path)
        bot_provider = ChatProvider(self.config)
        chat = MentionChat(
            self.config,
            bot_conn,
            bot_provider,
            cooldowns=MentionCooldowns(clock=lambda: now_mono[0]),
        )

        def _assert_payload(sent_msgs: list[dict], *, expected_in: str, expected_absent: str | None = None) -> None:
            self.assertEqual([m["role"] for m in sent_msgs], ["system", "user"])
            self.assertEqual([set(m.keys()) for m in sent_msgs], [{"role", "content"}, {"role", "content"}])
            sys_text = sent_msgs[0]["content"]
            self.assertIn(expected_in, sys_text)
            if expected_absent is not None:
                self.assertNotIn(expected_absent, sys_text)
            typed = [ChatMessage(m["role"], m["content"]) for m in sent_msgs]
            self.assertLessEqual(aggregate_content_bytes(typed), MAX_MESSAGE_BYTES)
            self.assertLessEqual(estimate_tokens(typed), 4096 - 1024)

        try:
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_upstream):
                # Enable provider via /chat/model (1 probe call).
                saved = await self.save_provider(api_key="fixture-only-key")
                self.assertEqual(saved.status_code, 303, saved.text)
                self.assertEqual(len(calls), 1)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, seed.id)

                # --- Part 1: Seed card selected by migration ---
                # Mention 1 uses factory seed (stock legacy instruction).
                m_seed_1 = message("<@99> first seed check", user=1, channel=10, display_name="Alice")
                await chat.handle(m_seed_1, 99)
                self.assertEqual(len(calls), 2)
                m_seed_1.reply.assert_awaited_once()
                self.assertRegex(calls[-1][1]["json"]["messages"][0]["content"],
                                 rf"^{re.escape(SYSTEM_INSTRUCTION)}\n\n.*[0-9a-f]{{32}}$")

                # Edit seed via real edit form to SEED_OLD_MARKER -> zero outbound calls, same selected ID.
                rev = load_chat_settings_row(self.conn).revision
                calls_before_save = len(calls)
                seed_edit_1 = await self.client.post(
                    f"/characters/{seed.id}",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "name": "Assistant",
                        "description": "SEED_OLD_MARKER greets {{user}}.",
                        "personality": "Concise.",
                        "scenario": "",
                        "system_prompt": "Stay accurate for {{user}}.",
                        "post_history_instructions": "",
                        "examples": "",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(seed_edit_1.status_code, 303, seed_edit_1.text)
                self.assertEqual(len(calls), calls_before_save)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, seed.id)

                now_mono[0] += 15.0
                m_seed_2 = message("<@99> second seed check", user=1, channel=10, display_name="Alice")
                await chat.handle(m_seed_2, 99)
                self.assertEqual(len(calls), calls_before_save + 1)
                m_seed_2.reply.assert_awaited_once()
                _assert_payload(
                    calls[-1][1]["json"]["messages"],
                    expected_in="SEED_OLD_MARKER greets Alice.",
                )

                # Edit seed again to SEED_NEW_MARKER -> zero outbound calls, same selected ID.
                rev = load_chat_settings_row(self.conn).revision
                calls_before_save = len(calls)
                seed_edit_2 = await self.client.post(
                    f"/characters/{seed.id}",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "name": "Assistant",
                        "description": "SEED_NEW_MARKER assists {{user}}.",
                        "personality": "Sharp.",
                        "scenario": "",
                        "system_prompt": "Follow updated seed guidance for {{user}}.",
                        "post_history_instructions": "",
                        "examples": "{{user}}: Status?\n{{char}}: SEED_NEW_MARKER active for {{user}}.",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(seed_edit_2.status_code, 303, seed_edit_2.text)
                self.assertEqual(len(calls), calls_before_save)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, seed.id)

                now_mono[0] += 15.0
                m_seed_3 = message("<@99> third seed check", user=1, channel=10, display_name="Alice")
                await chat.handle(m_seed_3, 99)
                self.assertEqual(len(calls), calls_before_save + 1)
                m_seed_3.reply.assert_awaited_once()
                _assert_payload(
                    calls[-1][1]["json"]["messages"],
                    expected_in="SEED_NEW_MARKER assists Alice.",
                    expected_absent="SEED_OLD_MARKER",
                )

                # --- Part 2: Assigned imported card ---
                imp_json = json.dumps(
                    {
                        "name": "Signal Keeper",
                        "description": "IMPORT_OLD_MARKER watches relays for {{user}}.",
                        "personality": "Methodical.",
                        "scenario": "Relay tower.",
                        "first_mes": "Hello.",
                        "mes_example": "{{user}}: Check tower\n{{char}}: IMPORT_OLD_MARKER steady.",
                    }
                ).encode("utf-8")
                calls_before_import = len(calls)
                imp = await self.client.post(
                    "/characters/import",
                    data={"csrf_token": self.csrf},
                    files={"file": ("signal.json", imp_json, "application/json")},
                    follow_redirects=False,
                )
                self.assertEqual(imp.status_code, 303)
                imp_id = next(c.id for c in list_character_cards(self.conn) if c.name == "Signal Keeper")
                rev = load_chat_settings_row(self.conn).revision
                assign_imp = await self.client.post(
                    "/chat/profiles",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "guild_id": "7",
                        "default_character_id": str(imp_id),
                        "context_tokens": "4096",
                        "context_messages": "0",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(assign_imp.status_code, 303, assign_imp.text)
                self.assertEqual(len(calls), calls_before_import)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, imp_id)

                now_mono[0] += 15.0
                m_imp_1 = message("<@99> check relay one", user=1, channel=10, display_name="Bob")
                await chat.handle(m_imp_1, 99)
                self.assertEqual(len(calls), calls_before_import + 1)
                m_imp_1.reply.assert_awaited_once()
                _assert_payload(
                    calls[-1][1]["json"]["messages"],
                    expected_in="IMPORT_OLD_MARKER watches relays for Bob.",
                )

                # Edit imported card via real edit form -> zero outbound calls, same selected ID.
                rev = load_chat_settings_row(self.conn).revision
                calls_before_save = len(calls)
                imp_edit = await self.client.post(
                    f"/characters/{imp_id}",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "name": "Signal Keeper",
                        "description": "IMPORT_NEW_MARKER watches relays for {{user}}.",
                        "personality": "Direct.",
                        "scenario": "Updated relay tower.",
                        "system_prompt": "Always note IMPORT_NEW_MARKER for {{user}}.",
                        "post_history_instructions": "",
                        "examples": "{{user}}: Check tower\n{{char}}: IMPORT_NEW_MARKER steady.",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(imp_edit.status_code, 303, imp_edit.text)
                self.assertEqual(len(calls), calls_before_save)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, imp_id)

                now_mono[0] += 15.0
                m_imp_2 = message("<@99> check relay two", user=1, channel=10, display_name="Bob")
                await chat.handle(m_imp_2, 99)
                self.assertEqual(len(calls), calls_before_save + 1)
                m_imp_2.reply.assert_awaited_once()
                _assert_payload(
                    calls[-1][1]["json"]["messages"],
                    expected_in="IMPORT_NEW_MARKER watches relays for Bob.",
                    expected_absent="IMPORT_OLD_MARKER",
                )

                # --- Part 3: Custom creation, explicit assignment, and its first mention ---
                rev = load_chat_settings_row(self.conn).revision
                calls_before_custom = len(calls)
                custom_create = await self.client.post(
                    "/characters/new",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "name": "Harbor Pilot",
                        "description": "CUSTOM_PILOT_MARKER guides {{user}} through fog.",
                        "personality": "Calm and practical.",
                        "scenario": "North pier.",
                        "system_prompt": "Address {{user}} briefly as {{char}}.",
                        "post_history_instructions": "Keep replies short.",
                        "examples": "{{user}}: Bearing?\n{{char}}: North-northwest, {{user}}.",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(custom_create.status_code, 303, custom_create.text)
                custom_id = int(
                    custom_create.headers["location"].split("/characters/", 1)[1].split("?", 1)[0]
                )
                rev = load_chat_settings_row(self.conn).revision
                assign_custom = await self.client.post(
                    "/chat/profiles",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "guild_id": "7",
                        "default_character_id": str(custom_id),
                        "context_tokens": "4096",
                        "context_messages": "0",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(assign_custom.status_code, 303, assign_custom.text)
                self.assertEqual(len(calls), calls_before_custom)
                self.assertEqual(load_chat_settings_row(self.conn).default_character_id, custom_id)

                now_mono[0] += 15.0
                m_custom = message("<@99> plot harbor entry", user=1, channel=10, display_name="Carol")
                await chat.handle(m_custom, 99)
                self.assertEqual(len(calls), calls_before_custom + 1)
                m_custom.reply.assert_awaited_once()
                _assert_payload(
                    calls[-1][1]["json"]["messages"],
                    expected_in="CUSTOM_PILOT_MARKER guides Carol through fog.",
                    expected_absent="IMPORT_NEW_MARKER",
                )
        finally:
            await bot_provider.close()
            bot_conn.close()

    async def test_character_save_discards_held_inflight_upstream_reply(self):
        from aibot.core.character_cards import (
            BUILTIN_DEFAULT_CATALOG_KEY,
            get_character_card_by_catalog_key,
        )
        from aibot.core.db import connect
        from tests.test_chat_listener import message

        self._seed_guild_catalog_and_allow("10", "general")
        seed = get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY)
        assert seed is not None

        entered = asyncio.Event()
        release = asyncio.Event()
        call_count = 0

        class _HeldResponse:
            status = 200
            headers = {}

            def __init__(self, hold: bool):
                self._hold = hold

            async def __aenter__(self):
                if self._hold:
                    entered.set()
                    await release.wait()
                return self

            async def __aexit__(self, *_):
                pass

            @property
            def content(self):
                return self

            async def iter_chunked(self, _):
                text = "stale reply that must never post" if self._hold else "OK"
                yield json.dumps({"choices": [{"message": {"content": text}}]}).encode()

        def fake_upstream(_session, _url, **_kwargs):
            nonlocal call_count
            call_count += 1
            return _HeldResponse(hold=call_count > 1)

        self.app.state.chat_provider = ChatProvider(self.config)
        bot_conn = connect(self.config.db_path)
        bot_provider = ChatProvider(self.config)
        chat = MentionChat(self.config, bot_conn, bot_provider)
        try:
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_upstream):
                saved = await self.save_provider(api_key="fixture-only-key")
                self.assertEqual(saved.status_code, 303, saved.text)
                self.assertEqual(call_count, 1)

                msg = message("<@99> hold this response", user=1, channel=10, display_name="Dana")
                msg.channel.send = AsyncMock()
                task = asyncio.create_task(chat.handle(msg, 99))
                await entered.wait()

                # Panel commits a character edit while upstream response is held in flight.
                rev_before = load_chat_settings_row(self.conn).revision
                edited = await self.client.post(
                    f"/characters/{seed.id}",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev_before),
                        "name": "Assistant",
                        "description": "Updated while upstream response was in flight.",
                        "personality": "",
                        "scenario": "",
                        "system_prompt": "",
                        "post_history_instructions": "",
                        "examples": "",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(edited.status_code, 303, edited.text)
                self.assertEqual(call_count, 2)
                self.assertEqual(load_chat_settings_row(self.conn).revision, rev_before + 1)

                release.set()
                await task
                msg.reply.assert_not_awaited()
                msg.channel.send.assert_not_awaited()
        finally:
            await bot_provider.close()
            bot_conn.close()


class _ChatPageParser(HTMLParser):
    """Collects the structural facts the chat presentation tests assert on."""

    def __init__(self):
        super().__init__()
        self.title = ""
        self.mobile_title = ""
        self.h1 = []
        self.has_wrapper = False
        self.forms = []
        self.settings_forms = []
        self.sections = []
        self.section_attrs = []
        self.cards = []
        self.labels_for = set()
        self.controls = []
        self.nav_links = []
        self.chat_nav_links = []
        self.banners = []
        self.alerts = []
        self._stack = []
        self._form = None
        self._label_depth = 0
        self._wrapper_depth = 0
        self._in_chat_nav = False
        self._banner = None
        self._banner_link = None
        self._capture = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag not in ("input", "meta", "link", "br"):
            self._stack.append(tag)
        if tag == "div":
            if self._wrapper_depth > 0:
                self._wrapper_depth += 1
            elif "chat-settings" in classes:
                self.has_wrapper = True
                self._wrapper_depth = 1
        in_wrapper = self._wrapper_depth > 0
        if in_wrapper and "card" in classes:
            self.cards.append((tag, attrs))
        if tag == "nav" and attrs.get("aria-label") == "Chat settings":
            self._in_chat_nav = True
        if tag == "p" and "data-chat-feature-state" in attrs:
            self._banner = {"text": "", "attrs": attrs, "links": []}
        elif tag == "a" and self._banner is not None:
            self._banner_link = ["", attrs]
        if tag == "title":
            self._capture = ["title", ""]
        elif tag == "span" and "mobile-header-title" in classes:
            self._capture = ["mobile_title", ""]
        elif tag == "h1":
            self._capture = ["h1", ""]
        elif tag == "a" and "nav-link" in classes:
            self._capture = ["nav", "", attrs]
        elif tag == "a" and self._in_chat_nav:
            self._capture = ["chat_nav", "", attrs]
        elif tag == "div" and "alert" in classes and "toast" not in classes:
            self._capture = ["alert", "", attrs]
        elif tag == "form":
            self._form = {
                "attrs": attrs,
                "fields": [],
                "buttons": [],
                "nested": self._form is not None,
                "in_wrapper": in_wrapper,
            }
            self.forms.append(self._form)
            if in_wrapper:
                self.settings_forms.append(self._form)
        elif tag == "label":
            self._label_depth += 1
            if attrs.get("for"):
                self.labels_for.add(attrs["for"])
        if attrs.get("data-chat-section"):
            self.sections.append(attrs["data-chat-section"])
            self.section_attrs.append((attrs["data-chat-section"], attrs))
        if tag in ("input", "textarea", "select"):
            entry = dict(attrs, tag=tag, wrapped=self._label_depth > 0, form=self._form)
            self.controls.append(entry)
            if self._form is not None:
                self._form["fields"].append(entry)
        if tag == "button" and self._form is not None:
            self._capture = ["button", "", attrs]

    def handle_endtag(self, tag):
        if self._stack and self._stack[-1] == tag:
            self._stack.pop()
        if tag == "div" and self._wrapper_depth > 0:
            self._wrapper_depth -= 1
        if tag == "nav" and self._in_chat_nav:
            self._in_chat_nav = False
        if tag == "a" and self._banner_link is not None:
            self._banner["links"].append((" ".join(self._banner_link[0].split()), self._banner_link[1]))
            self._banner_link = None
        if tag == "p" and self._banner is not None:
            self.banners.append((
                " ".join(self._banner["text"].split()),
                self._banner["attrs"],
                self._banner["links"],
            ))
            self._banner = None
        if tag == "form":
            self._form = None
        elif tag == "label":
            self._label_depth -= 1
        if self._capture and tag in ("title", "span", "h1", "a", "div", "button"):
            kind, text, *rest = self._capture
            text = " ".join(text.split())
            if kind == "title" and tag == "title":
                self.title = text
            elif kind == "mobile_title" and tag == "span":
                self.mobile_title = text
            elif kind == "h1" and tag == "h1":
                self.h1.append(text)
            elif kind == "nav" and tag == "a":
                self.nav_links.append((text, rest[0]))
            elif kind == "chat_nav" and tag == "a":
                self.chat_nav_links.append((text, rest[0]))
            elif kind == "alert" and tag == "div":
                self.alerts.append((text, rest[0]))
            elif kind == "button" and tag == "button":
                self.forms[-1]["buttons"].append((text, rest[0]))
            else:
                return
            self._capture = None

    def handle_data(self, data):
        if self._banner is not None:
            self._banner["text"] += data
        if self._banner_link is not None:
            self._banner_link[0] += data
        if self._capture:
            self._capture[1] += data


def _parse_chat_page(html):
    parser = _ChatPageParser()
    parser.feed(html)
    return parser


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatPagePresentation(_ChatPanelFixture):
    """Presentation-only checks for the split chat settings pages."""

    CHAT_PAGES = (
        ("/chat/behavior", "Discord behavior"),
        ("/chat/model", "Model replies"),
        ("/chat/profiles", "Assistants & context"),
        ("/chat/tools", "Tools"),
        ("/chat/privacy", "Privacy"),
    )
    EXPECTED_CHAT_NAV = (
        ("/chat/behavior", "Discord behavior"),
        ("/chat/model", "Model replies"),
        ("/chat/profiles", "Assistants & context"),
        ("/chat/tools", "Tools"),
        ("/chat/privacy", "Privacy"),
        ("/characters", "Manage characters"),
    )
    MAIN_FIELDS = ["csrf_token", "revision", "enabled", "fallback_reply", "base_url", "model", "api_key", "clear_key"]
    BANNER_TEXT = {
        "off": (
            "Chat feature is off. Enable Chat on the Features page to handle "
            "Discord mentions and replies. Settings can still be edited."
        ),
        "pending": (
            "Chat feature change is pending. Check the Features page for the "
            "applied state. Settings can still be edited."
        ),
        "failed": (
            "Chat feature change failed. Check the Features page for details. "
            "Settings can still be edited."
        ),
    }

    async def page(self, path="/chat/model"):
        response = await self.client.get(path)
        self.assertEqual(response.status_code, 200)
        return response, _parse_chat_page(response.text)

    def settings_form(self, dom, expected_action):
        self.assertEqual(len(dom.settings_forms), 1)
        form = dom.settings_forms[0]
        self.assertEqual(form["attrs"].get("action"), expected_action)
        self.assertEqual(form["attrs"].get("method"), "post")
        self.assertFalse(form["nested"])
        return form

    def assert_chat_nav(self, dom, active_path):
        self.assertEqual(
            [(attrs.get("href"), text) for text, attrs in dom.chat_nav_links],
            list(self.EXPECTED_CHAT_NAV),
        )
        current = [
            attrs.get("href")
            for _, attrs in dom.chat_nav_links
            if attrs.get("aria-current") == "page"
        ]
        self.assertEqual(current, [active_path])
        manage_chars_attrs = dict(
            (attrs.get("href"), attrs) for _, attrs in dom.chat_nav_links
        )["/characters"]
        self.assertNotIn("aria-current", manage_chars_attrs)

    async def test_titles_single_heading_and_navigation_matrix(self):
        for path, title in self.CHAT_PAGES:
            with self.subTest(path=path):
                response, dom = await self.page(path)
                self.assertTrue(dom.has_wrapper)
                self.assertEqual(dom.title, f"{title} | Bot Admin")
                self.assertEqual(dom.h1, [title])
                self.assertEqual(dom.mobile_title, title)
                self.assertEqual(
                    [attrs.get("href") for _, attrs in dom.nav_links],
                    ["/", "/features", "/channels", "/audit", "/settings"],
                )
                self.assertFalse(any(attrs.get("href", "").startswith("/chat") for _, attrs in dom.nav_links))
                self.assertFalse(any(attrs.get("aria-current") == "page" for _, attrs in dom.nav_links))
                self.assert_chat_nav(dom, path)
                self.assertRegex(
                    response.text,
                    r'<div class="page-header-actions">\s*<a href="/features" class="btn btn-secondary">Features</a>\s*</div>',
                )
                self.settings_form(dom, path)
                self.assertNotIn('data-chat-section="status"', response.text)
                self.assertNotIn("Reply status", response.text)
                self.assertNotIn("Turn generated replies off", response.text)
                self.assertNotIn("data-chat-off-form", response.text)
                self.assertNotIn("arky", response.text.lower())

    async def test_section_order_controls_and_single_model_card(self):
        response, dom = await self.page("/chat/model")
        self.assertEqual(dom.sections, ["behavior", "provider", "key", "save"])
        self.assertEqual(len(dom.cards), 1)
        card_tag, card_attrs = dom.cards[0]
        self.assertEqual(card_tag, "form")
        self.assertIn("data-chat-form", card_attrs)
        for name, attrs in dom.section_attrs:
            with self.subTest(section=name):
                self.assertNotIn("card", (attrs.get("class") or "").split())

        html = response.text
        key_start = html.index('data-chat-section="key"')
        key_end = html.index('data-chat-section="save"')
        key_html = html[key_start:key_end]
        for marker in ("data-chat-key-status", 'name="api_key"', 'name="clear_key"', "Encryption file"):
            self.assertIn(marker, key_html)
        provider_html = html[html.index('data-chat-section="provider"'):key_start]
        self.assertIn('name="base_url"', provider_html)
        self.assertIn('name="model"', provider_html)
        self.assertNotIn('name="api_key"', provider_html)
        behavior_html = html[html.index('data-chat-section="behavior"'):html.index('data-chat-section="provider"')]
        self.assertIn('name="enabled"', behavior_html)
        self.assertIn('name="fallback_reply"', behavior_html)

        expected_controls = {
            "/chat/behavior": {"reply_trigger_enabled", "ack_reaction_enabled", "ack_emoji", "typing_indicator_enabled"},
            "/chat/profiles": {"default_character_id", "context_tokens", "context_messages"},
            "/chat/tools": {
                "tools_enabled",
                "tool_turn_timeout_s",
                "web_search_timeout_s",
                "tool_output_bytes",
                "web_search_max_results",
                "web_search_requests_per_minute",
            },
            "/chat/privacy": set(PRIVACY_FIELDS),
        }
        for path, names in expected_controls.items():
            with self.subTest(controls_page=path):
                _, page_dom = await self.page(path)
                form = self.settings_form(page_dom, path)
                present = {field.get("name") for field in form["fields"]}
                self.assertTrue(names.issubset(present), (path, names - present))

    async def test_model_form_payload_and_primary_save_are_preserved(self):
        _, dom = await self.page("/chat/model")
        main = self.settings_form(dom, "/chat/model")
        row = load_chat_settings_row(self.conn)
        self.assertEqual([field.get("name") for field in main["fields"]], self.MAIN_FIELDS)
        fields = {field["name"]: field for field in main["fields"]}
        self.assertEqual(fields["csrf_token"]["value"], self.csrf)
        self.assertEqual(fields["revision"]["value"], str(row.revision))
        self.assertEqual(fields["enabled"]["type"], "checkbox")
        self.assertEqual(fields["clear_key"]["type"], "checkbox")
        self.assertEqual(fields["fallback_reply"]["tag"], "textarea")
        self.assertEqual(fields["fallback_reply"]["maxlength"], "2000")
        self.assertIn("required", fields["fallback_reply"])
        self.assertEqual((fields["base_url"]["type"], fields["base_url"]["maxlength"]), ("url", "2048"))
        self.assertEqual(fields["model"]["maxlength"], "256")
        self.assertEqual(fields["api_key"]["type"], "password")
        self.assertEqual(fields["api_key"]["autocomplete"], "new-password")
        self.assertNotIn("value", fields["api_key"])
        self.assertNotIn("action", fields)
        self.assertEqual(len(main["buttons"]), 1)
        save_text, save_attrs = main["buttons"][0]
        self.assertEqual(save_text, "Save")
        self.assertEqual(save_attrs.get("type"), "submit")
        self.assertIn("btn-primary", save_attrs["class"].split())
        self.assertEqual(save_attrs.get("aria-describedby"), "chat-verify-when chat-verify-never")

    async def test_verification_explanation_key_statuses_and_checkbox_state(self):
        self._enable_chat_feature()
        response, dom = await self.page("/chat/model")
        text = " ".join(response.text.split())
        self.assertIn("When saving contacts the provider", text)
        self.assertIn("sends one fixed test prompt to the provider", text)
        self.assertIn("If verification fails, nothing is saved.", text)
        self.assertIn("To turn model replies off, clear <strong>Enable model replies</strong> and select <strong>Save</strong>.", text)
        self.assertIn("A save that turns model replies off and an edit to only the reply-when-off text never contact the provider.", text)
        self.assertIn("After a save, the bot discards replies that it started before the change.", text)
        self.assertIn("unless the same save turns model replies off", text)
        self.assertIn("If a key is stored, changing the origin requires", text)
        self.assertIn("still finishes, but the bot discards its reply", text)
        self.assertNotIn("Turn generated replies off", text)
        self.assertNotIn("stops replies that are still in progress", text)
        self.assertNotIn("posts no reply that it started", text)
        self.assertNotIn("right away", text)
        self.assertEqual(text.count("already sending to Discord may still post."), 1)
        enabled_cb = next(c for c in dom.controls if c.get("name") == "enabled")
        self.assertEqual(enabled_cb.get("data-chat-state"), "off")
        self.assertNotIn("data-chat-saved-state", enabled_cb)
        self.assertIn(">none<", text)
        self.assertIn("No key is stored. Requests are sent without an API key.", text)

        await self.save_provider(api_key="fixture-key")
        resp_on, dom_on = await self.page("/chat/model")
        text_on = " ".join(resp_on.text.split())
        enabled_cb_on = next(c for c in dom_on.controls if c.get("name") == "enabled")
        self.assertEqual(enabled_cb_on.get("data-chat-state"), "on")
        self.assertNotIn("data-chat-saved-state", enabled_cb_on)
        self.assertIn(">configured<", text_on)
        self.assertIn("A key is stored for this provider's origin. Stored keys are never shown.", text_on)
        self.assertNotIn("fixture-key", text_on)

        self.key_file.unlink()
        resp_unreadable, _ = await self.page("/chat/model")
        text_unreadable = " ".join(resp_unreadable.text.split())
        self.assertIn(">unreadable<", text_unreadable)
        self.assertIn(
            "Edits to only the reply-when-off text still work when the saved provider fields are valid.",
            text_unreadable,
        )
        self.assertIn(
            "To turn model replies off, clear <strong>Enable model replies</strong> and select <strong>Save</strong>.",
            text_unreadable,
        )
        self.assertIn("If the saved base URL is invalid, blank it in the same save.", text_unreadable)
        self.assertIn(
            "If you enter a valid URL in its place, clear or replace the stored key in the same save.",
            text_unreadable,
        )

        disabled = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(disabled.status_code, 303)
        _, dom_off = await self.page("/chat/model")
        enabled_cb_off = next(c for c in dom_off.controls if c.get("name") == "enabled")
        self.assertEqual(enabled_cb_off.get("data-chat-state"), "off")

    async def test_chat_feature_states_banners_effective_labels_help_copy_and_editable_forms(self):
        bare_reply_sentence = (
            "A reply to the bot that contains only its mention gets a request "
            "for text when Reply to replies is on."
        )

        def _assert_banner(dom, mode):
            self.assertEqual(len(dom.banners), 1)
            banner_text, banner_attrs, banner_links = dom.banners[0]
            self.assertEqual(banner_attrs.get("data-chat-feature-state"), mode)
            self.assertEqual(banner_text, self.BANNER_TEXT[mode])
            self.assertEqual(
                [(attrs.get("href"), text) for text, attrs in banner_links],
                [("/features", "Features")],
            )

        # 1. Missing feature row is treated as inactive (off) across all five pages.
        for path, _ in self.CHAT_PAGES:
            with self.subTest(state="missing_row", path=path):
                resp, dom = await self.page(path)
                _assert_banner(dom, "off")
                self.settings_form(dom, path)
                if path in ("/chat/behavior", "/chat/tools", "/chat/privacy"):
                    self.assertIn("When Chat is active:", resp.text)
                    self.assertNotIn(">Effective:", resp.text)
        missing_resp, missing_dom = await self.page("/chat/model")
        missing_text = " ".join(missing_resp.text.split())
        enabled_cb = next(c for c in missing_dom.controls if c.get("name") == "enabled")
        self.assertEqual(enabled_cb.get("data-chat-saved-state"), "off")
        self.assertNotIn("data-chat-state", enabled_cb)
        self.assertNotIn("Eligible messages get the reply-when-off text", missing_text)
        self.assertNotIn("Eligible messages with text get a generated reply", missing_text)
        self.assertNotIn(bare_reply_sentence, missing_text)
        self.assertIn("while the Chat feature is active and generated replies are off", missing_text)

        # 2. Seeded confirmed off with chat.enabled=False and chat.enabled=True.
        self._set_chat_feature(desired=False, status="disabled", revision=0, applied_revision=0)
        for enable_generated in (False, True):
            with self.subTest(state="confirmed_off", chat_enabled=enable_generated):
                if enable_generated:
                    r_save = await self.save_provider()
                    self.assertEqual(r_save.status_code, 303)
                resp, dom = await self.page("/chat/model")
                text = " ".join(resp.text.split())
                _assert_banner(dom, "off")
                cb = next(c for c in dom.controls if c.get("name") == "enabled")
                self.assertEqual(cb.get("data-chat-saved-state"), "on" if enable_generated else "off")
                self.assertNotIn("data-chat-state", cb)
                self.assertNotIn("Eligible messages get the reply-when-off text", text)
                self.assertNotIn("Eligible messages with text get a generated reply", text)
                self.assertNotIn(bare_reply_sentence, text)
                self.settings_form(dom, "/chat/model")

        # Fallback save still succeeds while Chat feature is confirmed off.
        edited_off = await self.client.post("/chat/model", data=self.form(fallback_reply="saved while off"))
        self.assertEqual(edited_off.status_code, 303)
        self.assertEqual(load_chat_settings_row(self.conn).fallback_reply, "saved while off")

        # 3. Applied on: banner absent on all pages, Effective labels shown, moved help copy shown on model page.
        self._enable_chat_feature()
        for path, _ in self.CHAT_PAGES:
            with self.subTest(state="applied_on", path=path):
                resp, dom = await self.page(path)
                self.assertEqual(dom.banners, [])
                self.assertNotIn("data-chat-feature-state", resp.text)
                self.settings_form(dom, path)
                if path in ("/chat/behavior", "/chat/tools", "/chat/privacy"):
                    self.assertIn("Effective:", resp.text)
                    self.assertNotIn("When Chat is active:", resp.text)

        on_resp, on_dom = await self.page("/chat/model")
        on_text = " ".join(on_resp.text.split())
        cb_on = next(c for c in on_dom.controls if c.get("name") == "enabled")
        self.assertEqual(cb_on.get("data-chat-state"), "on")
        self.assertNotIn("data-chat-saved-state", cb_on)
        self.assertIn("Eligible messages with text get a generated reply.", on_text)
        self.assertIn(bare_reply_sentence, on_text)
        self.assertNotIn("Eligible messages get the reply-when-off text below", on_text)

        disabled_gen = await self.client.post("/chat/model", data=self.form(include_enabled=False))
        self.assertEqual(disabled_gen.status_code, 303)
        fallback_resp, fallback_dom = await self.page("/chat/model")
        fallback_text = " ".join(fallback_resp.text.split())
        cb_off = next(c for c in fallback_dom.controls if c.get("name") == "enabled")
        self.assertEqual(cb_off.get("data-chat-state"), "off")
        self.assertNotIn("data-chat-saved-state", cb_off)
        self.assertIn("Eligible messages get the reply-when-off text below without contacting the provider.", fallback_text)
        self.assertNotIn("Eligible messages with text get a generated reply.", fallback_text)
        self.assertNotIn(bare_reply_sentence, fallback_text)

        # Re-enable model replies so pending/failed states verify the enabled-help sentences stay hidden when inactive.
        re_enabled = await self.save_provider()
        self.assertEqual(re_enabled.status_code, 303)

        # 4. Pending disable, pending enable, and failed change show the exact banner and hide live help copy.
        for label, desired, status, rev, applied_rev, reason, expected in (
            ("pending_disable", False, "pending", 2, 1, None, "pending"),
            ("pending_enable", True, "pending", 3, 2, None, "pending"),
            ("failed_change", True, "failed", 3, 2, "Feature failed to load", "failed"),
        ):
            self._set_chat_feature(
                desired=desired,
                status=status,
                revision=rev,
                applied_revision=applied_rev,
                reason=reason,
            )
            for path, _ in self.CHAT_PAGES:
                with self.subTest(state=label, path=path):
                    resp, dom = await self.page(path)
                    _assert_banner(dom, expected)
                    self.settings_form(dom, path)
            model_resp, model_dom = await self.page("/chat/model")
            model_text = " ".join(model_resp.text.split())
            cb_inactive = next(c for c in model_dom.controls if c.get("name") == "enabled")
            self.assertEqual(cb_inactive.get("data-chat-saved-state"), "on")
            self.assertNotIn("data-chat-state", cb_inactive)
            self.assertNotIn("Eligible messages get the reply-when-off text", model_text)
            self.assertNotIn("Eligible messages with text get a generated reply", model_text)
            self.assertNotIn(bare_reply_sentence, model_text)

    async def test_every_visible_control_has_a_label_and_help_targets_exist(self):
        self.conn.execute(
            "INSERT OR REPLACE INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected) "
            "VALUES (1, '2026-12-07T00:00:00+00:00', '2026-12-07T00:00:00+00:00', '7', 0, '1.0', 1)"
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO guild_channels "
            "(guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
            "VALUES ('7', '10', 'general', 'text', '1', 'Community', '2026-12-07T00:00:00+00:00')"
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
            "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
        )
        for path, _ in self.CHAT_PAGES:
            with self.subTest(path=path):
                response, dom = await self.page(path)
                visible = [control for control in dom.controls if control.get("type") != "hidden"]
                self.assertTrue(visible)
                for control in visible:
                    with self.subTest(path=path, name=control.get("name")):
                        self.assertTrue(control["wrapped"] or control.get("id") in dom.labels_for)
                        for target in (control.get("aria-describedby") or "").split():
                            self.assertIn(f'id="{target}"', response.text)

    async def test_errors_and_stale_revisions_redraw_each_page(self):
        # Bump revision once so revision="0" is stale on every page.
        bump = await self.client.post("/chat/model", data=self.form(fallback_reply="rev-one"))
        self.assertEqual(bump.status_code, 303)
        current_rev = str(load_chat_settings_row(self.conn).revision)

        cases = (
            (
                "/chat/behavior",
                "Discord behavior",
                {
                    "csrf_token": self.csrf,
                    "revision": current_rev,
                    "ack_emoji": "invalid emoji",
                    "reply_trigger_enabled": "on",
                    "ack_reaction_enabled": "on",
                    "typing_indicator_enabled": "on",
                },
                {
                    "csrf_token": self.csrf,
                    "revision": "0",
                    "ack_emoji": "👍",
                    "reply_trigger_enabled": "on",
                    "ack_reaction_enabled": "on",
                    "typing_indicator_enabled": "on",
                },
                "field_errors",
                'id="ack_emoji-error"',
            ),
            (
                "/chat/model",
                "Model replies",
                self.form(revision="invalid"),
                self.form(revision="0"),
                "alert",
                "Invalid settings. Check the fields. Replace or clear an unreadable key before enabling or changing provider.",
            ),
            (
                "/chat/profiles",
                "Assistants & context",
                {
                    "csrf_token": self.csrf,
                    "revision": current_rev,
                    "default_character_id": "",
                    "context_tokens": "100",
                    "context_messages": "0",
                },
                {
                    "csrf_token": self.csrf,
                    "revision": "0",
                    "default_character_id": "",
                    "context_tokens": "4096",
                    "context_messages": "0",
                },
                "alert",
                "Invalid assistant or context settings. Check the selections and try again.",
            ),
            (
                "/chat/tools",
                "Tools",
                {
                    "csrf_token": self.csrf,
                    "revision": current_rev,
                    "tool_turn_timeout_s": "99",
                    "web_search_timeout_s": "4",
                    "tool_output_bytes": "2048",
                    "web_search_max_results": "4",
                    "web_search_requests_per_minute": "12",
                },
                {
                    "csrf_token": self.csrf,
                    "revision": "0",
                    "tool_turn_timeout_s": "30",
                    "web_search_timeout_s": "4",
                    "tool_output_bytes": "2048",
                    "web_search_max_results": "4",
                    "web_search_requests_per_minute": "12",
                },
                "alert",
                "Tool turn timeout must be between 17 and 30 seconds.",
            ),
            (
                "/chat/privacy",
                "Privacy",
                {
                    "csrf_token": self.csrf,
                    "revision": current_rev,
                    **dict.fromkeys(PRIVACY_FIELDS, "maybe"),
                },
                {
                    "csrf_token": self.csrf,
                    "revision": "0",
                    **dict.fromkeys(PRIVACY_FIELDS, "on"),
                },
                "alert",
                "Choose On or Off for each privacy filter.",
            ),
        )
        for path, title, bad_payload, stale_payload, error_kind, expected_bad in cases:
            with self.subTest(path=path, kind="invalid"):
                resp = await self.client.post(path, data=bad_payload)
                self.assertEqual(resp.status_code, 400)
                dom = _parse_chat_page(resp.text)
                self.assertEqual(dom.title, f"{title} | Bot Admin")
                self.assertEqual(dom.h1, [title])
                self.assert_chat_nav(dom, path)
                form = self.settings_form(dom, path)
                rev_field = next(f for f in form["fields"] if f.get("name") == "revision")
                self.assertEqual(rev_field["value"], current_rev)
                if error_kind == "alert":
                    self.assertEqual(len(dom.alerts), 1)
                    (alert_text, alert_attrs), = dom.alerts
                    self.assertEqual(alert_text, expected_bad)
                    self.assertEqual(alert_attrs.get("role"), "alert")
                    self.assertIn("alert-error", alert_attrs["class"].split())
                    self.assertIn(
                        f'<template data-toast data-severity="error" data-text="{expected_bad}">',
                        resp.text,
                    )
                elif error_kind == "field_errors":
                    self.assertEqual(dom.alerts, [])
                    self.assertIn(expected_bad, resp.text)
                else:
                    self.fail(f"unexpected error_kind: {error_kind!r}")

            with self.subTest(path=path, kind="stale"):
                stale = await self.client.post(path, data=stale_payload)
                self.assertEqual(stale.status_code, 409)
                dom = _parse_chat_page(stale.text)
                self.assertEqual(dom.title, f"{title} | Bot Admin")
                self.assertEqual(dom.h1, [title])
                self.assert_chat_nav(dom, path)
                form = self.settings_form(dom, path)
                rev_field = next(f for f in form["fields"] if f.get("name") == "revision")
                self.assertEqual(rev_field["value"], current_rev)
                self.assertEqual(len(dom.alerts), 1)
                (alert_text, alert_attrs), = dom.alerts
                self.assertEqual(alert_text, "Settings changed. Reload and try again.")
                self.assertEqual(alert_attrs.get("role"), "alert")
                self.assertIn("alert-error", alert_attrs["class"].split())
                self.assertIn(
                    '<template data-toast data-severity="error" data-text="Settings changed. Reload and try again.">',
                    stale.text,
                )


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatBehaviorPanel(_ChatPanelFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._enable_chat_feature()

    TOGGLES = {
        "reply_trigger_enabled": "Reply to replies",
        "ack_reaction_enabled": "Acknowledgement reaction",
        "typing_indicator_enabled": "Typing indicator",
    }

    async def rendered_behavior(self):
        page = await self.client.get("/chat/behavior")
        self.assertEqual(page.status_code, 200)
        dom = _parse_chat_page(page.text)
        behavior_forms = [item for item in dom.settings_forms if item["attrs"].get("action") == "/chat/behavior"]
        self.assertEqual(len(behavior_forms), 1, "Expected one Discord reply behavior form.")
        form = behavior_forms[0]
        self.assertEqual(form["attrs"].get("method"), "post")
        self.assertFalse(form["nested"])
        self.assertEqual(len(form["buttons"]), 1)
        self.assertEqual(form["buttons"][0][1].get("type"), "submit")
        values = {}
        for name in self.TOGGLES:
            radios = [field for field in form["fields"] if field["name"] == name]
            self.assertEqual([(radio["type"], radio["value"]) for radio in radios],
                             [("radio", "on"), ("radio", "off")])
            selected, = [radio for radio in radios if "checked" in radio]
            values[name] = selected["value"]
        for name in ("csrf_token", "revision", "ack_emoji"):
            field, = [field for field in form["fields"] if field["name"] == name]
            self.assertNotIn("disabled", field)
            self.assertNotIn("readonly", field)
            values[name] = field["value"]
        return page.text, values

    def assert_badges(self, html, toggle, state):
        for badge in ("saved", "effective"):
            self.assertRegex(
                html, rf'(?i)data-behavior-{badge}="{toggle}"[^>]*>\s*{badge}:\s*{state}\b',
            )

    async def post_behavior(self, form):
        response = await self.client.post(
            "/chat/behavior", content=urlencode(form),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if response.status_code == 303:
            self.assertEqual(response.headers["location"], "/chat/behavior?notice=chat-behavior-saved")
        return response

    def behavior_audit(self):
        return self.conn.execute(
            "SELECT actor, target, change_json FROM audit_log WHERE action = 'chat.behavior.update'",
        ).fetchall()

    async def test_effective_badges_with_generated_replies_off_and_on(self):
        html, form = await self.rendered_behavior()
        self.assertIn("Discord reply behavior", html)
        self.assertIn("Acknowledgement emoji", html)
        self.assertEqual(form["csrf_token"], self.csrf)
        self.assertEqual(form["ack_emoji"], "👀")
        for toggle, label in self.TOGGLES.items():
            with self.subTest(toggle=toggle, generated_replies=False):
                self.assertIn(label, html)
                self.assertEqual(form[toggle], "on")
                self.assert_badges(html, toggle, "on")

        self.assertEqual((await self.save_provider()).status_code, 303)
        html, form = await self.rendered_behavior()
        for toggle in self.TOGGLES:
            with self.subTest(toggle=toggle, generated_replies=True):
                self.assertEqual(form[toggle], "on")
                self.assert_badges(html, toggle, "on")

    async def test_acknowledgement_badges_when_toggle_is_off(self):
        toggle = "ack_reaction_enabled"
        _, form = await self.rendered_behavior()
        self.assertEqual((await self.post_behavior(dict(form, ack_reaction_enabled="off"))).status_code, 303)
        html, form = await self.rendered_behavior()
        self.assertEqual(form[toggle], "off")
        self.assert_badges(html, toggle, "off")

    async def test_acknowledgement_effective_off_when_stored_emoji_is_malformed(self):
        self.conn.execute("UPDATE chat_settings SET ack_emoji = 'bad emoji' WHERE id = 1")
        html, form = await self.rendered_behavior()
        self.assertEqual(form["ack_reaction_enabled"], "on")
        self.assertIn('data-behavior-saved="ack_reaction_enabled">Saved: On</span>', html)
        self.assertIn('data-behavior-effective="ack_reaction_enabled">Effective: Off</span>', html)

    async def test_roundtrip_audits_changes_and_normalized_noop_makes_no_external_calls(self):
        _, form = await self.rendered_behavior()
        before = load_chat_settings_row(self.conn)
        changed = {
            **form, **dict.fromkeys(self.TOGGLES, "off"), "ack_emoji": " <a:wave:123> ",
        }
        with patch("aiohttp.ClientSession._request", new_callable=AsyncMock) as network:
            self.assertEqual((await self.post_behavior(form)).status_code, 303)
            self.assertEqual(load_chat_settings_row(self.conn), before)
            self.assertEqual(self.behavior_audit(), [])
            self.assertEqual((await self.post_behavior(changed)).status_code, 303)
            saved = load_chat_settings_row(self.conn)
            self.assertEqual(saved.revision, before.revision + 1)
            self.assertEqual(saved.ack_emoji, "wave:123")
            for toggle in self.TOGGLES:
                self.assertFalse(getattr(saved, toggle))
            audit, = self.behavior_audit()
            self.assertEqual((audit["actor"], audit["target"]), ("admin", "chat_settings"))
            self.assertEqual(json.loads(audit["change_json"]), {
                "revision": saved.revision,
                "changed_fields": {
                    **{toggle: {"before": True, "after": False} for toggle in self.TOGGLES},
                    "ack_emoji": {"before": "👀", "after": "wave:123"},
                },
            })
            html, rendered = await self.rendered_behavior()
            self.assertEqual(rendered["ack_emoji"], "wave:123")
            self.assertEqual(rendered["revision"], str(saved.revision))
            for toggle in self.TOGGLES:
                self.assertEqual(rendered[toggle], "off")
                self.assert_badges(html, toggle, "off")
            original = dict(rendered, ack_emoji="<:wave:123>")
            self.assertEqual((await self.post_behavior(original)).status_code, 303)
            self.assertEqual(load_chat_settings_row(self.conn), saved)
            self.assertEqual(len(self.behavior_audit()), 1)

            updated = await self.post_behavior(dict(rendered, ack_emoji="👍🏾"))
            self.assertEqual(updated.status_code, 303)
            self.assertEqual((await self.rendered_behavior())[1]["ack_emoji"], "👍🏾")
            network.assert_not_called()
        self.provider.probe.assert_not_awaited()

    async def test_field_errors_preserve_state_even_when_reactions_are_off(self):
        _, form = await self.rendered_behavior()
        self.assertEqual((await self.post_behavior(dict(form, ack_reaction_enabled="off"))).status_code, 303)
        _, form = await self.rendered_behavior()
        before = load_chat_settings_row(self.conn)
        for field, value in (
            *((toggle, "yes") for toggle in self.TOGGLES),
            ("ack_emoji", ""),
            ("ack_emoji", "one emoji please"),
            ("ack_emoji", "👀" * 65),
            ("ack_emoji", "<:wave:000123>"),
        ):
            with self.subTest(field=field, value=value):
                response = await self.post_behavior(dict(form, **{field: value}))
                self.assertEqual(response.status_code, 400)
                self.assertIn(f'id="{field}-error"', response.text)
                invalid = [
                    control for control in _parse_chat_page(response.text).controls
                    if control.get("name") == field and control.get("aria-invalid") == "true"
                ]
                self.assertTrue(invalid)
                for control in invalid:
                    self.assertIn(f"{field}-error", control.get("aria-describedby", "").split())
        self.assertEqual(load_chat_settings_row(self.conn), before)
        self.assertEqual(len(self.behavior_audit()), 1)
        self.provider.probe.assert_not_awaited()

    async def test_behavior_requires_authentication_and_csrf(self):
        _, form = await self.rendered_behavior()
        before = load_chat_settings_row(self.conn)
        changed = dict(form, typing_indicator_enabled="off")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test",
        ) as anon:
            response = await anon.post("/chat/behavior", data=changed)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.headers["location"], "/login")
        response = await self.post_behavior(dict(changed, csrf_token="bad"))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(load_chat_settings_row(self.conn), before)
        self.assertEqual(self.behavior_audit(), [])

    async def test_concurrent_saves_conflict_and_stale_noop_requires_reload(self):
        _, form = await self.rendered_behavior()
        responses = await asyncio.gather(
            self.post_behavior(dict(form, typing_indicator_enabled="off")),
            self.post_behavior(dict(form, reply_trigger_enabled="off")),
        )
        self.assertEqual(sorted(response.status_code for response in responses), [303, 409])
        _, rendered = await self.rendered_behavior()
        stale = await self.post_behavior(dict(rendered, revision=form["revision"]))
        self.assertEqual(stale.status_code, 409)
        for response in (*responses, stale):
            if response.status_code == 409:
                self.assertIn("Reload and try again", response.text)
        self.assertEqual(len(self.behavior_audit()), 1)
        self.provider.probe.assert_not_awaited()


class TestChatScopedStyles(unittest.TestCase):
    def test_chat_rules_are_scoped_to_chat_settings(self):
        css = (Path(__file__).resolve().parent.parent / "aibot/panel/static/style.css").read_text()
        start = css.index("/* Chat settings page (scoped to .chat-settings) */")
        end = css.index("/* Tablet breakpoint", start)
        block = re.sub(r"/\*.*?\*/", "", css[start:end], flags=re.S)
        selectors = []
        for prelude in re.findall(r"([^{}]+)\{", block):
            prelude = prelude.strip()
            if prelude.startswith("@media"):
                continue
            selectors.extend(part.strip() for part in prelude.split(","))
        self.assertTrue(selectors)
        for selector in selectors:
            with self.subTest(selector=selector):
                self.assertTrue(selector.startswith(".chat-settings"), selector)
        self.assertIn(":focus-visible", block)
        self.assertIn("@media (max-width: 639px)", block)


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatToolsPanel(_ChatPanelFixture):
    def _seed_guild_and_channels(self, channels: tuple[tuple[str, str], ...] = (("10", "general"),)) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO bot_status (id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected) "
            "VALUES (1, '2026-12-08T00:00:00+00:00', '2026-12-08T00:00:00+00:00', '7', 0, '0.1', 1)"
        )
        for cid, name in channels:
            self.conn.execute(
                "INSERT OR REPLACE INTO guild_channels (guild_id, channel_id, name, kind, updated_at) "
                "VALUES ('7', ?, ?, 'text', '2026-12-08T00:00:00+00:00')",
                (cid, name),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', ?, '2026-12-08T00:00:00+00:00', 'panel')",
                (cid,),
            )

    def _tools_form(self, **overrides: str) -> dict[str, str]:
        row = load_chat_settings_row(self.conn)
        data = {
            "csrf_token": self.csrf,
            "revision": str(row.revision),
            "guild_id": "7",
            "tool_turn_timeout_s": str(row.tool_turn_timeout_s),
            "web_search_timeout_s": str(row.web_search_timeout_s),
            "tool_output_bytes": str(row.tool_output_bytes),
            "web_search_max_results": str(row.web_search_max_results),
            "web_search_requests_per_minute": str(row.web_search_requests_per_minute),
        }
        if row.tools_enabled:
            data["tools_enabled"] = "on"
        data.update(overrides)
        return data

    async def test_tools_auth_csrf_validation_preserve_provider_ciphertext_and_audit(self) -> None:
        self._seed_guild_and_channels((("10", "general"), ("20", "research")))
        r_prov = await self.save_provider(api_key="fixture-secret-preserve")
        self.assertEqual(r_prov.status_code, 303)
        self.provider.probe.reset_mock()

        before = load_chat_settings_row(self.conn)
        assert before.api_key_ciphertext is not None

        # Unauthenticated POST /chat/tools redirects; missing CSRF returns 403.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test") as anon:
            r_anon = await anon.post("/chat/tools", data=self._tools_form())
            self.assertEqual(r_anon.status_code, 303)
        r_csrf = await self.client.post("/chat/tools", data={"revision": str(before.revision)})
        self.assertEqual(r_csrf.status_code, 403)

        # Invalid timeout combos, strict ints, unknown tool, invalid toggle value -> 400.
        for bad in (
            {"web_search_timeout_s": "2"},
            {"web_search_timeout_s": "3", "tool_turn_timeout_s": "16"},
            {"web_search_timeout_s": "4", "tool_turn_timeout_s": "17"},
            {"tool_turn_timeout_s": "31"},
            {"tool_output_bytes": "511"},
            {"channel_tool:10:unknown_tool": "on"},
            {"channel_tool:10:web_search": "maybe"},
            {"guild_id": "999"},
        ):
            with self.subTest(bad=bad):
                res = await self.client.post("/chat/tools", data=self._tools_form(**bad))
                self.assertEqual(res.status_code, 400)
                self.assertEqual(load_chat_settings_row(self.conn).revision, before.revision)

        # Valid save updates budgets + channel 10 toggle, bumps revision, writes audit, zero probes,
        # and preserves base_url, model, and raw api_key_ciphertext byte-for-byte.
        r_ok = await self.client.post(
            "/chat/tools",
            data=self._tools_form(
                tools_enabled="on",
                tool_turn_timeout_s="24",
                web_search_timeout_s="4",
                tool_output_bytes="2048",
                web_search_max_results="5",
                web_search_requests_per_minute="15",
                **{"channel_tool:10:web_search": "on"},
            ),
        )
        self.assertEqual(r_ok.status_code, 303, r_ok.text)
        self.provider.probe.assert_not_awaited()

        after = load_chat_settings_row(self.conn)
        self.assertEqual(after.revision, before.revision + 1)
        self.assertTrue(after.tools_enabled)
        self.assertEqual(after.tool_turn_timeout_s, 24)
        self.assertEqual(after.web_search_max_results, 5)
        self.assertEqual(after.web_search_requests_per_minute, 15)
        self.assertEqual(after.base_url, before.base_url)
        self.assertEqual(after.model, before.model)
        self.assertEqual(
            after.api_key_ciphertext.encode("ascii"),
            before.api_key_ciphertext.encode("ascii"),
        )
        audit_row = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'chat.tools.update' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert audit_row is not None
        audit_data = json.loads(audit_row["change_json"])
        self.assertEqual(audit_data["revision"], after.revision)
        self.assertEqual(
            audit_data["channel_tool_toggles"],
            [{"after": True, "before": False, "channel_id": "10", "guild_id": "7", "tool_name": "web_search"}],
        )

    async def test_privacy_effective_badges_describe_enabled_paths(self) -> None:
        self._enable_chat_feature()
        self._seed_guild_and_channels()
        self.assertEqual((await self.save_provider()).status_code, 303)
        app = create_app(replace(self.config, searxng_origin="http://search.example"), self.conn)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", cookies=self.client.cookies,
        ) as client:
            reply_only = await client.get("/chat/privacy")
            self.assertEqual(reply_only.status_code, 200)
            response = await client.post(
                "/chat/tools",
                data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "on"}),
            )
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.headers["location"], "/chat/tools?notice=chat-tools-saved")
            reply_and_search = await client.get("/chat/privacy")
            self.assertEqual(reply_and_search.status_code, 200)
            for name in ("privacy_prompt_leakage", "privacy_phone", "privacy_street_address"):
                with self.subTest(name=name):
                    self.assertIn(f'data-privacy-effective="{name}">Effective: replies</span>', reply_only.text)
                    self.assertIn(
                        f'data-privacy-effective="{name}">Effective: replies and search</span>',
                        reply_and_search.text,
                    )

    async def test_channels_remove_explicitly_clears_tools_records_audit_and_reallow_starts_off(self) -> None:
        self._seed_guild_and_channels((("10", "general"),))
        r_enable = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "on"}),
        )
        self.assertEqual(r_enable.status_code, 303)
        rev_before = load_chat_settings_row(self.conn).revision

        r_rm = await self.client.post(
            "/channels/remove",
            data={"csrf_token": self.csrf, "guild_id": "7", "channel_id": "10"},
        )
        self.assertEqual(r_rm.status_code, 303)
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev_before + 1)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools WHERE channel_id = '10'").fetchone()[0],
            0,
        )
        audit_row = self.conn.execute(
            "SELECT change_json FROM audit_log WHERE action = 'channel.remove' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert audit_row is not None
        audit = json.loads(audit_row["change_json"])
        self.assertEqual(audit["tools_cleared"], ["web_search"])

        # Re-allowing channel 10 starts with search off.
        r_reallow = await self.client.post(
            "/channels/allow",
            data={"csrf_token": self.csrf, "guild_id": "7", "channel_id": "10"},
        )
        self.assertEqual(r_reallow.status_code, 303)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools WHERE channel_id = '10'").fetchone()[0],
            0,
        )

    async def test_uncatalogued_channel_tool_row_visible_can_be_cleared_and_forged_enable_rejected(self) -> None:
        self._enable_chat_feature()
        self._seed_guild_and_channels((("10", "general"),))
        r_on = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "on"}),
        )
        self.assertEqual(r_on.status_code, 303)

        # Drop channel 10 from guild_channels while keeping it allowed with its saved tool row.
        self.conn.execute("DELETE FROM guild_channels WHERE guild_id = '7' AND channel_id = '10'")

        page = await self.client.get("/chat/tools")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Not in catalog", page.text)
        self.assertIn("<code>10</code>", page.text)
        self.assertIn('data-tool-saved="10:web_search">Saved: on', page.text)
        self.assertIn('data-tool-effective="10:web_search">Effective: off', page.text)

        # Forged enable on uncatalogued channel is rejected with 400.
        rev_before = load_chat_settings_row(self.conn).revision
        r_forged = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "on"}),
        )
        self.assertEqual(r_forged.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev_before)

        # Turning off the existing saved row on an uncatalogued allowed channel succeeds.
        r_clear = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "off"}),
        )
        self.assertEqual(r_clear.status_code, 303)
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools WHERE channel_id = '10'").fetchone()[0],
            0,
        )

    async def test_chat_profiles_and_tools_channel_ordering(self) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected) "
            "VALUES (1, '2026-12-08T00:00:00+00:00', '2026-12-08T00:00:00+00:00', '7', 0, '0.1', 1)"
        )
        rows = [
            # (channel_id, name, kind, category_id, category_name, position, category_position, allowed)
            ("202", "a-late", "text", "40", "Alpha Late", 0, 1, True),
            ("402", "a-dup-90", "text", "90", "Dup Cat", 0, None, True),
            ("200", "a-voice-zero", "voice", "50", "Mixed", 0, 0, True),
            ("10", "alpha-tie", "text", "50", "Mixed", 0, 0, True),
            ("9", "zeta-tie", "text", "50", "Mixed", 0, 0, True),
            ("201", "b-text-one", "text", "50", "Mixed", 1, 0, True),
            ("401", "z-dup-100", "text", "100", "Dup Cat", 0, None, True),
            ("300", "z-uncat", "text", None, None, 0, None, True),
            ("999", "not-allowlisted", "text", "50", "Mixed", 0, None, False),
        ]
        for cid, name, kind, cat_id, cat_name, pos, cat_pos, allowed in rows:
            self.conn.execute(
                "INSERT INTO guild_channels "
                "(guild_id, channel_id, name, kind, category_id, category_name, "
                "position, category_position, updated_at) "
                "VALUES ('7', ?, ?, ?, ?, ?, ?, ?, '2026-12-08T00:00:00+00:00')",
                (cid, name, kind, cat_id, cat_name, pos, cat_pos),
            )
            if allowed:
                self.conn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', ?, '2026-12-08T00:00:00+00:00', 'panel')",
                    (cid,),
                )

        async def _rendered_chat_channel_lists() -> tuple[list[str], list[str]]:
            profiles_page = await self.client.get("/chat/profiles")
            self.assertEqual(profiles_page.status_code, 200)
            tools_page = await self.client.get("/chat/tools")
            self.assertEqual(tools_page.status_code, 200)
            profile_ids = re.findall(r'id="channel-override-([^"]+)"', profiles_page.text)
            tool_ids = re.findall(r'<tr data-tool-channel="([^"]+)"', tools_page.text)
            return profile_ids, tool_ids

        # Positioned order: uncategorized first, text before voice despite overlapping pos 0,
        # numeric ID tie-break (9 before 10), same-named NULL-position categories by category ID,
        # and non-allowlisted 999 absent.
        expected_positioned = ["300", "9", "10", "201", "200", "202", "401", "402"]
        profile_ids, tool_ids = await _rendered_chat_channel_lists()
        self.assertEqual(profile_ids, expected_positioned)
        self.assertEqual(tool_ids, expected_positioned)
        self.assertNotIn("999", profile_ids)
        self.assertNotIn("999", tool_ids)

        # Clear positions on all allowlisted rows while leaving only non-allowlisted 999 with
        # channel position set (category_position NULL): both lists remain in Discord ordering
        # mode (uncategorized first, text before voice).
        self.conn.execute(
            "UPDATE guild_channels SET position = NULL, category_position = NULL "
            "WHERE guild_id = '7' AND channel_id != '999'"
        )
        expected_partial_discord_mode = ["300", "202", "401", "402", "10", "201", "9", "200"]
        profile_ids, tool_ids = await _rendered_chat_channel_lists()
        self.assertEqual(profile_ids, expected_partial_discord_mode)
        self.assertEqual(tool_ids, expected_partial_discord_mode)
        self.assertNotIn("999", profile_ids)
        self.assertNotIn("999", tool_ids)

        # Clear the last positioned row too: both lists revert to legacy alphabetical order
        # with same-named categories still grouped by category ID (401 before 402).
        self.conn.execute(
            "UPDATE guild_channels SET position = NULL, category_position = NULL "
            "WHERE guild_id = '7' AND channel_id = '999'"
        )
        expected_legacy = ["202", "401", "402", "200", "10", "201", "9", "300"]
        profile_ids, tool_ids = await _rendered_chat_channel_lists()
        self.assertEqual(profile_ids, expected_legacy)
        self.assertEqual(tool_ids, expected_legacy)

    async def test_concurrent_chat_and_chat_tools_same_revision_one_wins_one_409(self) -> None:
        self._seed_guild_and_channels((("10", "general"),))
        other_conn = connect_panel(self.config.db_path)
        try:
            other_app = create_app(self.config, other_conn)
            other_app.state.chat_provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())
            token2 = create_session(other_conn, "fixture-session-secret")
            csrf2 = csrf_token("fixture-session-secret", token2)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=other_app),
                base_url="http://test",
            ) as client2:
                client2.cookies.set(session_cookie_name("test", "fixture-session-secret"), token2)
                rev = str(load_chat_settings_row(self.conn).revision)
                chat_form = self.form(revision=rev, fallback_reply="concurrent-fallback")
                tools_form = {
                    "csrf_token": csrf2,
                    "revision": rev,
                    "guild_id": "7",
                    "tools_enabled": "on",
                    "tool_turn_timeout_s": "25",
                    "web_search_timeout_s": "4",
                    "tool_output_bytes": "2048",
                    "web_search_max_results": "4",
                    "web_search_requests_per_minute": "12",
                    "channel_tool:10:web_search": "on",
                }
                r1, r2 = await asyncio.gather(
                    self.client.post("/chat/model", data=chat_form),
                    client2.post("/chat/tools", data=tools_form),
                )
                statuses = sorted((r1.status_code, r2.status_code))
                self.assertEqual(statuses, [303, 409])
                row = load_chat_settings_row(self.conn)
                self.assertEqual(row.revision, int(rev) + 1)
                if r1.status_code == 303:
                    self.assertEqual(row.fallback_reply, "concurrent-fallback")
                    self.assertFalse(row.tools_enabled)
                    self.assertEqual(
                        self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0],
                        0,
                    )
                else:
                    self.assertEqual(row.fallback_reply, "zzz")
                    self.assertTrue(row.tools_enabled)
                    self.assertEqual(
                        self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0],
                        1,
                    )
        finally:
            other_conn.close()

    async def test_context_budget_guard_at_2048_tokens_on_both_save_paths(self) -> None:
        self._seed_guild_and_channels((("10", "general"),))

        # 1. With tools off, saving context_tokens=2048 via /chat/profiles succeeds.
        rev0 = load_chat_settings_row(self.conn).revision
        r_prof_ok = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev0),
                "default_character_id": "",
                "context_tokens": "2048",
                "context_messages": "0",
            },
        )
        self.assertEqual(r_prof_ok.status_code, 303, r_prof_ok.text)
        self.assertEqual(load_chat_settings_row(self.conn).context_tokens, 2048)

        # 2. Against 2,048 tokens, /chat/tools rejects enabling tools even at the 512-byte minimum.
        rev1 = load_chat_settings_row(self.conn).revision
        r_tools_reject = await self.client.post(
            "/chat/tools",
            data=self._tools_form(
                revision=str(rev1),
                tools_enabled="on",
                tool_output_bytes="512",
                **{"channel_tool:10:web_search": "on"},
            ),
        )
        self.assertEqual(r_tools_reject.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev1)
        self.assertFalse(load_chat_settings_row(self.conn).tools_enabled)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0], 0)

        # 3. Raise context to 4,096, enable tools with default 2,048-byte cap, then verify lowering
        # context_tokens back to 2,048 is rejected with 400 and no revision bump.
        r_raise = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev1),
                "default_character_id": "",
                "context_tokens": "4096",
                "context_messages": "0",
            },
        )
        self.assertEqual(r_raise.status_code, 303)
        r_enable = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="on", tool_output_bytes="2048"),
        )
        self.assertEqual(r_enable.status_code, 303)

        rev_on = load_chat_settings_row(self.conn).revision
        r_lower_reject = await self.client.post(
            "/chat/profiles",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev_on),
                "default_character_id": "",
                "context_tokens": "2048",
                "context_messages": "0",
            },
        )
        self.assertEqual(r_lower_reject.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn).revision, rev_on)
        self.assertEqual(load_chat_settings_row(self.conn).context_tokens, 4096)

        # 4. Turning tools off from a seeded 2,048-token + tools_enabled=1 state is ALWAYS allowed.
        self.conn.execute("UPDATE chat_settings SET context_tokens = 2048 WHERE id = 1")
        r_disable_ok = await self.client.post(
            "/chat/tools",
            data=self._tools_form(tools_enabled="off"),
        )
        self.assertEqual(r_disable_ok.status_code, 303)
        self.assertFalse(load_chat_settings_row(self.conn).tools_enabled)

    async def test_audit_failure_rolls_back_tools_transaction(self) -> None:
        self._seed_guild_and_channels((("10", "general"),))
        before = load_chat_settings_row(self.conn)
        self.conn.execute(
            "CREATE TRIGGER fail_tools_audit BEFORE INSERT ON audit_log "
            "WHEN NEW.action = 'chat.tools.update' "
            "BEGIN SELECT RAISE(ABORT, 'audit failure'); END;"
        )
        try:
            r = await self.client.post(
                "/chat/tools",
                data=self._tools_form(tools_enabled="on", **{"channel_tool:10:web_search": "on"}),
            )
            self.assertEqual(r.status_code, 503)
            self.assertEqual(load_chat_settings_row(self.conn), before)
            self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM channel_chat_tools").fetchone()[0], 0)
        finally:
            self.conn.execute("DROP TRIGGER IF EXISTS fail_tools_audit")


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatPrivacyPanel(_ChatPanelFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._enable_chat_feature()

    async def rendered_form(self):
        response = await self.client.get("/chat/privacy")
        self.assertEqual(response.status_code, 200)
        dom = _parse_chat_page(response.text)
        self.assertEqual(len(dom.settings_forms), 1)
        form = dom.settings_forms[0]
        self.assertEqual(form["attrs"].get("action"), "/chat/privacy")
        fields = form["fields"]
        for name in PRIVACY_FIELDS:
            radios = [field for field in fields if field["name"] == name]
            self.assertEqual([(radio["type"], radio["value"]) for radio in radios],
                             [("radio", "on"), ("radio", "off")])
            self.assertEqual(sum("checked" in radio for radio in radios), 1)
        return response.text, {
            field["name"]: field["value"]
            for field in fields if field["type"] == "hidden" or "checked" in field
        }

    async def test_missing_phone_package_disables_the_effective_badge(self):
        self.assertEqual((await self.save_provider()).status_code, 303)
        _phone_library.cache_clear()
        self.addCleanup(_phone_library.cache_clear)
        with patch.dict(sys.modules, {"phonenumbers": None}):
            html, form = await self.rendered_form()
        self.assertEqual(form["privacy_phone"], "on")
        self.assertIn('data-privacy-saved="privacy_phone">Saved: on</span>', html)
        self.assertIn(
            'class="badge badge-disabled" data-privacy-effective="privacy_phone">Effective: unavailable</span>',
            html,
        )
        self.assertIn('data-privacy-effective="privacy_street_address">Effective: replies</span>', html)

    async def test_radio_roundtrip_noop_and_audit(self):
        html, form = await self.rendered_form()
        dom = _parse_chat_page(html)
        self.assertEqual(
            [attrs.get("href") for _, attrs in dom.chat_nav_links],
            ["/chat/behavior", "/chat/model", "/chat/profiles", "/chat/tools", "/chat/privacy", "/characters"],
        )
        self.assertEqual([f["attrs"].get("action") for f in dom.settings_forms], ["/chat/privacy"])
        warning = html.index('id="privacy_host_location-warning"')
        self.assertLess(html.index('name="privacy_host_location" value="off"'), warning)
        self.assertLess(warning, html.index('data-privacy-saved="privacy_host_location"'))
        self.assertIn('aria-describedby="privacy_host_location-help privacy_host_location-warning"', html)
        self.assertIn("Search engines can still infer", html)
        self.assertIn("Effective: off", html)
        warning_text = (
            "We recommend keeping this guard on. Turning it off can expose private instructions "
            "or character configuration."
        )
        warning = html.index('class="help chat-privacy-warning" id="privacy_prompt_leakage-warning"')
        self.assertLess(html.index('name="privacy_prompt_leakage" value="off"'), warning)
        self.assertLess(warning, html.index('data-privacy-saved="privacy_prompt_leakage"'))
        self.assertRegex(
            html,
            r'<fieldset class="field" aria-describedby="privacy_prompt_leakage-help privacy_prompt_leakage-warning">\s*'
            r'<legend>Prompt leakage</legend>',
        )
        self.assertIn(warning_text, html)
        self.assertEqual(form["privacy_prompt_leakage"], "on")
        self.assertIn('data-privacy-saved="privacy_prompt_leakage">Saved: on', html)
        self.assertIn(
            'data-privacy-effective="privacy_prompt_leakage">Effective: off (generated replies disabled)',
            html,
        )

        before = load_chat_settings_row(self.conn)
        self.assertEqual(await self.save_status(form), 303)
        self.assertEqual(load_chat_settings_row(self.conn), before)
        self.assertEqual(self.privacy_audit(), [])
        changed = dict(
            form, privacy_host_location="off", privacy_email="off", privacy_prompt_leakage="off",
            privacy_phone="off", privacy_street_address="off",
        )
        self.assertEqual(await self.save_status(changed), 303)
        saved = load_chat_settings_row(self.conn)
        self.assertEqual(saved.revision, before.revision + 1)
        self.assertNotEqual(saved.updated_at, before.updated_at)
        self.assertFalse(saved.privacy.privacy_host_location)
        self.assertFalse(saved.privacy.privacy_email)
        self.assertFalse(saved.privacy.privacy_prompt_leakage)
        self.assertFalse(saved.privacy.privacy_phone)
        self.assertFalse(saved.privacy.privacy_street_address)
        audit, = self.privacy_audit()
        self.assertEqual((audit["actor"], audit["target"]), ("admin", "chat_settings"))
        self.assertEqual(json.loads(audit["change_json"]), {
            "revision": saved.revision,
            "changed_fields": {
                "privacy_host_location": {"before": True, "after": False},
                "privacy_email": {"before": True, "after": False},
                "privacy_prompt_leakage": {"before": True, "after": False},
                "privacy_phone": {"before": True, "after": False},
                "privacy_street_address": {"before": True, "after": False},
            },
        })

        saved_html, rendered = await self.rendered_form()
        self.assertIn("Search engines can still infer", saved_html)
        self.assertEqual(rendered["privacy_host_location"], "off")
        self.assertEqual(rendered["privacy_prompt_leakage"], "off")
        self.assertIn(warning_text, saved_html)
        self.assertIn('data-privacy-saved="privacy_prompt_leakage">Saved: off', saved_html)
        for name, label in (("privacy_phone", "Phone numbers"), ("privacy_street_address", "Street addresses")):
            with self.subTest(name=name):
                self.assertEqual(form[name], "on")
                self.assertEqual(rendered[name], "off")
                for page, state in ((html, "on"), (saved_html, "off")):
                    self.assertRegex(
                        page, rf'<fieldset class="field" aria-describedby="{name}-help">\s*<legend>{label}</legend>',
                    )
                    self.assertIn(f'id="{name}-help"', page)
                    self.assertNotIn(f'id="{name}-warning"', page)
                    self.assertIn(f'data-privacy-saved="{name}">Saved: {state}</span>', page)
                    self.assertIn(f'data-privacy-effective="{name}">Effective: off</span>', page)
        self.assertEqual(await self.save_status(rendered), 303)
        self.assertEqual(load_chat_settings_row(self.conn), saved)
        self.assertEqual(len(self.privacy_audit()), 1)
        self.provider.probe.assert_not_awaited()

    def privacy_audit(self):
        return self.conn.execute("SELECT * FROM audit_log WHERE action='chat.privacy.update'").fetchall()

    async def save_status(self, form):
        response = await self.client.post(
            "/chat/privacy", content=urlencode(form), headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if response.status_code == 303:
            self.assertEqual(response.headers["location"], "/chat/privacy?notice=chat-privacy-saved")
        return response.status_code

    async def test_auth_csrf_duplicate_unknown_missing_and_malformed(self):
        _, form = await self.rendered_form()
        before = load_chat_settings_row(self.conn)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test",
        ) as anon:
            response = await anon.post("/chat/privacy", data=form)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.headers["location"], "/login")
        self.assertEqual(await self.save_status(dict(form, csrf_token="invalid", privacy_phone="off")), 403)
        missing = dict(form)
        missing.pop("privacy_prompt_leakage")
        for candidate in (
            missing,
            dict(form, revision="-1"),
            dict(form, revision=str(2**63)),
            dict(form, revision=" 0"),
            dict(form, privacy_prompt_leakage="On"),
            {name: value for name, value in form.items() if name != "privacy_phone"},
            dict(form, privacy_street_address="On"),
            dict(form, extra="on"),
            [*form.items(), ("privacy_prompt_leakage", "off")],
            [*form.items(), ("privacy_street_address", "off")],
            [*form.items(), ("revision", form["revision"])],
            [*form.items(), ("csrf_token", self.csrf)],
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(await self.save_status(candidate), 400)
        self.assertEqual(load_chat_settings_row(self.conn), before)
        self.assertEqual(self.privacy_audit(), [])
        self.provider.probe.assert_not_awaited()

    async def test_concurrent_changed_saves_and_stale_noop_use_cas(self):
        _, form = await self.rendered_form()
        statuses = await asyncio.gather(
            self.save_status(dict(form, privacy_phone="off")),
            self.save_status(dict(form, privacy_street_address="off")),
        )
        self.assertEqual(sorted(statuses), [303, 409])
        _, rendered = await self.rendered_form()
        self.assertEqual(await self.save_status(dict(rendered, revision=form["revision"])), 409)
        self.assertEqual(len(self.privacy_audit()), 1)
        self.provider.probe.assert_not_awaited()



class TestSearxngComposeFilesStatic(unittest.TestCase):
    def test_compose_dockerfile_settings_and_env_example_invariants(self) -> None:
        root = Path(__file__).resolve().parent.parent
        compose_text = (root / "docker-compose.yml").read_text(encoding="utf-8")
        dockerfile_text = (root / "docker/searxng/Dockerfile").read_text(encoding="utf-8")
        settings_text = (root / "docker/searxng/settings.yml").read_text(encoding="utf-8")
        entrypoint_text = (root / "docker/searxng/entrypoint.sh").read_text(encoding="utf-8")
        env_example = (root / "stack.env.example").read_text(encoding="utf-8")

        self.assertIn("AIBOT_SEARXNG_ORIGIN: ${AIBOT_SEARXNG_ORIGIN:-http://searxng:8080}", compose_text)
        searxng_service = re.search(r"(?ms)^  searxng:\n.*?(?=^ {0,2}[^\s#]|\Z)", compose_text)
        self.assertIsNotNone(searxng_service)
        self.assertNotRegex(searxng_service.group(), r"(?m)^    [\"']?ports[\"']?[ \t]*:")
        panel_service = re.search(r"(?ms)^  panel:\n.*?(?=^ {0,2}[^\s#]|\Z)", compose_text)
        self.assertIsNotNone(panel_service)
        assert panel_service is not None
        panel_block = panel_service.group()
        self.assertRegex(
            panel_block,
            r'(?m)^    ports:\n      - "\$\{AIBOT_PANEL_ADDRESS:-127\.0\.0\.1\}:\$\{AIBOT_PANEL_PORT:-8080\}:8080"$',
        )
        self.assertRegex(
            panel_block,
            r"(?m)^      AIBOT_PANEL_ADDRESS: \$\{AIBOT_PANEL_ADDRESS:-127\.0\.0\.1\}$",
        )
        self.assertRegex(
            panel_block,
            r'(?m)^      AIBOT_PANEL_LISTEN_HOST: "0\.0\.0\.0"$',
        )
        self.assertIn("driver: bridge", compose_text)
        self.assertNotIn("internal: true", compose_text)
        self.assertIn("start_period: 20s", compose_text)
        self.assertIn("driver: local", compose_text)
        self.assertIn('max-size: "5m"', compose_text)
        self.assertIn('max-file: "2"', compose_text)

        self.assertIn("@sha256:", dockerfile_text)
        self.assertIn('SEARXNG_SETTINGS_PATH="/opt/aibot-searxng/settings.yml"', dockerfile_text)
        self.assertIn('GRANIAN_HOST="0.0.0.0"', dockerfile_text)
        self.assertIn('GRANIAN_LOG_ACCESS_ENABLED="false"', dockerfile_text)
        self.assertIn("secrets.token_hex", entrypoint_text)
        self.assertIn("exec /usr/local/searxng/entrypoint.sh", entrypoint_text)

        self.assertIn("use_default_settings: true", settings_text)
        self.assertIn("default_lang: auto", settings_text)
        self.assertIn("safe_search: 1", settings_text)
        self.assertIn("- json", settings_text)
        self.assertIn("limiter: false", settings_text)
        self.assertIn("public_instance: false", settings_text)
        self.assertIn("image_proxy: false", settings_text)
        self.assertIn("debug: false", settings_text)
        self.assertIn("request_timeout: 2.0", settings_text)
        self.assertIn("max_request_timeout: 2.5", settings_text)

        self.assertNotRegex(env_example, r"(?m)^[ \t]*(?:export[ \t]+)?AIBOT_SEARXNG_\w+[ \t]*=")


if __name__ == "__main__":
    unittest.main()
