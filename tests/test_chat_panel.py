"""Authenticated chat settings tests with isolated databases and fake providers."""

import asyncio
from dataclasses import replace
import json
import shutil
import sqlite3
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

try:
    from cryptography.fernet import Fernet
    import httpx
    from aibot.bot.chat import FAILURE_REPLY, MentionChat
    from aibot.core.chat_provider import ChatProvider, ChatProviderError, PROBE_PROMPT, SYSTEM_INSTRUCTION
    from aibot.panel.app import connect_panel, create_app

    HAS_PANEL_DEPS = True
except ModuleNotFoundError:
    HAS_PANEL_DEPS = False

from aibot.core.chat_settings import (
    ChatSettingsUpdate, KeyAction, load_chat_settings_row, load_runtime_chat_settings,
    update_chat_settings,
)
from aibot.core.config import Config, Secret
from aibot.core.migrate import default_migrations_dir, migrate
from aibot.panel.auth import create_credential, create_session, csrf_token, session_cookie_name


@unittest.skipUnless(HAS_PANEL_DEPS, "chat panel dependencies are not installed")
class TestChatPanel(unittest.IsolatedAsyncioTestCase):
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
        self.client.cookies.set(session_cookie_name("test"), token)

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.app.state.chat_provider.close()
        self.conn.close()
        self.tmp.cleanup()

    def form(self, **changes):
        row = load_chat_settings_row(self.conn)
        data = dict(csrf_token=self.csrf, revision=str(row.revision), fallback_reply=row.fallback_reply,
                    base_url=row.base_url or "", model=row.model or "", api_key="")
        if row.enabled:
            data["enabled"] = "on"
        data.update(changes)
        return data

    async def save_provider(self, **changes):
        return await self.client.post("/chat", data=self.form(
            base_url="HTTPS://PROVIDER.EXAMPLE:443/v1/", model="fixture-model", enabled="on", **changes))

    async def test_auth_csrf_no_store_and_get_no_probe(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test") as anon:
            for method in (anon.get, anon.post):
                r = await method("/chat")
                self.assertEqual(r.status_code, 303)
                self.assertEqual(r.headers["cache-control"], "no-store")
        before = load_chat_settings_row(self.conn)
        r = await self.client.post("/chat", data={"revision": "0", "api_key": "DO_NOT_ECHO"})
        self.assertEqual(r.status_code, 403)
        self.assertNotIn("DO_NOT_ECHO", r.text)
        self.assertEqual(load_chat_settings_row(self.conn), before)
        page = await self.client.get("/chat?api_key=DO_NOT_ECHO")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertIn('name="api_key" type="password"', page.text)
        self.assertNotIn("DO_NOT_ECHO", page.text)
        self.provider.probe.assert_not_awaited()

    async def test_encrypted_write_only_persistence_redacted_page_and_audit(self):
        secret = "fixture-only-provider-secret"
        r = await self.save_provider(api_key=secret)
        self.assertEqual(r.status_code, 303, r.text)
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
        page = await self.client.get("/chat")
        self.assertIn("configured", page.text)
        self.assertNotIn(secret, page.text)
        self.assertNotIn(row.api_key_ciphertext, page.text)

    async def test_failed_probe_keeps_live_settings_and_redacts_candidate_and_error(self):
        await self.save_provider()
        before = load_chat_settings_row(self.conn)
        async def failed(*_):
            raise ChatProviderError("upstream_status")
        self.provider.probe.side_effect = failed
        r = await self.client.post("/chat", data=self.form(model="new-model", api_key="PRIVATE_CANDIDATE"))
        self.assertEqual(r.status_code, 400)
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
                client.cookies.set(session_cookie_name("test"), token)
                form = dict(csrf_token=csrf_token("fixture-session-secret", token),
                            revision="0", fallback_reply="zzz", api_key="PRIVATE_CANDIDATE")
                for method, kwargs in ((client.get, {}), (client.post, {"data": form})):
                    with self.subTest(method=method.__name__):
                        response = await method("/chat", **kwargs)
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
                    response = await self.client.post("/chat", data=self.form(**changes))
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.text, "Chat settings unavailable.")
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(load_chat_settings_row(self.conn), before)

    async def test_missing_chat_row_error_redraw_returns_generic_503(self):
        form = self.form()
        self.conn.execute("DELETE FROM chat_settings")
        response = await self.client.post("/chat", data=form)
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
            for changes in ({"fallback_reply": "busy edit"}, {"action": "disable"}):
                with self.subTest(changes=changes):
                    form = self.form(**changes)
                    entered = asyncio.Event()

                    def trace(statement):
                        if statement == "BEGIN IMMEDIATE":
                            loop.call_soon_threadsafe(entered.set)

                    other.execute("BEGIN IMMEDIATE")
                    self.conn.set_trace_callback(trace)
                    pending = asyncio.create_task(self.client.post("/chat", data=form))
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
                    request = self.client.get("/chat") if form is None else self.client.post("/chat", data=form)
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
            r = await self.client.post("/chat", data=self.form(**changes))
            self.assertEqual(r.status_code, status, r.text)
            self.assertEqual(load_chat_settings_row(self.conn), before)
        self.provider.probe.assert_not_awaited()

    async def test_origin_change_requires_replace_or_clear_never_sends_retained_key(self):
        await self.save_provider(api_key="old-fixture-key")
        self.provider.probe.reset_mock()
        r = await self.client.post("/chat", data=self.form(base_url="https://other.example/v1"))
        self.assertEqual(r.status_code, 400)
        self.provider.probe.assert_not_awaited()
        same_origin = await self.client.post("/chat", data=self.form(base_url="https://provider.example/v2"))
        self.assertEqual(same_origin.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v2", "fixture-model", Secret("old-fixture-key"))
        self.provider.probe.reset_mock()
        switched = await self.client.post("/chat", data=self.form(base_url="https://other.example/v1", clear_key="on"))
        self.assertEqual(switched.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://other.example/v1", "fixture-model", None)
        self.assertIsNone(load_chat_settings_row(self.conn).api_key_ciphertext)

    async def test_off_and_fallback_edits_work_without_secret_or_healthy_provider(self):
        await self.save_provider(api_key="fixture-key")
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")
        page = await self.client.get("/chat")
        self.assertIn("unreadable", page.text)
        edited = await self.client.post("/chat", data=self.form(fallback_reply="offline reply"))
        self.assertEqual(edited.status_code, 303)
        disabled = await self.client.post("/chat", data=self.form(action="disable", model="ignored"))
        self.assertEqual(disabled.status_code, 303)
        self.assertFalse(load_chat_settings_row(self.conn).enabled)
        self.provider.probe.assert_not_awaited()
        enabled = await self.client.post("/chat", data=self.form(enabled="on"))
        self.assertEqual(enabled.status_code, 400)
        changed = await self.client.post("/chat", data=self.form(model="new-model"))
        self.assertEqual(changed.status_code, 400)
        self.provider.probe.assert_not_awaited()
        self.provider.probe.side_effect = None
        cleared = await self.client.post("/chat", data=self.form(clear_key="on", enabled="on"))
        self.assertEqual(cleared.status_code, 303)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", None)

    async def test_unreadable_ciphertext_can_be_replaced(self):
        await self.save_provider(api_key="old-key")
        self.key_file.write_bytes(Fernet.generate_key())
        r = await self.client.post("/chat", data=self.form(api_key="replacement-fixture"))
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
                page = await self.client.get("/chat")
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
        r = await self.client.post("/chat", data=self.form(enabled="", model="changed-model"))
        self.assertEqual(r.status_code, 303)
        self.assertFalse(load_chat_settings_row(self.conn).enabled)
        self.provider.probe.assert_not_awaited()

    async def test_disable_with_unreadable_key_and_same_origin_provider_edit(self):
        await self.save_provider(api_key="fixture-key")
        stored = load_chat_settings_row(self.conn).api_key_ciphertext
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("deadline")
        response = await self.client.post("/chat", data=self.form(
            enabled="", base_url="https://provider.example/v2", model="changed-model"))
        self.assertEqual(response.status_code, 303)
        row = load_chat_settings_row(self.conn)
        self.assertFalse(row.enabled)
        self.assertEqual(row.base_url, "https://provider.example/v2")
        self.assertEqual(row.model, "changed-model")
        self.assertEqual(row.api_key_ciphertext, stored)
        self.provider.probe.assert_not_awaited()
        response = await self.client.post("/chat", data=self.form(model="another-model"))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(load_chat_settings_row(self.conn), row)
        self.provider.probe.assert_not_awaited()

    async def test_tampered_row_origin_never_probed_with_old_key(self):
        await self.save_provider(api_key="old-key")
        self.conn.execute("UPDATE chat_settings SET base_url='https://other.example/v1'")
        self.provider.probe.reset_mock()
        page = await self.client.get("/chat")
        self.assertIn("unreadable", page.text)
        r = await self.client.post("/chat", data=self.form(model="new-model"))
        self.assertEqual(r.status_code, 400)
        self.provider.probe.assert_not_awaited()

    async def test_malformed_tampered_origin_shows_unreadable_and_can_disable_or_clear(self):
        await self.save_provider(api_key="fixture-key")
        self.conn.execute("UPDATE chat_settings SET base_url='https://[broken'")
        self.provider.probe.reset_mock()
        page = await self.client.get("/chat")
        self.assertEqual(page.status_code, 200)
        self.assertIn("unreadable", page.text)
        disabled = await self.client.post("/chat", data=self.form(action="disable"))
        self.assertEqual(disabled.status_code, 303)
        cleared = await self.client.post("/chat", data=self.form(base_url="", model="", clear_key="on"))
        self.assertEqual(cleared.status_code, 303)
        self.assertIsNone(load_chat_settings_row(self.conn).api_key_ciphertext)
        self.provider.probe.assert_not_awaited()

    async def test_off_clear_with_complete_provider_probes_keyless_and_failure_preserves_key(self):
        await self.save_provider(api_key="fixture-key")
        disabled = await self.client.post("/chat", data=self.form(action="disable"))
        self.assertEqual(disabled.status_code, 303)
        before = load_chat_settings_row(self.conn)
        self.key_file.unlink()
        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = ChatProviderError("upstream_status")

        response = await self.client.post("/chat", data=self.form(clear_key="on"))

        self.assertEqual(response.status_code, 400)
        self.provider.probe.assert_awaited_once_with("https://provider.example/v1", "fixture-model", None)
        self.assertEqual(load_chat_settings_row(self.conn), before)

        self.provider.probe.reset_mock()
        self.provider.probe.side_effect = None
        response = await self.client.post("/chat", data=self.form(clear_key="on"))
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
        disabled = await self.client.post("/chat", data=self.form(action="disable"))
        self.assertEqual(disabled.status_code, 303)
        before = load_chat_settings_row(self.conn)

        response = await self.client.post("/chat", data=self.form(
            enabled="", base_url="", model="", clear_key="on"))

        self.assertEqual(response.status_code, 303)
        self.provider.probe.assert_not_awaited()
        after = load_chat_settings_row(self.conn)
        self.assertFalse(after.enabled)
        self.assertIsNone(after.api_key_ciphertext)
        self.assertIsNone(after.base_url)
        self.assertIsNone(after.model)
        self.assertEqual(after.revision, before.revision + 1)
        self.assertEqual(after.fallback_reply, before.fallback_reply)
        self.assertIn("none", (await self.client.get("/chat")).text)

    async def test_isolated_panel_and_bot_share_transport_with_fake_upstream_counter(self):
        from aibot.bot.client import AIBot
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
        self.conn.execute("INSERT INTO channel_allowlist VALUES ('7','10','now','test')")
        bot = AIBot(self.config, self.conn, manifests=())
        bot._connection.user = SimpleNamespace(id=99)
        try:
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_upstream):
                off = message("<@99>")
                await bot.on_message(off)
                off.reply.assert_awaited_once()
                self.assertEqual(calls, [])
                saved = await self.save_provider(api_key="fixture-only-key")
                self.assertEqual(saved.status_code, 303)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["json"]["messages"][1]["content"], PROBE_PROMPT)
                msg = message("<@99> current question <@123> <#456> <@&789>", user=2, channel=11, parent=10)
                await bot.on_message(msg)
                self.assertEqual(len(calls), 2)
                msg.reply.assert_awaited_once()
                self.assertEqual(msg.reply.call_args.args, ("@everyone <@1> fixture reply",))
                self.assertEqual(msg.reply.call_args.kwargs["allowed_mentions"].to_dict(), {"parse": []})
                self.assertFalse(msg.reply.call_args.kwargs["mention_author"])
                self.assertEqual(calls[1][0], "https://provider.example/v1/chat/completions")
                self.assertEqual(calls[1][1]["json"]["messages"], [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": "current question <@123> <#456> <@&789>"},
                ])
                self.assertEqual(calls[1][1]["headers"]["Authorization"], "Bearer fixture-only-key")
                await bot.on_message(message(user=2, channel=12, parent=10))
                self.assertEqual(len(calls), 2)
        finally:
            await bot.close()


if __name__ == "__main__":
    unittest.main()
