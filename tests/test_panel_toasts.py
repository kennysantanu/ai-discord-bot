"""Automated checks cover the notice table, form redirects, and rendered toasts.

The lead runs manual browser checks for dismissal at four seconds, URL stripping,
and toggle toasts.
On mobile, follow a character validation summary link with a persistent toast
visible, resize the viewport, then dismiss the toast and check the scroll padding.
Fill the queue behind three persistent toasts. Check that overflow drops a queued
success or info first. With only persistent toasts queued, an incoming success
is dropped and an incoming persistent toast replaces the oldest queued toast.
At 390px, block only /static/app.js and load a features page with a server
warning. Check that primary navigation links work and the warning stays in flow.
With app.js enabled, check that the server notice skips its entry animation and
the next toast animates. Fail a dashboard poll, then fail a manual refresh and
check that the toast live region announces the refresh error once.
"""

from __future__ import annotations

import re
import unittest

from aibot.core.chat_settings import (
    CHAT_BEHAVIOR_TOGGLES,
    PRIVACY_FIELDS,
    load_chat_settings_row,
)
from aibot.panel.app import NOTICE_SEVERITIES, NOTICES
from tests import test_panel


class TestNoticeTable(unittest.TestCase):
    def test_every_notice_has_a_valid_severity_and_path_prefix(self) -> None:
        for key, (severity, text, path_prefix) in NOTICES.items():
            with self.subTest(key=key):
                self.assertIn(severity, NOTICE_SEVERITIES)
                self.assertTrue(text.strip())
                self.assertRegex(path_prefix, r"\A/(?:[^/?#\s]+(?:/[^/?#\s]+)*/?)?\Z")


class TestToastRendering(unittest.TestCase):
    setUp = test_panel.TestPanelApp.setUp
    tearDown = test_panel.TestPanelApp.tearDown
    _login = test_panel.TestPanelApp._login
    _seed_guild_and_channels = test_panel.TestPanelApp._seed_guild_and_channels

    def assert_redirect_toast(self, route, data, destination, key, severity="success"):
        response = self.client.post(route, data=data, follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], f"{destination}?notice={key}")
        page = self.client.get(response.headers["location"], follow_redirects=False)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', page.text), [severity])
        return page

    def test_chat_saves_render_one_success_toast_each(self) -> None:
        csrf = self._login()
        for route, key, message, form in (
            ("/chat/model", "chat-saved", "Chat settings saved", {"fallback_reply": "Offline reply."}),
            ("/chat/behavior", "chat-behavior-saved", "Reply behavior saved", {
                "ack_emoji": "👍",
                **dict.fromkeys(CHAT_BEHAVIOR_TOGGLES, "off"),
            }),
            ("/chat/privacy", "chat-privacy-saved", "Privacy filters saved", dict.fromkeys(PRIVACY_FIELDS, "on")),
            ("/chat/profiles", "chat-profiles-saved", "Chat profiles saved", {
                "default_character_id": "builtin", "context_tokens": "8192", "context_messages": "0",
            }),
            ("/chat/tools", "chat-tools-saved", "Tool settings saved", {
                "tool_turn_timeout_s": "30", "web_search_timeout_s": "4", "tool_output_bytes": "2048",
                "web_search_max_results": "4", "web_search_requests_per_minute": "12",
            }),
        ):
            with self.subTest(route=route, notice=key):
                revision = str(load_chat_settings_row(self.conn).revision)
                page = self.assert_redirect_toast(
                    route, dict(form, csrf_token=csrf, revision=revision), route, key,
                )
                self.assertIn(f'class="toast-text">{message}</span>', page.text)

    def test_channel_forms_render_success_and_pending_feature_form_renders_info(self) -> None:
        self._seed_guild_and_channels()
        csrf = self._login()
        channel_form = {"csrf_token": csrf, "channel_id": "1001"}
        self.assert_redirect_toast("/channels/allow", channel_form, "/channels", "channel-allowed")
        self.assert_redirect_toast("/channels/remove", channel_form, "/channels", "channel-removed")
        page = self.assert_redirect_toast(
            "/features/deadlock", {"csrf_token": csrf, "desired": "1"}, "/features", "feature-pending", "info",
        )
        self.assertIn('class="toast-text">Feature change pending.</span>', page.text)

    def test_login_renders_one_info_toast_on_dashboard(self) -> None:
        page = self.assert_redirect_toast(
            "/login", {"password": self.password}, "/", "signed-in", "info",
        )
        self.assertIn('class="toast-text">Signed in.</span>', page.text)
        self.assertNotIn("data-toast", self.client.get("/features?notice=signed-in").text)

    def test_logout_renders_one_info_toast_above_login_card(self) -> None:
        csrf = self._login()
        page = self.assert_redirect_toast(
            "/logout", {"csrf_token": csrf}, "/login", "signed-out", "info",
        )
        self.assertLess(page.text.index('id="toast-host"'), page.text.index('class="card auth-card"'))
        self.assertIn('class="toast-text">Signed out.</span>', page.text)

    def test_no_notice_renders_host_without_toast(self) -> None:
        self._login()
        page = self.client.get("/persona")
        self.assertIn('id="toast-host"', page.text)
        self.assertIn('id="toast-live"', page.text)
        self.assertNotIn("data-toast", page.text)

    def test_notice_for_another_page_is_ignored(self) -> None:
        self._login()
        page = self.client.get("/persona?notice=feature-updated")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("data-toast", page.text)

    def test_missing_character_suppresses_saved_notice(self) -> None:
        self._login()
        page = self.client.get("/characters/0?notice=character-saved")
        self.assertEqual(page.status_code, 404)
        self.assertIn('data-severity="error" data-text="Character card not found."', page.text)
        self.assertNotIn("Character card saved.", page.text)

    def test_notice_requires_the_right_destination(self) -> None:
        self._login()
        for path in (
            "/characters/new?notice=character-saved",
            "/chat/model?notice=chat-verify-failed",
            "/chat/model?notice=chat-disabled",
            "/chat/behavior?notice=chat-disabled",
            "/chat/behavior?notice=chat-saved",
            "/chat/model?notice=chat-behavior-saved",
            "/chat/profiles?notice=chat-tools-saved",
            "/chat/tools?notice=chat-profiles-saved",
            "/chat/privacy?notice=chat-saved",
            "/features?notice=setup-complete",
        ):
            with self.subTest(path=path):
                page = self.client.get(path)
                self.assertEqual(page.status_code, 200)
                self.assertNotIn("data-toast", page.text)

    def test_unknown_or_hostile_key_renders_nothing(self) -> None:
        self._login()
        for raw in ("<script>alert(1)</script>", "saved", "unknown", "", "persona-saved%00"):
            with self.subTest(notice=raw):
                page = self.client.get("/persona", params={"notice": raw})
                self.assertEqual(page.status_code, 200)
                self.assertNotIn("data-toast", page.text)
                self.assertNotIn("<script>alert(1)</script>", page.text)
                self.assertNotIn("alert-success", page.text)

    def assert_error_toast(self, page, message="Fix the highlighted fields and try again."):
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', page.text), ["error"])
        self.assertIn(f'<template data-toast data-severity="error" data-text="{message}">', page.text)

    def test_settings_field_error_keeps_inline_alert_and_adds_one_toast(self) -> None:
        csrf = self._login()
        resp = self.client.post(
            "/settings/password?notice=session-revoked-other",
            data={
                "csrf_token": csrf,
                "current_password": "not-the-password",
                "new_password": "another-long-password-1",
                "confirm": "another-long-password-1",
            },
            follow_redirects=False,
        )
        self.assertGreaterEqual(resp.status_code, 400)
        message = "Current password is incorrect."
        self.assertIn(f'role="alert">{message}</p>', resp.text)
        self.assert_error_toast(resp)
        self.assertNotIn("Session revoked.", resp.text)

    def test_persona_field_errors_keep_inline_alerts_and_add_one_toast(self) -> None:
        csrf = self._login()
        page = self.client.post("/persona", data={"csrf_token": csrf, "name": "", "system_prompt": ""})
        self.assertEqual(page.status_code, 400)
        self.assertIn('id="name-error" class="field-error" role="alert">Name is required.', page.text)
        self.assertIn('id="system_prompt-error" class="field-error" role="alert">System prompt is required.', page.text)
        self.assert_error_toast(page)

    def test_chat_behavior_field_errors_keep_inline_alerts_and_add_one_toast(self) -> None:
        csrf = self._login()
        page = self.client.post("/chat/behavior", data={"csrf_token": csrf})
        self.assertEqual(page.status_code, 400)
        self.assertIn("<title>Discord behavior | Bot Admin</title>", page.text)
        self.assertIn('action="/chat/behavior"', page.text)
        self.assertIn('id="ack_emoji-error" class="help" role="alert">Enter one acknowledgement emoji.', page.text)
        self.assertIn('id="reply_trigger_enabled-error" class="help" role="alert">Choose On or Off.', page.text)
        self.assert_error_toast(page)

        page = self.client.post("/chat/behavior", data={
            "csrf_token": csrf,
            "revision": str(load_chat_settings_row(self.conn).revision),
            "ack_emoji": "invalid",
            **dict.fromkeys(CHAT_BEHAVIOR_TOGGLES, "off"),
        })
        self.assertEqual(page.status_code, 400)
        self.assertIn("<title>Discord behavior | Bot Admin</title>", page.text)
        self.assertIn('action="/chat/behavior"', page.text)
        self.assertIn('id="ack_emoji-error" class="help" role="alert">', page.text)
        self.assert_error_toast(page)

    def test_character_editor_errors_keep_inline_alerts_and_add_one_toast(self) -> None:
        csrf = self._login()
        draft = {
            "csrf_token": csrf,
            "revision": str(load_chat_settings_row(self.conn).revision),
            "name": "Test character",
            **dict.fromkeys(("description", "personality", "scenario", "system_prompt",
                             "post_history_instructions", "examples"), ""),
        }
        created = self.client.post("/characters/new", data=draft, follow_redirects=False)
        self.assertEqual(created.status_code, 303)
        editor = created.headers["location"].split("?")[0]
        page = self.client.get(editor, params={"notice": "character-deleted"})
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("data-toast", page.text)
        for path in ("/characters/new", editor):
            with self.subTest(path=path):
                current_draft = dict(draft, revision=str(load_chat_settings_row(self.conn).revision))
                invalid = self.client.post(path, data=dict(current_draft, name=""))
                self.assertEqual(invalid.status_code, 422)
                self.assertIn("data-error-summary", invalid.text)
                self.assertIn('id="character-name-error" class="field-error" role="alert">', invalid.text)
                self.assert_error_toast(invalid)

                stale = self.client.post(path, data=draft)
                self.assertEqual(stale.status_code, 409)
                message = "This character card or chat settings changed while you were editing."
                self.assertRegex(
                    stale.text,
                    rf'role="alert" data-stale-conflict>\s*<p>\s*<strong>{re.escape(message)}</strong>',
                )
                self.assert_error_toast(stale, message)
