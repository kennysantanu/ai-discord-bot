"""Authenticated character card panel tests."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from urllib.parse import urlencode
import zlib

try:
    import httpx
    from aibot.panel.app import MAX_BODY_BYTES, connect_panel, create_app

    HAS_PANEL_DEPS = True
except ModuleNotFoundError:
    HAS_PANEL_DEPS = False

from aibot.core.character_cards import (
    BUILTIN_DEFAULT_CATALOG_KEY,
    MAX_TEXT_FIELD_BYTES,
    MAX_UPLOAD_BYTES,
    PNG_SIGNATURE,
    get_character_card,
    get_character_card_by_catalog_key,
    import_character_card,
    is_upload_import_hash,
    list_character_cards,
    serialize_examples_for_editor,
)
from aibot.core.chat_settings import load_chat_settings_row
from aibot.core.config import Config, Secret
from aibot.core.db import transaction
from aibot.core.migrate import migrate
from aibot.core.registry import MANIFESTS, seed_features
from aibot.panel.auth import (
    PANEL_ACTOR,
    create_credential,
    create_session,
    csrf_token,
    session_cookie_name,
)


def _png_chunk(chunk_type: bytes, data: bytes, *, crc_override: int | None = None) -> bytes:
    crc = (zlib.crc32(chunk_type + data) & 0xFFFFFFFF) if crc_override is None else crc_override
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _text_chunk(keyword: str, payload: bytes, *, crc_override: int | None = None) -> bytes:
    return _png_chunk(
        b"tEXt",
        keyword.encode("latin-1") + b"\x00" + payload,
        crc_override=crc_override,
    )


def _card_png(keyword: str, card_obj: dict[str, object]) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    encoded = base64.b64encode(json.dumps(card_obj, ensure_ascii=False).encode("utf-8"))
    return b"".join(
        [
            PNG_SIGNATURE,
            _png_chunk(b"IHDR", ihdr),
            _text_chunk(keyword, encoded),
            _png_chunk(b"IEND", b""),
        ]
    )


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _v1_card(**overrides: object) -> dict[str, object]:
    card: dict[str, object] = {
        "name": "Starlight Navigator",
        "description": "An orbital cartographer tracking deep-space currents.",
        "personality": "Calm, analytical, concise.",
        "scenario": "Aboard a quiet relay station.",
        "first_mes": "Charts are ready, {{user}}.",
        "mes_example": "<START>\n{{user}}: Plot a route.\n{{char}}: Heading 042 mark 7.",
    }
    card.update(overrides)
    return card


def _v2_card(data_overrides: dict[str, object] | None = None) -> dict[str, object]:
    data: dict[str, object] = {
        "name": "Brass Librarian",
        "description": "Keeper of an underground clockwork archive.",
        "personality": "Dry wit, methodical.",
        "scenario": "Dusty reading room beneath the bell tower.",
        "first_mes": "Mind the gears, {{user}}.",
        "mes_example": "<START>\n{{user}}: Any maps?\n{{char}}: Shelf four, drawer two.",
        "system_prompt": "Stay concise and grounded.",
        "post_history_instructions": "Remain in character as {{char}}.",
        "alternate_greetings": ["The brass lamps flicker on."],
        "creator": "Archive Guild",
        "character_version": "2.0",
        "creator_notes": "Synthetic fixture card.",
        "tags": ["archive", "clockwork"],
        "character_book": {
            "entries": [
                {
                    "keys": ["vault", "archive"],
                    "secondary_keys": ["key"],
                    "content": "The inner vault opens only at midnight.",
                    "enabled": True,
                    "constant": False,
                    "selective": True,
                    "insertion_order": 10,
                    "position": "after_char",
                    "extensions": {
                        "selectiveLogic": 0,
                        "scan_depth": 3,
                    },
                }
            ]
        },
        "extensions": {},
    }
    if data_overrides:
        data.update(data_overrides)
    return {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": data,
    }


def _v3_card(
    data_overrides: dict[str, object] | None = None,
    *,
    spec_version: str = "3.0",
) -> dict[str, object]:
    card = _v2_card(data_overrides)
    card["spec"] = "chara_card_v3"
    card["spec_version"] = spec_version
    return card


class _DomInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nav_links: list[tuple[str, dict[str, str]]] = []
        self.table_wraps: list[dict[str, str]] = []
        self.td_labels: list[str | None] = []
        self.tables_outside_wrap = 0
        self.inline_script_count = 0
        self.forms: list[dict[str, object]] = []
        self.confirm_disclosures: list[dict[str, object]] = []
        self.error_alerts: list[str] = []
        self.error_toasts: list[str] = []
        self._div_stack: list[set[str]] = []
        self._wrap_depth = 0
        self._capture_nav: list[object] | None = None
        self._details_stack: list[dict[str, object] | None] = []
        self._active_summary: dict[str, object] | None = None
        self._active_form: dict[str, object] | None = None
        self._active_button: dict[str, object] | None = None
        self._active_error_alert: list[str] | None = None

    def _active_confirm_disclosure(self) -> dict[str, object] | None:
        for item in reversed(self._details_stack):
            if item is not None:
                return item
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if tag == "div":
            markers: set[str] = set()
            if "table-wrap" in classes:
                self._wrap_depth += 1
                self.table_wraps.append(attr_map)
                markers.add("table-wrap")
            if "alert" in classes and "alert-error" in classes:
                self._active_error_alert = []
                markers.add("alert-error")
            self._div_stack.append(markers)
        elif tag == "template" and "data-toast" in attr_map and attr_map.get("data-severity") == "error":
            self.error_toasts.append(attr_map["data-text"])
        elif tag == "table" and self._wrap_depth == 0:
            self.tables_outside_wrap += 1
        elif tag == "td":
            self.td_labels.append(dict(attrs).get("data-label"))
        elif tag == "script" and "src" not in dict(attrs):
            self.inline_script_count += 1
        elif tag == "a" and "nav-link" in classes:
            self._capture_nav = ["", attr_map]
        elif tag == "details":
            if "confirm-disclosure" in classes:
                disclosure: dict[str, object] = {
                    "attrs": attr_map,
                    "summaries": [],
                    "form_actions": [],
                }
                self.confirm_disclosures.append(disclosure)
                self._details_stack.append(disclosure)
            else:
                self._details_stack.append(None)
        elif tag == "summary":
            disclosure = self._active_confirm_disclosure()
            if disclosure is not None:
                summary_entry: dict[str, object] = {"attrs": attr_map, "text": ""}
                summaries = disclosure["summaries"]
                assert isinstance(summaries, list)
                summaries.append(summary_entry)
                self._active_summary = summary_entry
        elif tag == "form":
            disclosure = self._active_confirm_disclosure()
            form_entry: dict[str, object] = {
                "attrs": attr_map,
                "inputs": [],
                "buttons": [],
                "inside_confirm_disclosure": disclosure is not None,
            }
            self.forms.append(form_entry)
            self._active_form = form_entry
            if disclosure is not None:
                form_actions = disclosure["form_actions"]
                assert isinstance(form_actions, list)
                form_actions.append(attr_map.get("action", ""))
        elif tag == "input" and self._active_form is not None:
            inputs = self._active_form["inputs"]
            assert isinstance(inputs, list)
            inputs.append(attr_map)
        elif tag == "button" and self._active_form is not None:
            btn_entry: dict[str, object] = {"attrs": attr_map, "text": ""}
            buttons = self._active_form["buttons"]
            assert isinstance(buttons, list)
            buttons.append(btn_entry)
            self._active_button = btn_entry

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self._div_stack:
            markers = self._div_stack.pop()
            if "table-wrap" in markers and self._wrap_depth > 0:
                self._wrap_depth -= 1
            if "alert-error" in markers and self._active_error_alert is not None:
                self.error_alerts.append("".join(self._active_error_alert).strip())
                self._active_error_alert = None
        elif tag == "a" and self._capture_nav is not None:
            text = " ".join(str(self._capture_nav[0]).split())
            self.nav_links.append((text, self._capture_nav[1]))  # type: ignore[arg-type]
            self._capture_nav = None
        elif tag == "details" and self._details_stack:
            self._details_stack.pop()
        elif tag == "summary" and self._active_summary is not None:
            self._active_summary["text"] = " ".join(str(self._active_summary["text"]).split())
            self._active_summary = None
        elif tag == "button" and self._active_button is not None:
            self._active_button["text"] = " ".join(str(self._active_button["text"]).split())
            self._active_button = None
        elif tag == "form":
            self._active_form = None

    def handle_data(self, data: str) -> None:
        if self._capture_nav is not None:
            self._capture_nav[0] = str(self._capture_nav[0]) + data
        if self._active_summary is not None:
            self._active_summary["text"] = str(self._active_summary["text"]) + data
        if self._active_button is not None:
            self._active_button["text"] = str(self._active_button["text"]) + data
        if self._active_error_alert is not None:
            self._active_error_alert.append(data)


def _inspect(html: str) -> _DomInspector:
    parser = _DomInspector()
    parser.feed(html)
    return parser


@unittest.skipUnless(HAS_PANEL_DEPS, "panel dependencies are not installed")
class TestCharacterPanel(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.config = Config(
            env="test",
            db_path=self.path / "panel.db",
            guild_id=7,
            discord_token=None,
            log_level="WARNING",
            session_secret=Secret("fixture-session-secret"),
        )
        self.conn = connect_panel(self.config.db_path)
        migrate(self.conn)
        create_credential(self.conn, "fixture-password-123", actor="test", n=1024, r=8, p=1)
        self.now = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        self.app = create_app(self.config, self.conn, now_fn=lambda: self.now)
        self.provider = SimpleNamespace(probe=AsyncMock(), close=AsyncMock())
        self.app.state.chat_provider = self.provider
        token = create_session(self.conn, "fixture-session-secret", now=self.now)
        self.csrf = csrf_token("fixture-session-secret", token)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.client.cookies.set(
            session_cookie_name("test", "fixture-session-secret"),
            token,
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        await self.app.state.chat_provider.close()
        self.conn.close()
        self.tmp.cleanup()

    async def _import_upload(
        self,
        content: bytes,
        *,
        filename: str = "card.json",
        content_type: str = "application/json",
        csrf: str | None = None,
        follow_redirects: bool = False,
    ) -> httpx.Response:
        data = {}
        token_value = self.csrf if csrf is None else csrf
        if token_value != "__OMIT__":
            data["csrf_token"] = token_value
        return await self.client.post(
            "/characters/import",
            data=data,
            files={"file": (filename, content, content_type)},
            follow_redirects=follow_redirects,
        )

    def _seed_card(self):
        seed = get_character_card_by_catalog_key(self.conn, BUILTIN_DEFAULT_CATALOG_KEY)
        assert seed is not None
        return seed

    def _imported_cards(self):
        return [c for c in list_character_cards(self.conn) if is_upload_import_hash(c.import_hash)]

    def _current_revision(self) -> int:
        return load_chat_settings_row(self.conn).revision

    async def test_unauthenticated_and_setup_gate_redirect_or_reject(self) -> None:
        main_imported_id = import_character_card(
            self.conn, _json_bytes(_v1_card(name="Auth Fixture")), actor="test"
        ).card_id
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        ) as anon:
            for method, path, kwargs in (
                (anon.get, "/characters", {}),
                (anon.get, "/characters/new", {}),
                (anon.post, "/characters/new", {"data": {}}),
                (anon.get, f"/characters/{main_imported_id}", {}),
                (anon.post, f"/characters/{main_imported_id}", {"data": {}}),
                (
                    anon.post,
                    "/characters/import",
                    {"files": {"file": ("card.json", _json_bytes(_v1_card()), "application/json")}},
                ),
                (anon.post, f"/characters/{main_imported_id}/delete", {"data": {}}),
            ):
                with self.subTest(path=path, method=method.__name__):
                    resp = await method(path, follow_redirects=False, **kwargs)
                    self.assertEqual(resp.status_code, 303)
                    self.assertEqual(resp.headers["location"], "/login")
                    self.assertEqual(resp.headers["cache-control"], "no-store")

        # First-run setup mode blocks unauthenticated GET (303 /setup) and POST (403).
        fresh_cfg = replace(self.config, db_path=self.path / "fresh.db")
        fresh_conn = connect_panel(fresh_cfg.db_path)
        try:
            migrate(fresh_conn)
            fresh_imported_id = import_character_card(
                fresh_conn, _json_bytes(_v1_card(name="Setup Fixture")), actor="test"
            ).card_id
            fresh_app = create_app(fresh_cfg, fresh_conn, now_fn=lambda: self.now)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=fresh_app),
                base_url="http://test",
            ) as fresh_client:
                for path in ("/characters", "/characters/new", f"/characters/{fresh_imported_id}"):
                    r = await fresh_client.get(path, follow_redirects=False)
                    self.assertEqual(r.status_code, 303)
                    self.assertEqual(r.headers["location"], "/setup")
                r_new_post = await fresh_client.post(
                    "/characters/new",
                    data={},
                    follow_redirects=False,
                )
                self.assertEqual(r_new_post.status_code, 403)
                r_edit_post = await fresh_client.post(
                    f"/characters/{fresh_imported_id}",
                    data={},
                    follow_redirects=False,
                )
                self.assertEqual(r_edit_post.status_code, 403)
                r_imp = await fresh_client.post(
                    "/characters/import",
                    files={"file": ("card.json", _json_bytes(_v1_card()), "application/json")},
                    follow_redirects=False,
                )
                self.assertEqual(r_imp.status_code, 403)
                r_del = await fresh_client.post(
                    f"/characters/{fresh_imported_id}/delete",
                    data={},
                    follow_redirects=False,
                )
                self.assertEqual(r_del.status_code, 403)
        finally:
            fresh_conn.close()

        self.assertEqual([c.id for c in self._imported_cards()], [main_imported_id])
        self.assertIsNotNone(get_character_card(self.conn, main_imported_id))
        self.provider.probe.assert_not_awaited()

    async def test_csrf_rejection_on_import_and_delete(self) -> None:
        # Import one card so delete targets an existing row.
        created = await self._import_upload(_json_bytes(_v1_card()))
        self.assertEqual(created.status_code, 303)
        card_id = self._imported_cards()[0].id

        # Missing and wrong CSRF on multipart import.
        for label, bad_csrf in (("missing", "__OMIT__"), ("wrong", "0" * 32)):
            with self.subTest(endpoint="import", case=label):
                resp = await self._import_upload(
                    _json_bytes(_v2_card()),
                    csrf=bad_csrf,
                )
                self.assertEqual(resp.status_code, 403)

        # Missing and wrong CSRF on non-multipart import.
        resp_non_mp = await self.client.post("/characters/import", data={})
        self.assertEqual(resp_non_mp.status_code, 403)

        # Missing and wrong CSRF on create, edit, and delete.
        for endpoint, path in (
            ("create", "/characters/new"),
            ("edit", f"/characters/{card_id}"),
            ("delete", f"/characters/{card_id}/delete"),
        ):
            for label, payload in (
                ("missing", {"revision": "0", "name": "Blocked"}),
                ("wrong", {"csrf_token": "0" * 32, "revision": "0", "name": "Blocked"}),
            ):
                with self.subTest(endpoint=endpoint, case=label):
                    resp = await self.client.post(path, data=payload)
                    self.assertEqual(resp.status_code, 403)

        # Catalog unchanged and csrf.rejected audit rows written.
        self.assertEqual(len(self._imported_cards()), 1)
        self.assertEqual(len(list_character_cards(self.conn)), 2)
        self.assertIsNotNone(get_character_card(self.conn, card_id))
        csrf_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'csrf.rejected'"
        ).fetchone()[0]
        self.assertEqual(csrf_audits, 9)
        self.provider.probe.assert_not_awaited()

    async def test_valid_v1_json_v2_png_and_v3_json_imports_and_navigation(self) -> None:
        seed_features(self.conn, MANIFESTS)
        # 1. Valid V1 JSON import.
        v1_resp = await self._import_upload(
            _json_bytes(_v1_card()),
            filename="starlight.json",
            content_type="application/json",
        )
        self.assertEqual(v1_resp.status_code, 303)
        self.assertRegex(v1_resp.headers["location"], r"^/characters/\d+\?notice=character-imported$")
        v1_detail = await self.client.get(v1_resp.headers["location"])
        self.assertEqual(v1_detail.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', v1_detail.text), ["success"])
        self.assertIn("Starlight Navigator", v1_detail.text)
        self.assertIn("chara_card_v1", v1_detail.text)
        self.assertIn("Character card imported.", v1_detail.text)
        self.assertIn("Heading 042 mark 7.", v1_detail.text)
        self.assertNotIn("data-character-warnings", v1_detail.text)

        # 2. Valid V2 PNG import.
        self.now = datetime(2026, 12, 7, 12, 5, 0, tzinfo=timezone.utc)
        v2_png = _card_png("chara", _v2_card())
        v2_resp = await self._import_upload(
            v2_png,
            filename="brass.png",
            content_type="image/png",
        )
        self.assertEqual(v2_resp.status_code, 303)
        v2_detail = await self.client.get(v2_resp.headers["location"])
        self.assertEqual(v2_detail.status_code, 200)
        self.assertIn("Brass Librarian", v2_detail.text)
        self.assertIn("chara_card_v2", v2_detail.text)
        self.assertIn("The inner vault opens only at midnight.", v2_detail.text)
        self.assertIn("Archive Guild", v2_detail.text)

        # 3. Valid V3 JSON import (spec_version 3.1 + skipped lore entry -> compatibility warnings).
        self.now = datetime(2026, 12, 7, 12, 10, 0, tzinfo=timezone.utc)
        v3_card = _v3_card(
            {
                "name": "Orbital Cartographer",
                "nickname": "Orbi",
                "character_book": {
                    "entries": [
                        {
                            "keys": ["beacon"],
                            "content": "The north beacon pulses every hour.",
                            "enabled": True,
                            "insertion_order": 5,
                            "position": "before_char",
                        },
                        {
                            "keys": ["/regex.*/i"],
                            "content": "Regex keys are unsupported.",
                            "enabled": True,
                            "insertion_order": 6,
                            "position": "after_char",
                        },
                    ]
                },
            },
            spec_version="3.1",
        )
        v3_resp = await self._import_upload(
            _json_bytes(v3_card),
            filename="orbital.json",
            content_type="application/json",
        )
        self.assertEqual(v3_resp.status_code, 303)
        self.assertRegex(
            v3_resp.headers["location"],
            r"^/characters/\d+\?notice=character-imported-warnings$",
        )
        v3_detail = await self.client.get(v3_resp.headers["location"])
        self.assertEqual(v3_detail.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', v3_detail.text), ["warning"])
        self.assertIn("Orbital Cartographer", v3_detail.text)
        self.assertIn("chara_card_v3", v3_detail.text)
        self.assertIn("Compatibility warning", v3_detail.text)
        self.assertIn("spec_version 3.1", v3_detail.text)
        self.assertIn("Lore entry 1 skipped:", v3_detail.text)
        self.assertIn("data-lore-skip-warnings", v3_detail.text)
        self.assertIn("The north beacon pulses every hour.", v3_detail.text)
        self.assertNotIn("Regex keys are unsupported.", v3_detail.text)

        # Verify GET /characters list view, nav label, accessibility, and generic copy.
        list_resp = await self.client.get("/characters")
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(list_resp.headers["cache-control"], "no-store")
        for expected in (
            "Starlight Navigator",
            "Brass Librarian",
            "Orbital Cartographer",
            "chara_card_v1",
            "chara_card_v2",
            "chara_card_v3",
            "2026-12-07 12:00:00 UTC",
            "2026-12-07 12:05:00 UTC",
            "2026-12-07 12:10:00 UTC",
        ):
            self.assertIn(expected, list_resp.text)
        self.assertNotIn("arky", list_resp.text.lower())
        for detail_resp in (v1_detail, v2_detail, v3_detail):
            self.assertNotIn("arky", detail_resp.text.lower())

        dom = _inspect(list_resp.text)
        self.assertEqual(dom.inline_script_count, 0)
        self.assertEqual(dom.tables_outside_wrap, 0)
        self.assertEqual(len(dom.table_wraps), 1)
        self.assertEqual(dom.table_wraps[0].get("tabindex"), "0")
        self.assertEqual(dom.table_wraps[0].get("role"), "region")
        self.assertTrue(all(label and label.strip() for label in dom.td_labels))

        # Import form has multipart enctype, file input name="file", and CSRF field.
        import_forms = [
            f for f in dom.forms if f["attrs"].get("action") == "/characters/import"  # type: ignore[union-attr]
        ]
        self.assertEqual(len(import_forms), 1)
        import_form = import_forms[0]
        import_attrs = import_form["attrs"]
        assert isinstance(import_attrs, dict)
        self.assertEqual(import_attrs.get("method", "").lower(), "post")
        self.assertEqual(import_attrs.get("enctype"), "multipart/form-data")
        import_inputs = import_form["inputs"]
        assert isinstance(import_inputs, list)
        file_inputs = [
            inp for inp in import_inputs if inp.get("type") == "file" and inp.get("name") == "file"
        ]
        csrf_inputs = [
            inp for inp in import_inputs if inp.get("name") == "csrf_token" and inp.get("value") == self.csrf
        ]
        self.assertEqual(len(file_inputs), 1)
        self.assertEqual(len(csrf_inputs), 1)

        self.assertEqual(
            [attrs.get("href") for _, attrs in dom.nav_links],
            ["/", "/features", "/channels", "/audit", "/settings"],
        )
        self.assertFalse(any(attrs.get("href") == "/characters" for _, attrs in dom.nav_links))
        self.assertFalse(any(attrs.get("aria-current") == "page" for _, attrs in dom.nav_links))
        self.assertRegex(
            list_resp.text,
            r'<div class="page-header-actions">\s*'
            r'<a href="/features" class="btn btn-secondary">Features</a>\s*'
            r'<a href="/characters/new" class="btn btn-primary">New character</a>\s*'
            r'</div>',
        )

        # Page-header Features link remains available when Chat is enabled.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE features SET desired = 1, revision = 1, applied_revision = 1, status = 'applied' "
                "WHERE key = 'chat'"
            )
        list_on_resp = await self.client.get("/characters")
        self.assertEqual(list_on_resp.status_code, 200)
        self.assertRegex(
            list_on_resp.text,
            r'<div class="page-header-actions">\s*'
            r'<a href="/features" class="btn btn-secondary">Features</a>\s*'
            r'<a href="/characters/new" class="btn btn-primary">New character</a>\s*'
            r'</div>',
        )

        # Detail page keeps Back to characters link, omits retired sidebar entry, and wraps delete form.
        detail_dom = _inspect(v3_detail.text)
        self.assertEqual(detail_dom.inline_script_count, 0)
        self.assertFalse(any(attrs.get("href") == "/characters" for _, attrs in detail_dom.nav_links))
        self.assertIn('<a href="/characters" class="btn btn-secondary">Back to characters</a>', v3_detail.text)

        v3_id = next(c.id for c in list_character_cards(self.conn) if c.name == "Orbital Cartographer")
        delete_action = f"/characters/{v3_id}/delete"
        delete_forms = [
            f for f in detail_dom.forms if f["attrs"].get("action") == delete_action  # type: ignore[union-attr]
        ]
        self.assertEqual(len(delete_forms), 1)
        delete_form = delete_forms[0]
        delete_attrs = delete_form["attrs"]
        assert isinstance(delete_attrs, dict)
        self.assertEqual(delete_attrs.get("method", "").lower(), "post")
        self.assertTrue(delete_form["inside_confirm_disclosure"])
        delete_inputs = delete_form["inputs"]
        assert isinstance(delete_inputs, list)
        delete_csrf_inputs = [
            inp for inp in delete_inputs if inp.get("name") == "csrf_token" and inp.get("value") == self.csrf
        ]
        self.assertEqual(len(delete_csrf_inputs), 1)
        delete_rev_inputs = [
            inp for inp in delete_inputs if inp.get("name") == "revision" and inp.get("value") == "0"
        ]
        self.assertEqual(len(delete_rev_inputs), 1)

        # Seed card is also shown on list and read-only detail page with direct assignment count.
        seed = self._seed_card()
        self.assertIn("Assistant", list_resp.text)
        self.assertIn(f"/characters/{seed.id}", list_resp.text)
        seed_detail = await self.client.get(f"/characters/{seed.id}")
        self.assertEqual(seed_detail.status_code, 200)
        self.assertIn("Assistant", seed_detail.text)
        self.assertIn("builtin", seed_detail.text)
        self.assertIn("1 assignment(s)", seed_detail.text)
        self.assertNotIn("Original import hash", seed_detail.text)
        self.assertIn("Original import hash", v1_detail.text)
        matching_disclosures = [
            d for d in detail_dom.confirm_disclosures if delete_action in d["form_actions"]  # type: ignore[operator]
        ]
        self.assertEqual(len(matching_disclosures), 1)
        summaries = matching_disclosures[0]["summaries"]
        assert isinstance(summaries, list)
        self.assertEqual(len(summaries), 1)
        self.assertIn("Delete", str(summaries[0]["text"]))

        # Audit rows recorded for all three imports.
        import_audits = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'character.card.import' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(import_audits), 3)
        self.assertEqual(
            [row["actor"] for row in import_audits],
            [PANEL_ACTOR, PANEL_ACTOR, PANEL_ACTOR],
        )
        self.assertEqual(
            [json.loads(row["change_json"])["source_spec"] for row in import_audits],
            ["chara_card_v1", "chara_card_v2", "chara_card_v3"],
        )

    async def test_duplicate_import_returns_existing_card_without_error(self) -> None:
        card = _v2_card({"name": "Duplicate Fixture"})
        first = await self._import_upload(_json_bytes(card), filename="first.json")
        self.assertEqual(first.status_code, 303)
        imported_after_first = self._imported_cards()
        self.assertEqual(len(imported_after_first), 1)
        card_id = imported_after_first[0].id

        # Re-upload the same canonical card wrapped as a PNG.
        second = await self._import_upload(
            _card_png("chara", card),
            filename="second.png",
            content_type="image/png",
        )
        self.assertEqual(second.status_code, 303)
        self.assertEqual(second.headers["location"], f"/characters/{card_id}?notice=character-duplicate")

        page = await self.client.get(second.headers["location"])
        self.assertEqual(page.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', page.text), ["info"])
        self.assertIn("Duplicate Fixture", page.text)
        self.assertIn("already in the catalog", page.text)
        self.assertNotIn("alert-error", page.text)
        self.assertEqual(len(self._imported_cards()), 1)
        self.assertEqual(len(list_character_cards(self.conn)), 2)

        # Edit the imported card, then reupload the original file: redirects to same ID and preserves the saved edit.
        rev_before_edit = self._current_revision()
        edited = await self.client.post(
            f"/characters/{card_id}",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev_before_edit),
                "name": "Duplicate Fixture Edited",
                "description": "Local edited description preserved across reimport.",
                "personality": "Edited personality.",
                "scenario": "Edited scenario.",
                "system_prompt": "Edited system guidance.",
                "post_history_instructions": "Edited reply guidance.",
                "examples": "{{user}}: Ping\n{{char}}: Pong edited",
            },
            follow_redirects=False,
        )
        self.assertEqual(edited.status_code, 303, edited.text)
        self.assertEqual(edited.headers["location"], f"/characters/{card_id}?notice=character-saved")
        detail = await self.client.get(edited.headers["location"])
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', detail.text), ["success"])

        reupload = await self._import_upload(_json_bytes(card), filename="reupload.json")
        self.assertEqual(reupload.status_code, 303)
        self.assertEqual(reupload.headers["location"], f"/characters/{card_id}?notice=character-duplicate")
        after_reupload = get_character_card(self.conn, card_id)
        assert after_reupload is not None
        self.assertEqual(after_reupload.name, "Duplicate Fixture Edited")
        self.assertEqual(
            after_reupload.definition["description"],
            "Local edited description preserved across reimport.",
        )
        self.assertEqual(len(self._imported_cards()), 1)

        # Seeded card: edit seed first, then submit a valid matching upload twice through /characters/import.
        seed = self._seed_card()
        seed_edit_rev = self._current_revision()
        seed_edited = await self.client.post(
            f"/characters/{seed.id}",
            data={
                "csrf_token": self.csrf,
                "revision": str(seed_edit_rev),
                "name": "Assistant",
                "description": "Seed custom guidance stays intact.",
                "personality": "",
                "scenario": "",
                "system_prompt": "",
                "post_history_instructions": "",
                "examples": "",
            },
            follow_redirects=False,
        )
        self.assertEqual(seed_edited.status_code, 303, seed_edited.text)
        seed_before_uploads = get_character_card(self.conn, seed.id)
        assert seed_before_uploads is not None
        self.assertEqual(seed_before_uploads.assignment_count, 1)

        matching_seed_upload = _json_bytes(
            {
                "name": "Assistant",
                "description": "",
                "personality": "",
                "scenario": "",
                "first_mes": "",
                "mes_example": "",
            }
        )
        seed_up1 = await self._import_upload(matching_seed_upload, filename="assistant-1.json")
        self.assertEqual(seed_up1.status_code, 303)
        self.assertRegex(seed_up1.headers["location"], r"^/characters/\d+\?notice=character-imported$")
        uploaded_seed_id = int(seed_up1.headers["location"].split("/characters/", 1)[1].split("?", 1)[0])
        self.assertNotEqual(uploaded_seed_id, seed.id)
        uploaded_seed_row = get_character_card(self.conn, uploaded_seed_id)
        assert uploaded_seed_row is not None
        self.assertTrue(is_upload_import_hash(uploaded_seed_row.import_hash))

        seed_up2 = await self._import_upload(matching_seed_upload, filename="assistant-2.json")
        self.assertEqual(seed_up2.status_code, 303)
        self.assertEqual(
            seed_up2.headers["location"],
            f"/characters/{uploaded_seed_id}?notice=character-duplicate",
        )

        # Both uploads preserve the seed's saved definition, catalog key, and assignments.
        seed_after_uploads = get_character_card(self.conn, seed.id)
        assert seed_after_uploads is not None
        self.assertEqual(seed_after_uploads.import_hash, BUILTIN_DEFAULT_CATALOG_KEY)
        self.assertEqual(seed_after_uploads.definition, seed_before_uploads.definition)
        self.assertEqual(seed_after_uploads.assignment_count, 1)
        self.assertEqual(load_chat_settings_row(self.conn).default_character_id, seed.id)

    async def test_invalid_uploads_rejected_without_500(self) -> None:
        # 1. Unsupported spec family.
        unsupported = _json_bytes(
            {"spec": "unknown_family_v9", "spec_version": "9.0", "data": {"name": "Nope"}}
        )
        r_family = await self._import_upload(unsupported, filename="bad.json")
        self.assertEqual(r_family.status_code, 400)
        self.assertIn("Unsupported character card spec family", r_family.text)

        # 2. Malformed PNG (corrupted CRC and missing metadata).
        ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        bad_crc_png = b"".join(
            [
                PNG_SIGNATURE,
                _png_chunk(b"IHDR", ihdr),
                _text_chunk(
                    "chara",
                    base64.b64encode(_json_bytes(_v1_card())),
                    crc_override=0xDEADBEEF,
                ),
                _png_chunk(b"IEND", b""),
            ]
        )
        r_png_crc = await self._import_upload(bad_crc_png, filename="bad.png", content_type="image/png")
        self.assertEqual(r_png_crc.status_code, 400)
        self.assertIn("CRC", r_png_crc.text)

        truncated_png = PNG_SIGNATURE + b"\x00\x00\x00"
        r_png_trunc = await self._import_upload(
            truncated_png,
            filename="trunc.png",
            content_type="image/png",
        )
        self.assertEqual(r_png_trunc.status_code, 400)
        self.assertIn("PNG file ended mid-chunk header.", r_png_trunc.text)

        # 3. Oversize file (> 480 KiB cap, still under 512 KiB panel body limit).
        over_480k = b"{" + (b" " * (MAX_UPLOAD_BYTES + 1024)) + b"}"
        self.assertLess(len(over_480k), MAX_BODY_BYTES - 1024)
        r_over_file = await self._import_upload(over_480k, filename="large.json")
        self.assertEqual(r_over_file.status_code, 413)
        self.assertIn("480 KiB", r_over_file.text)

        # 4. Oversize total HTTP body (> 512 KiB panel body limit).
        over_512k = b"x" * (MAX_BODY_BYTES + 4096)
        r_over_body = await self._import_upload(over_512k, filename="huge.png", content_type="image/png")
        self.assertEqual(r_over_body.status_code, 413)

        # 5. Malformed multipart payloads.
        malformed_cases = [
            ("missing_boundary", {"content-type": "multipart/form-data"}, b"--abc\r\n"),
            (
                "bad_boundary_body",
                {"content-type": "multipart/form-data; boundary=xyz"},
                b"not a valid multipart payload",
            ),
            (
                "bad_part_header",
                {"content-type": "multipart/form-data; boundary=xyz"},
                b"--xyz\r\nBrokenHeaderWithoutColon\r\n\r\nhello\r\n--xyz--\r\n",
            ),
        ]
        for label, headers, body in malformed_cases:
            with self.subTest(malformed_multipart=label):
                r_bad_mp = await self.client.post(
                    "/characters/import",
                    headers=headers,
                    content=body,
                )
                self.assertEqual(r_bad_mp.status_code, 400)
                self.assertIn("Malformed", r_bad_mp.text)

        # 6. Empty file, non-multipart request, and missing-file multipart branch (with valid CSRF).
        r_empty = await self._import_upload(b"", filename="empty.json")
        self.assertEqual(r_empty.status_code, 400)
        self.assertIn("Uploaded file is empty.", r_empty.text)

        r_no_file_non_mp = await self.client.post(
            "/characters/import",
            data={"csrf_token": self.csrf},
        )
        self.assertEqual(r_no_file_non_mp.status_code, 400)
        self.assertIn(
            "Upload must be submitted as multipart/form-data with a PNG or JSON file.",
            r_no_file_non_mp.text,
        )

        r_no_file_mp = await self.client.post(
            "/characters/import",
            files={"csrf_token": (None, self.csrf)},
        )
        self.assertEqual(r_no_file_mp.status_code, 400)
        self.assertIn(
            "Please choose a PNG or JSON character card file to import.",
            r_no_file_mp.text,
        )

        self.assertEqual(self._imported_cards(), [])
        self.assertEqual(len(list_character_cards(self.conn)), 1)
        self.provider.probe.assert_not_awaited()

    async def test_error_alerts_truncate_long_user_input_and_escape_html(self) -> None:
        long_spec_payload = _json_bytes(
            {
                "spec": "<script>spec()</script>" + ("s" * 2000),
                "spec_version": "9.0",
                "data": {"name": "Nope"},
            }
        )
        long_v2_version_str = _json_bytes(
            {
                "spec": "chara_card_v2",
                "spec_version": "<img src=x onerror=1>" + ("v" * 2000),
                "data": {"name": "Nope"},
            }
        )
        long_v2_version_list = _json_bytes(
            {
                "spec": "chara_card_v2",
                "spec_version": ["<b>bad</b>", "x" * 2000],
                "data": {"name": "Nope"},
            }
        )
        dup_key = "<svg onload=1>" + ("k" * 2000)
        dup_key_json = (
            "{" + json.dumps(dup_key) + ": 1, " + json.dumps(dup_key) + ": 2}"
        ).encode("utf-8")

        cases = (
            (
                "unsupported_spec_family",
                long_spec_payload,
                "Unsupported character card spec family:",
                "<script>spec()</script>",
            ),
            (
                "v2_spec_version_string",
                long_v2_version_str,
                "Unsupported chara_card_v2 spec_version:",
                "<img src=x onerror=1>",
            ),
            (
                "v2_spec_version_non_string",
                long_v2_version_list,
                "Unsupported chara_card_v2 spec_version:",
                "<b>bad</b>",
            ),
            (
                "duplicate_json_key",
                dup_key_json,
                "Duplicate JSON object key:",
                "<svg onload=1>",
            ),
        )

        for label, payload, expected_prefix, raw_html_snippet in cases:
            with self.subTest(case=label):
                resp = await self._import_upload(payload, filename=f"{label}.json")
                self.assertEqual(resp.status_code, 400)
                self.assertNotIn(raw_html_snippet, resp.text)
                self.assertNotIn("&amp;lt;", resp.text)

                dom = _inspect(resp.text)
                self.assertEqual(len(dom.error_alerts), 1)
                alert_text, = dom.error_alerts
                self.assertEqual(dom.error_toasts, [alert_text])
                self.assertLessEqual(len(alert_text), 500)
                self.assertEqual(len(alert_text), 500)
                self.assertTrue(alert_text.endswith("..."))
                self.assertTrue(alert_text.startswith(expected_prefix))

        self.assertEqual(self._imported_cards(), [])
        self.assertEqual(len(list_character_cards(self.conn)), 1)

    async def test_list_and_details_render_escaped_content_warnings_and_no_raw_html(self) -> None:
        xss_card = _v3_card(
            {
                "name": '<script>alert("name")</script>',
                "description": '<img src=x onerror=alert("desc")> & {{<script>macro</script>}}',
                "personality": "<b>sharp</b> & witty",
                "scenario": '<svg onload="alert(1)">hallway</svg>',
                "system_prompt": "<iframe src=javascript:alert(1)></iframe>",
                "post_history_instructions": "<style>body{display:none}</style>",
                "first_mes": '<a href="javascript:alert(1)">hello</a>',
                "alternate_greetings": ["<script>alt()</script>"],
                "mes_example": (
                    "<START>\n"
                    "{{user}}: <script>u()</script>\n"
                    "{{char}}: <img src=x onerror=c()>\n"
                    "<START>\n"
                    "unrecognized <script>raw()</script> block"
                ),
                "creator": "<em>Creator</em>",
                "character_version": "<script>v</script>",
                "creator_notes": "<script>notes()</script>",
                "tags": ["<script>tag</script>"],
                "nickname": "<script>nick</script>",
                "character_book": {
                    "entries": [
                        {
                            "keys": ["<script>key</script>"],
                            "secondary_keys": ["<img src=x>"],
                            "content": "<script>lore()</script> details",
                            "enabled": True,
                            "insertion_order": 1,
                            "position": "after_char",
                        },
                        {
                            "keys": ["skipped-key"],
                            "content": "@@depth 1\nunsupported decorator",
                            "enabled": True,
                            "insertion_order": 2,
                            "position": "after_char",
                        },
                    ]
                },
            },
            spec_version="3.2",
        )
        imp = await self._import_upload(_json_bytes(xss_card))
        self.assertEqual(imp.status_code, 303)
        card_id = self._imported_cards()[0].id

        # Check list page escaping and unknown notice rejection.
        list_page = await self.client.get("/characters?notice=<script>notice_xss()</script>")
        self.assertEqual(list_page.status_code, 200)
        self.assertNotIn('<script>alert("name")</script>', list_page.text)
        self.assertNotIn("<script>notice_xss()</script>", list_page.text)
        self.assertIn("&lt;script&gt;alert(&#34;name&#34;)&lt;/script&gt;", list_page.text)
        self.assertNotIn("&amp;lt;script&amp;gt;", list_page.text)

        # Check detail page escaping, compatibility warnings, lore skip warnings, and no double-escape.
        detail_page = await self.client.get(
            f"/characters/{card_id}?notice=<script>detail_notice()</script>"
        )
        self.assertEqual(detail_page.status_code, 200)
        for raw_injection in (
            '<script>alert("name")</script>',
            '<img src=x onerror=alert("desc")>',
            "<script>macro</script>",
            "<b>sharp</b>",
            '<svg onload="alert(1)">',
            "<iframe src=javascript:alert(1)>",
            "<style>body{display:none}</style>",
            '<a href="javascript:alert(1)">',
            "<script>alt()</script>",
            "<script>u()</script>",
            "<img src=x onerror=c()>",
            "<script>raw()</script>",
            "<em>Creator</em>",
            "<script>notes()</script>",
            "<script>tag</script>",
            "<script>nick</script>",
            "<script>key</script>",
            "<script>lore()</script>",
            "<script>detail_notice()</script>",
        ):
            self.assertNotIn(raw_injection, detail_page.text)

        # Verify single-escaped content and warnings are present.
        self.assertIn("&lt;script&gt;alert(&#34;name&#34;)&lt;/script&gt;", detail_page.text)
        self.assertIn("&lt;script&gt;lore()&lt;/script&gt; details", detail_page.text)
        self.assertIn("{{&lt;script&gt;macro&lt;/script&gt;}}", detail_page.text)
        self.assertIn("spec_version 3.2", detail_page.text)
        self.assertIn("Lore entry 1 skipped:", detail_page.text)
        self.assertIn("Example block 1 was not recognized", detail_page.text)
        self.assertNotIn("&amp;lt;script&amp;gt;", detail_page.text)

    async def test_delete_unassigned_missing_and_conflict_paths(self) -> None:
        from aibot.core.chat_settings import ChatProfilesUpdate, update_chat_profiles

        seed = self._seed_card()

        # Import two cards.
        r1 = await self._import_upload(_json_bytes(_v1_card(name="Delete Me")))
        self.assertEqual(r1.status_code, 303)
        r2 = await self._import_upload(_json_bytes(_v1_card(name="Keep FK Referenced")))
        self.assertEqual(r2.status_code, 303)

        by_name = {c.name: c.id for c in list_character_cards(self.conn)}
        delete_id = by_name["Delete Me"]
        fk_id = by_name["Keep FK Referenced"]

        # Missing or malformed revision is rejected with 400.
        for bad_payload in (
            {"csrf_token": self.csrf},
            {"csrf_token": self.csrf, "revision": "not-a-number"},
            {"csrf_token": self.csrf, "revision": "-1"},
            {"csrf_token": self.csrf, "revision": "0", "unexpected": "1"},
        ):
            r_bad = await self.client.post(f"/characters/{delete_id}/delete", data=bad_payload)
            self.assertEqual(r_bad.status_code, 400, bad_payload)

        # Unassigned delete succeeds -> 303 /characters?notice=character-deleted, bumps revision, and writes audit row.
        rev0 = self._current_revision()
        deleted = await self.client.post(
            f"/characters/{delete_id}/delete",
            data={"csrf_token": self.csrf, "revision": str(rev0)},
            follow_redirects=False,
        )
        self.assertEqual(deleted.status_code, 303)
        self.assertEqual(deleted.headers["location"], "/characters?notice=character-deleted")
        self.assertEqual(self._current_revision(), rev0 + 1)
        self.assertIsNone(get_character_card(self.conn, delete_id))
        after_list = await self.client.get(deleted.headers["location"])
        self.assertEqual(after_list.status_code, 200)
        self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', after_list.text), ["success"])
        self.assertIn("Character card deleted.", after_list.text)

        # Stale delete on already-deleted card returns 409 (not 404).
        stale_deleted = await self.client.post(
            f"/characters/{delete_id}/delete",
            data={"csrf_token": self.csrf, "revision": str(rev0)},
            follow_redirects=False,
        )
        self.assertEqual(stale_deleted.status_code, 409)

        # Stale delete on existing card returns 409 and preserves the card.
        stale_existing = await self.client.post(
            f"/characters/{fk_id}/delete",
            data={"csrf_token": self.csrf, "revision": str(rev0)},
            follow_redirects=False,
        )
        self.assertEqual(stale_existing.status_code, 409)
        self.assertIsNotNone(get_character_card(self.conn, fk_id))

        delete_audits = self.conn.execute(
            "SELECT actor, action, target, change_json FROM audit_log "
            "WHERE action = 'character.card.delete' ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(delete_audits), 1)
        self.assertEqual(delete_audits[0]["actor"], PANEL_ACTOR)
        self.assertEqual(delete_audits[0]["target"], f"character_card:{delete_id}")
        self.assertEqual(json.loads(delete_audits[0]["change_json"])["card_id"], delete_id)
        self.assertEqual(json.loads(delete_audits[0]["change_json"])["revision"], rev0 + 1)

        # Missing card / huge int ID with current revision -> 404 without 500 or revision bump.
        rev_curr = self._current_revision()
        for missing_id in (delete_id, 999999, 10**25):
            r_get = await self.client.get(f"/characters/{missing_id}")
            self.assertEqual(r_get.status_code, 404)
            r_del = await self.client.post(
                f"/characters/{missing_id}/delete",
                data={"csrf_token": self.csrf, "revision": str(rev_curr)},
            )
            self.assertEqual(r_del.status_code, 404)
        self.assertEqual(self._current_revision(), rev_curr)

        # Conflict path: foreign-key RESTRICT constraint blocks delete with 409.
        with transaction(self.conn):
            self.conn.execute(
                "CREATE TABLE test_card_fk_guard ("
                "  id INTEGER PRIMARY KEY,"
                "  card_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE RESTRICT"
                ")"
            )
            self.conn.execute(
                "INSERT INTO test_card_fk_guard (card_id) VALUES (?)",
                (fk_id,),
            )

        fk_conflict = await self.client.post(
            f"/characters/{fk_id}/delete",
            data={"csrf_token": self.csrf, "revision": str(rev_curr)},
            follow_redirects=False,
        )
        self.assertEqual(fk_conflict.status_code, 409)
        self.assertIn("Cannot delete this character card", fk_conflict.text)
        self.assertIn("currently referenced by channel assignments", fk_conflict.text)
        self.assertNotIn("1 assignment(s)", fk_conflict.text)
        self.assertIsNotNone(get_character_card(self.conn, fk_id))
        self.assertEqual(self._current_revision(), rev_curr)

        # Seed card uses the same blocked and successful delete paths.
        seed_conflict = await self.client.post(
            f"/characters/{seed.id}/delete",
            data={"csrf_token": self.csrf, "revision": str(rev_curr)},
            follow_redirects=False,
        )
        self.assertEqual(seed_conflict.status_code, 409)
        self.assertIn(
            "Cannot delete this character card because it is currently referenced by "
            "channel assignments. Clear its assignments in Assistants &amp; context first.",
            seed_conflict.text,
        )
        self.assertIn('<a href="/chat/profiles">Assistants &amp; context</a>', seed_conflict.text)
        self.assertIsNotNone(get_character_card(self.conn, seed.id))
        self.assertEqual(self._current_revision(), rev_curr)

        # Clear seed default assignment -> delete succeeds and bumps revision once.
        unassigned = update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev_curr,
                default_character_id=None,
                context_tokens=4096,
            ),
            actor="test",
        )
        seed_deleted = await self.client.post(
            f"/characters/{seed.id}/delete",
            data={"csrf_token": self.csrf, "revision": str(unassigned.revision)},
            follow_redirects=False,
        )
        self.assertEqual(seed_deleted.status_code, 303)
        self.assertEqual(seed_deleted.headers["location"], "/characters?notice=character-deleted")
        self.assertEqual(self._current_revision(), unassigned.revision + 1)
        self.assertIsNone(get_character_card(self.conn, seed.id))

        delete_audits_after = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action = 'character.card.delete'"
        ).fetchone()[0]
        self.assertEqual(delete_audits_after, 2)

    async def test_no_provider_probe_or_chat_settings_write_during_import_or_delete(self) -> None:
        before_settings = load_chat_settings_row(self.conn)
        before_chat_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action LIKE 'chat.%'"
        ).fetchone()[0]

        # Import V1 JSON, V2 PNG, duplicate, and invalid payload.
        r1 = await self._import_upload(_json_bytes(_v1_card(name="Quiet Card 1")))
        self.assertEqual(r1.status_code, 303)
        r2 = await self._import_upload(
            _card_png("chara", _v2_card({"name": "Quiet Card 2"})),
            filename="q2.png",
            content_type="image/png",
        )
        self.assertEqual(r2.status_code, 303)
        r_dup = await self._import_upload(_json_bytes(_v1_card(name="Quiet Card 1")))
        self.assertEqual(r_dup.status_code, 303)
        r_bad = await self._import_upload(b"{bad json", filename="bad.json")
        self.assertEqual(r_bad.status_code, 400)

        # Imports leave chat_settings completely unchanged.
        self.assertEqual(load_chat_settings_row(self.conn), before_settings)

        # Inspect and delete only the imported cards (seed stays assigned as default).
        imported_ids = [card.id for card in self._imported_cards()]
        self.assertEqual(len(imported_ids), 2)
        for card_id in imported_ids:
            detail = await self.client.get(f"/characters/{card_id}")
            self.assertEqual(detail.status_code, 200)
            curr_rev = self._current_revision()
            deleted = await self.client.post(
                f"/characters/{card_id}/delete",
                data={"csrf_token": self.csrf, "revision": str(curr_rev)},
            )
            self.assertEqual(deleted.status_code, 303)

        self.provider.probe.assert_not_awaited()
        after_settings = load_chat_settings_row(self.conn)
        self.assertEqual(after_settings.revision, before_settings.revision + len(imported_ids))
        self.assertEqual(
            replace(after_settings, revision=before_settings.revision, updated_at=before_settings.updated_at),
            before_settings,
        )
        after_chat_audits = self.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE action LIKE 'chat.%'"
        ).fetchone()[0]
        self.assertEqual(after_chat_audits, before_chat_audits)

    async def test_character_list_and_detail_show_real_assignment_counts_and_block_delete(self) -> None:
        from aibot.core.chat_settings import (
            ChannelOverrideChange,
            ChatProfilesUpdate,
            update_chat_profiles,
        )

        seed = self._seed_card()
        r1 = await self._import_upload(_json_bytes(_v1_card(name="Assigned Card")))
        self.assertEqual(r1.status_code, 303)
        imported = next(c for c in list_character_cards(self.conn) if c.name == "Assigned Card")

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
            )

        for target_card in (imported, seed):
            with self.subTest(card_name=target_card.name):
                rev = self._current_revision()
                update_chat_profiles(
                    self.conn,
                    ChatProfilesUpdate(
                        expected_revision=rev,
                        default_character_id=target_card.id,
                        context_tokens=4096,
                        channel_overrides=(
                            ChannelOverrideChange(
                                guild_id="7",
                                channel_id="10",
                                inherit=False,
                                character_id=target_card.id,
                            ),
                        ),
                    ),
                    actor="test",
                )

                list_page = await self.client.get("/characters")
                self.assertEqual(list_page.status_code, 200)
                self.assertIn('<td data-label="Assignments">2</td>', list_page.text)

                detail_page = await self.client.get(f"/characters/{target_card.id}")
                self.assertEqual(detail_page.status_code, 200)
                self.assertIn("2 assignment(s)", detail_page.text)
                self.assertIn('<a href="/chat/profiles">Assistants &amp; context</a>', detail_page.text)

                # Attempting to delete returns 409 conflict and preserves the card.
                curr_rev = self._current_revision()
                conflict = await self.client.post(
                    f"/characters/{target_card.id}/delete",
                    data={"csrf_token": self.csrf, "revision": str(curr_rev)},
                    follow_redirects=False,
                )
                self.assertEqual(conflict.status_code, 409)
                self.assertIn("2 assignment(s)", conflict.text)
                self.assertIn('<a href="/chat/profiles">Assistants &amp; context</a>', conflict.text)
                self.assertIn(
                    "Cannot delete this character card because it is currently referenced by "
                    "channel assignments. Clear its assignments in Assistants &amp; context first.",
                    conflict.text,
                )
                self.assertIsNotNone(get_character_card(self.conn, target_card.id))

                # Unassign global + channel override -> count drops to 0 and delete succeeds.
                update_chat_profiles(
                    self.conn,
                    ChatProfilesUpdate(
                        expected_revision=curr_rev,
                        default_character_id=None,
                        context_tokens=4096,
                        channel_overrides=(
                            ChannelOverrideChange(guild_id="7", channel_id="10", inherit=True),
                        ),
                    ),
                    actor="test",
                )
                list_after = await self.client.get("/characters")
                self.assertIn('<td data-label="Assignments">0</td>', list_after.text)
                del_rev = self._current_revision()
                deleted = await self.client.post(
                    f"/characters/{target_card.id}/delete",
                    data={"csrf_token": self.csrf, "revision": str(del_rev)},
                    follow_redirects=False,
                )
                self.assertEqual(deleted.status_code, 303)
                self.assertIsNone(get_character_card(self.conn, target_card.id))
                self.assertEqual(self._current_revision(), del_rev + 1)
        self.provider.probe.assert_not_awaited()

    async def test_character_detail_shows_read_only_lore_activation_metadata_without_new_controls(
        self,
    ) -> None:
        card = _v3_card(
            {
                "name": "Lore Metadata Viewer",
                "character_book": {
                    "entries": [
                        {
                            "keys": ["vault"],
                            "secondary_keys": ["lantern"],
                            "content": "Selective off with disabled probability roll.",
                            "enabled": True,
                            "constant": True,
                            "selective": False,
                            "insertion_order": 50,
                            "position": "before_char",
                            "extensions": {
                                "scan_depth": 0,
                                "useProbability": False,
                                "probability": 35,
                                "case_sensitive": True,
                                "match_whole_words": True,
                            },
                        },
                        {
                            "keys": ["comet"],
                            "secondary_keys": ["tail"],
                            "content": "Selective AND_ALL with certain probability.",
                            "enabled": True,
                            "selective": True,
                            "insertion_order": 12.5,
                            "position": "after_char",
                            "extensions": {
                                "selectiveLogic": 3,
                                "scan_depth": 3,
                                "useProbability": True,
                                "probability": 100,
                            },
                        },
                    ]
                },
            }
        )
        imp = await self._import_upload(_json_bytes(card), filename="lore-meta.json")
        self.assertEqual(imp.status_code, 303)
        detail = await self.client.get(imp.headers["location"])
        self.assertEqual(detail.status_code, 200)
        self.assertIn("selective: off", detail.text)
        self.assertIn("probability: off (35%)", detail.text)
        self.assertIn("selective: AND_ALL", detail.text)
        self.assertIn("probability: 100%", detail.text)
        self.assertIn("case sensitive", detail.text)
        self.assertIn("whole words", detail.text)
        # Detail page contains the layout logout form, the card editor form, and the card delete form.
        # Lore metadata remains read-only with zero controls inside data-character-lore.
        card_id = next(c.id for c in list_character_cards(self.conn) if c.name == "Lore Metadata Viewer")
        dom = _inspect(detail.text)
        self.assertEqual(dom.inline_script_count, 0)
        self.assertEqual(
            [f["attrs"].get("action") for f in dom.forms],
            ["/logout", f"/characters/{card_id}", f"/characters/{card_id}/delete"],
        )
        self.assertTrue(dom.forms[2]["inside_confirm_disclosure"])
        lore_start = detail.text.index("data-character-lore")
        lore_end = detail.text.index("data-character-delete", lore_start)
        lore_html = detail.text[lore_start:lore_end]
        for forbidden_control in ("<form", "<input", "<textarea", "<select", "<button"):
            self.assertNotIn(forbidden_control, lore_html)

    async def test_route_declaration_order_and_catalog_new_button(self) -> None:
        character_routes = [
            (method, route.path)
            for route in self.app.routes
            if hasattr(route, "path") and hasattr(route, "methods") and route.path.startswith("/characters")
            for method in sorted(m for m in route.methods if m in ("GET", "POST"))
        ]
        self.assertEqual(
            character_routes,
            [
                ("GET", "/characters"),
                ("GET", "/characters/new"),
                ("POST", "/characters/new"),
                ("POST", "/characters/import"),
                ("GET", "/characters/{card_id}"),
                ("POST", "/characters/{card_id}"),
                ("POST", "/characters/{card_id}/delete"),
            ],
        )

        list_resp = await self.client.get("/characters")
        self.assertEqual(list_resp.status_code, 200)
        self.assertIn('href="/characters/new"', list_resp.text)
        self.assertIn("New character", list_resp.text)

        new_resp = await self.client.get("/characters/new")
        self.assertEqual(new_resp.status_code, 200)
        self.assertEqual(new_resp.headers["cache-control"], "no-store")
        self.assertIn("New character", new_resp.text)
        self.assertIn('action="/characters/new"', new_resp.text)
        self.assertIn("share the request budget", new_resp.text)
        self.assertIn("{{user}}:", new_resp.text)
        self.assertIn("{{char}}:", new_resp.text)
        self.assertIn("&lt;START&gt;", new_resp.text)

    async def test_create_edit_validation_422_escaped_redisplay_stale_409_and_zero_secret_access(
        self,
    ) -> None:
        # Ensure chat is off, provider settings are incomplete, and encryption key reads would fail if touched.
        before_settings = load_chat_settings_row(self.conn)
        self.assertFalse(before_settings.enabled)
        self.assertIsNone(before_settings.base_url)
        self.assertIsNone(before_settings.model)

        with patch(
            "aibot.core.chat_settings._load_fernet",
            side_effect=AssertionError("character routes must never read encryption key"),
        ):
            # 1. Invalid create fields return 422 with linked error summary, inline errors, and escaped redisplay.
            rev0 = self._current_revision()
            invalid_create = await self.client.post(
                "/characters/new",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev0),
                    "name": "Bad\x07<script>alert(1)</script>",
                    "description": "a" * (MAX_TEXT_FIELD_BYTES + 1),
                    "personality": '<img src=x onerror="p()">',
                    "scenario": "\nLeading line preserved",
                    "system_prompt": "<b>sys</b>",
                    "post_history_instructions": "<i>post</i>",
                    "examples": "not a valid speaker line",
                },
                follow_redirects=False,
            )
            self.assertEqual(invalid_create.status_code, 422)
            self.assertIn("data-error-summary", invalid_create.text)
            self.assertIn('href="#character-name"', invalid_create.text)
            self.assertIn('href="#character-description"', invalid_create.text)
            self.assertIn('href="#character-examples"', invalid_create.text)
            self.assertIn('id="character-name-error"', invalid_create.text)
            self.assertIn('id="character-description-error"', invalid_create.text)
            self.assertIn('id="character-examples-error"', invalid_create.text)
            self.assertIn('aria-invalid="true"', invalid_create.text)
            self.assertIn(
                'aria-describedby="character-name-error character-name-help"',
                invalid_create.text,
            )
            # Escaped redisplay without raw HTML or double-escaping.
            self.assertNotIn("<script>alert(1)</script>", invalid_create.text)
            self.assertNotIn('<img src=x onerror="p()">', invalid_create.text)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", invalid_create.text)
            self.assertIn("&lt;img src=x onerror=&#34;p()&#34;&gt;", invalid_create.text)
            self.assertNotIn("&amp;lt;script&amp;gt;", invalid_create.text)
            # Leading newline preserved via render_textarea_value (extra leading newline emitted).
            self.assertIn(">\n\nLeading line preserved</textarea>", invalid_create.text)
            self.assertEqual(self._current_revision(), rev0)

            # 2. Malformed form structure (missing/extra/duplicate/non-string field, invalid revision) returns 400.
            valid_create_items = [
                ("csrf_token", self.csrf),
                ("revision", str(rev0)),
                ("name", "Ok"),
                ("description", ""),
                ("personality", ""),
                ("scenario", ""),
                ("system_prompt", ""),
                ("post_history_instructions", ""),
                ("examples", ""),
            ]
            for bad_items in (
                [pair for pair in valid_create_items if pair[0] != "description"],
                [*valid_create_items, ("extra", "1")],
                [*valid_create_items, ("name", "B")],
                [
                    (k, "nope" if k == "revision" else v)
                    for k, v in valid_create_items
                ],
                [
                    (k, "-1" if k == "revision" else v)
                    for k, v in valid_create_items
                ],
            ):
                bad_resp = await self.client.post(
                    "/characters/new",
                    content=urlencode(bad_items).encode("utf-8"),
                    headers={"content-type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(bad_resp.status_code, 400, bad_items)
                self.assertIn("Invalid character submission. Reload and try again.", bad_resp.text)
            non_string_create = await self.client.post(
                "/characters/new",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev0),
                    "name": "Ok",
                    "personality": "",
                    "scenario": "",
                    "system_prompt": "",
                    "post_history_instructions": "",
                    "examples": "",
                },
                files={"description": ("desc.txt", b"not a string", "text/plain")},
                follow_redirects=False,
            )
            self.assertEqual(non_string_create.status_code, 400)
            self.assertIn("Invalid character submission. Reload and try again.", non_string_create.text)
            self.assertEqual(self._current_revision(), rev0)

            # 3. Valid custom creation redirects 303 to detail with unassigned card, empty lore/metadata, and redacted audit.
            secret_prompt = "PRIVATE_CUSTOM_PROMPT_TEXT"
            secret_example = "{{user}}: PRIVATE_EXAMPLE_Q\n{{char}}: PRIVATE_EXAMPLE_A"
            created = await self.client.post(
                "/characters/new",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev0),
                    "name": "Custom Guide",
                    "description": "\nFirst line with leading break.",
                    "personality": "Steady and clear.",
                    "scenario": "Workshop desk.",
                    "system_prompt": secret_prompt,
                    "post_history_instructions": "Be concise.",
                    "examples": secret_example,
                },
                follow_redirects=False,
            )
            self.assertEqual(created.status_code, 303, created.text)
            self.assertRegex(created.headers["location"], r"^/characters/\d+\?notice=character-created$")
            custom_id = int(created.headers["location"].split("/characters/", 1)[1].split("?", 1)[0])
            self.assertEqual(self._current_revision(), rev0 + 1)

            detail = await self.client.get(created.headers["location"])
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', detail.text), ["success"])
            self.assertIn("Character card created.", detail.text)
            self.assertIn("Custom Guide", detail.text)
            self.assertIn("<code>custom</code>", detail.text)
            self.assertIn("No normalized lore entries.", detail.text)
            self.assertNotIn("Original import hash", detail.text)
            self.assertNotIn("data-character-warnings", detail.text)
            self.assertNotIn("data-character-greetings", detail.text)
            self.assertNotIn("data-character-creator", detail.text)
            self.assertIn(">\n\nFirst line with leading break.</textarea>", detail.text)

            create_audit = self.conn.execute(
                "SELECT action, target, change_json FROM audit_log "
                "WHERE action = 'character.card.create' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert create_audit is not None
            self.assertEqual(create_audit["target"], f"character_card:{custom_id}")
            audit_payload_text = str(create_audit["change_json"])
            for sensitive in ("Custom Guide", secret_prompt, "PRIVATE_EXAMPLE_Q", "PRIVATE_EXAMPLE_A"):
                self.assertNotIn(sensitive, audit_payload_text)
            audit_data = json.loads(audit_payload_text)
            self.assertEqual(audit_data["card_id"], custom_id)
            self.assertEqual(audit_data["kind"], "custom")
            self.assertEqual(audit_data["revision"], rev0 + 1)

            # 4. Stale create returns 409 and preserves draft for copying with link to /characters/new.
            stale_create = await self.client.post(
                "/characters/new",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev0),
                    "name": "Stale Custom Draft",
                    "description": "Keep this draft visible for copy.",
                    "personality": "",
                    "scenario": "",
                    "system_prompt": "",
                    "post_history_instructions": "",
                    "examples": "",
                },
                follow_redirects=False,
            )
            self.assertEqual(stale_create.status_code, 409)
            self.assertIn("data-stale-conflict", stale_create.text)
            self.assertIn("Stale Custom Draft", stale_create.text)
            self.assertIn("Keep this draft visible for copy.", stale_create.text)
            self.assertIn('href="/characters/new"', stale_create.text)
            self.assertIn(f'name="revision" value="{rev0}"', stale_create.text)

            # 5. Normalized no-op edit with current revision succeeds without bumping revision or writing update audit.
            rev_after_create = self._current_revision()
            custom_card = get_character_card(self.conn, custom_id)
            assert custom_card is not None
            noop_edit = await self.client.post(
                f"/characters/{custom_id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev_after_create),
                    "name": "  Custom Guide  ",
                    "description": "\r\nFirst line with leading break.",
                    "personality": "Steady and clear.",
                    "scenario": "Workshop desk.",
                    "system_prompt": secret_prompt,
                    "post_history_instructions": "Be concise.",
                    "examples": serialize_examples_for_editor(custom_card.definition["examples"]),
                },
                follow_redirects=False,
            )
            self.assertEqual(noop_edit.status_code, 303)
            self.assertEqual(noop_edit.headers["location"], f"/characters/{custom_id}?notice=character-unchanged")
            unchanged = await self.client.get(noop_edit.headers["location"])
            self.assertEqual(unchanged.status_code, 200)
            self.assertEqual(re.findall(r'data-toast data-severity="([^"]+)"', unchanged.text), ["info"])
            self.assertEqual(self._current_revision(), rev_after_create)
            self.assertEqual(
                self.conn.execute(
                    "SELECT COUNT(*) FROM audit_log WHERE action = 'character.card.update'"
                ).fetchone()[0],
                0,
            )

            # 6. Edit validation failure -> 422, retains draft, does not bump revision.
            bad_edit = await self.client.post(
                f"/characters/{custom_id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev_after_create),
                    "name": "   ",
                    "description": "<script>kept_draft()</script>",
                    "personality": "",
                    "scenario": "",
                    "system_prompt": "",
                    "post_history_instructions": "",
                    "examples": "{{user}}: valid\n<START>\nmalformed block",
                },
                follow_redirects=False,
            )
            self.assertEqual(bad_edit.status_code, 422)
            self.assertIn("data-error-summary", bad_edit.text)
            self.assertIn('href="#character-name"', bad_edit.text)
            self.assertIn('href="#character-examples"', bad_edit.text)
            self.assertNotIn("<script>kept_draft()</script>", bad_edit.text)
            self.assertIn("&lt;script&gt;kept_draft()&lt;/script&gt;", bad_edit.text)
            self.assertEqual(self._current_revision(), rev_after_create)

            # 7. Valid edit -> 303 saved, bumps revision, metadata-only audit, then stale edit -> 409.
            updated = await self.client.post(
                f"/characters/{custom_id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev_after_create),
                    "name": "Custom Guide Revised",
                    "description": "Updated description text.",
                    "personality": "Steady and clear.",
                    "scenario": "Workshop desk.",
                    "system_prompt": "UPDATED_SECRET_SYSTEM_PROMPT",
                    "post_history_instructions": "Be concise.",
                    "examples": "",
                },
                follow_redirects=False,
            )
            self.assertEqual(updated.status_code, 303)
            self.assertEqual(updated.headers["location"], f"/characters/{custom_id}?notice=character-saved")
            self.assertEqual(self._current_revision(), rev_after_create + 1)
            reloaded_custom = get_character_card(self.conn, custom_id)
            assert reloaded_custom is not None
            self.assertEqual(reloaded_custom.name, "Custom Guide Revised")
            self.assertEqual(reloaded_custom.definition["examples"], [])

            update_audit = self.conn.execute(
                "SELECT change_json FROM audit_log WHERE action = 'character.card.update' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert update_audit is not None
            self.assertNotIn("Custom Guide Revised", update_audit["change_json"])
            self.assertNotIn("UPDATED_SECRET_SYSTEM_PROMPT", update_audit["change_json"])

            stale_edit = await self.client.post(
                f"/characters/{custom_id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(rev_after_create),
                    "name": "Other Tab Draft <tag>",
                    "description": "Unsaved draft text to copy.",
                    "personality": "",
                    "scenario": "",
                    "system_prompt": "",
                    "post_history_instructions": "",
                    "examples": "",
                },
                follow_redirects=False,
            )
            self.assertEqual(stale_edit.status_code, 409)
            self.assertIn("data-stale-conflict", stale_edit.text)
            self.assertIn("Other Tab Draft &lt;tag&gt;", stale_edit.text)
            self.assertIn("Unsaved draft text to copy.", stale_edit.text)
            self.assertIn(f'href="/characters/{custom_id}"', stale_edit.text)
            self.assertIn(f'name="revision" value="{rev_after_create}"', stale_edit.text)

            # 8. Missing card with current revision -> 404.
            missing_edit = await self.client.post(
                "/characters/999999",
                data={
                    "csrf_token": self.csrf,
                    "revision": str(self._current_revision()),
                    "name": "Missing",
                    "description": "",
                    "personality": "",
                    "scenario": "",
                    "system_prompt": "",
                    "post_history_instructions": "",
                    "examples": "",
                },
                follow_redirects=False,
            )
            self.assertEqual(missing_edit.status_code, 404)

        self.provider.probe.assert_not_awaited()

    async def test_incomplete_edit_missing_description_returns_400_and_preserves_definition(self) -> None:
        imp = await self._import_upload(_json_bytes(_v1_card(name="Complete Card")))
        self.assertEqual(imp.status_code, 303)
        card_id = int(imp.headers["location"].split("/characters/", 1)[1].split("?", 1)[0])

        before = get_character_card(self.conn, card_id)
        assert before is not None
        self.assertTrue(before.definition["description"])
        rev_before = self._current_revision()

        resp = await self.client.post(
            f"/characters/{card_id}",
            data={
                "csrf_token": self.csrf,
                "revision": str(rev_before),
                "name": "Should Not Save",
                "personality": "Changed personality",
                "scenario": "Changed scenario",
                "system_prompt": "Changed system prompt",
                "post_history_instructions": "Changed post history",
                "examples": "",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid character submission. Reload and try again.", resp.text)
        self.assertEqual(self._current_revision(), rev_before)

        after = get_character_card(self.conn, card_id)
        assert after is not None
        self.assertEqual(after.name, before.name)
        self.assertEqual(after.definition, before.definition)
        self.assertEqual(after, before)
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'character.card.update'"
            ).fetchone()[0],
            0,
        )
        self.provider.probe.assert_not_awaited()

    async def test_seed_and_imported_card_share_edit_save_and_delete_ui_flow(self) -> None:
        seed = self._seed_card()
        imp = await self._import_upload(_json_bytes(_v1_card(name="Imported Parity Card")))
        self.assertEqual(imp.status_code, 303)
        imported_id = int(imp.headers["location"].split("/characters/", 1)[1].split("?", 1)[0])

        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO bot_status (id, started_at, last_beat_at, gateway_connected, guild_id, command_count, version) "
                "VALUES (1, '2026-12-07T00:00:00+00:00', '2026-12-07T00:00:00+00:00', 1, '7', 0, 'test') "
                "ON CONFLICT(id) DO UPDATE SET guild_id = excluded.guild_id"
            )
            self.conn.execute(
                "INSERT INTO guild_channels (guild_id, channel_id, name, kind, category_id, category_name, updated_at) "
                "VALUES ('7', '10', 'general', 'text', NULL, NULL, '2026-12-07T00:00:00+00:00')"
            )
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
            )

        for label, card_id, new_name in (
            ("seed", seed.id, "Seed Edited In Place"),
            ("imported", imported_id, "Imported Edited In Place"),
        ):
            with self.subTest(kind=label):
                # Assign as global default via Chat profiles form.
                rev = self._current_revision()
                assign = await self.client.post(
                    "/chat/profiles",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(rev),
                        "guild_id": "7",
                        "default_character_id": str(card_id),
                        "context_tokens": "4096",
                        "context_messages": "0",
                        "channel_override:10": "inherit",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(assign.status_code, 303, assign.text)
                self.assertEqual(assign.headers["location"], "/chat/profiles?notice=chat-profiles-saved")

                # Open detail editor, verify editor and delete forms are both present.
                detail_before = await self.client.get(f"/characters/{card_id}")
                self.assertEqual(detail_before.status_code, 200)
                self.assertIn(f'action="/characters/{card_id}"', detail_before.text)
                self.assertIn(f'action="/characters/{card_id}/delete"', detail_before.text)
                self.assertIn("1 assignment(s)", detail_before.text)

                # Edit and save via the shared editor form.
                edit_rev = self._current_revision()
                saved = await self.client.post(
                    f"/characters/{card_id}",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(edit_rev),
                        "name": new_name,
                        "description": f"Edited description for {label}.",
                        "personality": "Focused.",
                        "scenario": "",
                        "system_prompt": f"Guidance for {label}.",
                        "post_history_instructions": "",
                        "examples": "{{user}}: Hi\n{{char}}: Ready.",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(saved.status_code, 303, saved.text)
                self.assertEqual(saved.headers["location"], f"/characters/{card_id}?notice=character-saved")

                # Assignment preserved and catalog shows updated name + assignment count 1.
                detail_after = await self.client.get(saved.headers["location"])
                self.assertEqual(detail_after.status_code, 200)
                self.assertIn("Character card saved.", detail_after.text)
                self.assertIn(new_name, detail_after.text)
                self.assertIn("1 assignment(s)", detail_after.text)

                # Blocked delete while assigned -> 409 directing admin to Assistants & context.
                blocked_rev = self._current_revision()
                blocked = await self.client.post(
                    f"/characters/{card_id}/delete",
                    data={"csrf_token": self.csrf, "revision": str(blocked_rev)},
                    follow_redirects=False,
                )
                self.assertEqual(blocked.status_code, 409)
                self.assertIn(
                    "Cannot delete this character card because it is currently referenced by "
                    "channel assignments. Clear its assignments in Assistants &amp; context first.",
                    blocked.text,
                )
                self.assertIn('<a href="/chat/profiles">Assistants &amp; context</a>', blocked.text)
                self.assertIsNotNone(get_character_card(self.conn, card_id))

                # Clear assignment in Assistants & context -> delete succeeds with 303.
                clear_resp = await self.client.post(
                    "/chat/profiles",
                    data={
                        "csrf_token": self.csrf,
                        "revision": str(blocked_rev),
                        "guild_id": "7",
                        "default_character_id": "",
                        "context_tokens": "4096",
                        "context_messages": "0",
                        "channel_override:10": "inherit",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(clear_resp.status_code, 303, clear_resp.text)
                self.assertEqual(clear_resp.headers["location"], "/chat/profiles?notice=chat-profiles-saved")

                del_rev = self._current_revision()
                deleted = await self.client.post(
                    f"/characters/{card_id}/delete",
                    data={"csrf_token": self.csrf, "revision": str(del_rev)},
                    follow_redirects=False,
                )
                self.assertEqual(deleted.status_code, 303)
                self.assertEqual(deleted.headers["location"], "/characters?notice=character-deleted")
                self.assertIsNone(get_character_card(self.conn, card_id))

        self.provider.probe.assert_not_awaited()


class TestCharacterMacroDiagnostics(unittest.TestCase):
    """Pure view and template diagnostics tests requiring no app startup or migrations."""

    def test_legacy_record_statuses_recovered_alias_warnings_lore_keys_and_unchanged_json(self) -> None:
        from aibot.core.character_cards import CharacterCardRecord, analyze_card_macro_compatibility
        from aibot.panel.app import _build_character_detail_view, _card_to_editor_values

        definition = {
            "description": "Active greeting for {{USER}} using {{personality}}.",
            "personality": "Methodical.",
            "scenario": "",
            "system_prompt": "{{original}}\nStay concise.",
            "post_history_instructions": "",
            "examples": [
                [
                    {"speaker": "user", "content": "Editable turn"},
                    {"speaker": "char", "content": "Editable reply"},
                ]
            ],
            "unrecognized_examples": [
                "<USER>: Check {{USER}}, {{time}}, and <BOT>\n<BOT>: Recovered alias reply",
                "Narrator: Still skipped {{USER}} line",
            ],
            "greetings": {
                "first_mes": "Welcome {{USER}}.",
                "alternate_greetings": [],
            },
            "creator_metadata": {
                "creator": "Archivist",
                "character_version": "1.0",
                "creator_notes": "",
                "tags": [],
                "nickname": "",
            },
            "lore_entries": [
                {
                    "keys": ["{{user}}"],
                    "secondary_keys": ["{{char}}"],
                    "content": "Lore mentions {{charVersion}}.",
                    "enabled": True,
                    "constant": False,
                    "selective": True,
                    "selective_logic": "AND_ANY",
                    "case_sensitive": False,
                    "match_whole_words": False,
                    "scan_depth": 2,
                    "use_probability": True,
                    "probability": 100,
                    "position": "after_char",
                    "insertion_order": 10,
                }
            ],
            "warnings": [
                "Example block 1 was not recognized and will not be assembled.",
                "Example block 2 was not recognized and will not be assembled.",
            ],
        }
        original_json = json.dumps(definition, sort_keys=True)
        card = CharacterCardRecord(
            id=42,
            name="Legacy Keeper",
            source_spec="chara_card_v2",
            normalizer_version=1,
            definition=definition,
            definition_json=original_json,
            import_hash="c" * 64,
            created_at="2026-12-08T00:00:00+00:00",
            assignment_count=0,
        )

        direct = analyze_card_macro_compatibility(card.name, card.definition)
        view = _build_character_detail_view(card)
        editor_vals = _card_to_editor_values(card)

        # Building the diagnostics and panel view leaves stored definition and JSON unchanged.
        self.assertEqual(json.dumps(card.definition, sort_keys=True), original_json)
        self.assertEqual(card.definition_json, original_json)

        # Same supported token {{USER}} gets three distinct statuses across active text,
        # stored-only greeting, and still-skipped example.
        active_tokens = {(item["field"], item["token"], item["status"]) for item in view["macro_diagnostics"]["supported_active"]}
        greeting_tokens = {(item["field"], item["token"], item["status"]) for item in view["macro_diagnostics"]["stored_only_greetings"]}
        skipped_tokens = {(item["field"], item["token"], item["status"]) for item in view["macro_diagnostics"]["skipped_example_tokens"]}

        self.assertIn(("description", "{{USER}}", "active"), active_tokens)
        self.assertIn(("recovered_examples[0]", "{{USER}}", "active"), active_tokens)
        self.assertIn(("system_prompt", "{{original}}", "active"), active_tokens)
        self.assertIn(("lore_entries[0]", "{{charVersion}}", "active"), active_tokens)
        self.assertIn(("first_mes", "{{USER}}", "stored_only_greeting"), greeting_tokens)
        self.assertIn(("unrecognized_examples[0]", "{{USER}}", "skipped_example"), skipped_tokens)

        # Recovered alias block scans parsed turn content (warning {{time}} and body <BOT>),
        # NOT the <USER>: / <BOT>: speaker labels.
        unsupported = {(item["field"], item["token"], item["status"]) for item in view["macro_diagnostics"]["unsupported_literal"]}
        self.assertIn(("recovered_examples[0]", "{{time}}", "unsupported_literal"), unsupported)
        self.assertIn(("recovered_examples[0]", "<BOT>", "unsupported_literal"), unsupported)
        self.assertNotIn(("recovered_examples[0]", "<USER>", "unsupported_literal"), unsupported)

        # Recovered legacy blocks stay outside the editable textarea and split cleanly by status.
        self.assertEqual(len(view["recovered_examples"]), 1)
        self.assertIn("<USER>: Check {{USER}}", view["recovered_examples"][0]["raw_text"])
        self.assertEqual(view["unrecognized_examples"], ["Narrator: Still skipped {{USER}} line"])
        self.assertEqual(editor_vals["examples"], "{{user}}: Editable turn\n{{char}}: Editable reply")

        # Request-dependent lore key diagnostic states 128-byte limit and display-name sensitivity.
        self.assertEqual(len(view["macro_diagnostics"]["lore_key_templates"]), 1)
        lore_diag = view["macro_diagnostics"]["lore_key_templates"][0]
        self.assertIn("request-dependent", lore_diag["detail"])
        self.assertIn("128-byte rendered limit", lore_diag["detail"])
        self.assertIn("display-name length", lore_diag["detail"])

        # Historical import warnings remain preserved separately as import history.
        self.assertEqual(view["warnings"], definition["warnings"])
        self.assertEqual(len(direct.recovered_examples), 1)
        self.assertEqual(direct.still_unrecognized_examples, ("Narrator: Still skipped {{USER}} line",))

        # Pure Jinja template rendering confirms split headings and historical vs live labeling.
        if HAS_PANEL_DEPS:
            import jinja2
            from aibot.panel.app import TEMPLATES_DIR

            env = jinja2.Environment(
                loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)),
                autoescape=True,
            )
            html = env.get_template("character_detail.html").render(
                card=view,
                notice=None,
                notice_class=None,
                error=None,
                conflict_error=None,
                stale_card_deleted=False,
                latest_form_url="/characters/42",
                error_summary=[],
                field_errors={},
                editor_heading="Edit character card",
                editor_action="/characters/42/edit",
                editor_revision=1,
                editor_values=editor_vals,
                editor_submit_label="Save changes",
                editor_cancel_url="/characters",
                csrf_token="test-csrf",
                active_nav="characters",
                is_authenticated=True,
            )
            self.assertIn("Recovered example blocks (1)", html)
            self.assertIn("Recovery matches the current card name", html)
            self.assertIn("Unrecognized example blocks (1)", html)
            self.assertIn("Current macro &amp; example compatibility", html)
            self.assertIn("Import history &amp; warnings", html)
            self.assertIn("Leave blank to clear editable examples", html)


if __name__ == "__main__":
    unittest.main()
