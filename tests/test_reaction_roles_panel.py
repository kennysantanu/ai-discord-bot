"""Authenticated admin panel tests for reaction roles routes and workflows."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import httpx
    from aibot.panel.app import connect_panel, create_app

    HAS_PANEL_DEPS = True
except ModuleNotFoundError:
    HAS_PANEL_DEPS = False

from aibot.core.channels import ChannelRecord, sync_guild_channels
from aibot.core.config import Config, Secret
from aibot.core.db import transaction
from aibot.core.migrate import migrate
from aibot.core.reaction_roles import (
    BindingInput,
    GuildEmojiRecord,
    GuildRoleRecord,
    create_board,
    get_board,
    invalidate_board,
    list_boards,
    promote_board_bindings,
    record_confirmed_post_message,
    set_catalog_readiness,
    sync_guild_roles_and_emojis,
    update_board_status,
)
from aibot.core.registry import MANIFESTS, mark_applied, seed_features, set_desired
from aibot.panel.auth import (
    create_session,
    csrf_token,
    session_cookie_name,
    set_credential,
)


@unittest.skipUnless(HAS_PANEL_DEPS, "panel dependencies are not installed")
class TestReactionRolesPanel(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "panel_rr.db"
        self.conn = connect_panel(self.db_path)
        migrate(self.conn)
        seed_features(self.conn, MANIFESTS)
        set_desired(self.conn, "reaction_roles", True, actor="test", manifests=MANIFESTS)
        mark_applied(self.conn, "reaction_roles", 1, "applied")

        self.now = datetime(2026, 12, 21, 14, 0, 0, tzinfo=timezone.utc)
        self.session_secret = "test-session-secret-0123456789abcdef"
        self.config = Config(
            env="test",
            db_path=self.db_path,
            guild_id=1001,
            discord_token=None,
            log_level="WARNING",
            session_secret=Secret(self.session_secret),
        )
        set_credential(self.conn, "StrongPassphrase!2026", actor="test", overwrite=True)
        self.session_token = create_session(
            self.conn,
            self.session_secret,
            now=self.now,
        )
        self.csrf = csrf_token(self.session_secret, self.session_token)
        self.cookie_name = session_cookie_name(self.config.env, self.session_secret)

        self.guild_id = "1001"
        self._seed_catalog()
        self.app = create_app(
            self.config,
            self.conn,
            manifests=MANIFESTS,
            now_fn=lambda: self.now,
        )

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _seed_catalog(self, *, members_status: str = "off") -> None:
        sync_guild_channels(
            self.conn,
            self.guild_id,
            [
                ChannelRecord(channel_id="2001", name="roles", kind="text"),
                ChannelRecord(channel_id="2002", name="announcements", kind="announcement"),
                ChannelRecord(channel_id="2003", name="voice", kind="voice"),
            ],
            now=self.now.isoformat(),
        )
        sync_guild_roles_and_emojis(
            self.conn,
            self.guild_id,
            roles=[
                GuildRoleRecord(
                    role_id="3001",
                    name="Alpha",
                    color=0x112233,
                    position=5,
                    eligible=True,
                    unlocked_channels=({"id": "2010", "name": "alpha-room"},),
                ),
                GuildRoleRecord(
                    role_id="3002",
                    name="Beta",
                    color=0x445566,
                    position=4,
                    eligible=True,
                ),
                GuildRoleRecord(
                    role_id="3003",
                    name="UnsafeAdmin",
                    color=0xFF0000,
                    position=10,
                    eligible=False,
                    eligibility_reason="Role grants disallowed guild permission(s): administrator.",
                ),
            ],
            emojis=[
                GuildEmojiRecord(emoji_id="4001", name="party", animated=False, available=True, usable=True),
            ],
            members_intent_status=members_status,
            ready=True,
            started_at=(self.now - timedelta(minutes=5)).isoformat(),
            now=self.now,
        )

    def _client(self, *, authenticated: bool = True) -> httpx.AsyncClient:
        cookies = {self.cookie_name: self.session_token} if authenticated else {}
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://panel.test",
            cookies=cookies,
            follow_redirects=False,
        )

    async def test_setup_gating_redirects_and_forbids_until_setup_complete(self) -> None:
        fresh_db = Path(self._tmp.name) / "fresh_setup.db"
        fresh_conn = connect_panel(fresh_db)
        try:
            migrate(fresh_conn)
            seed_features(fresh_conn, MANIFESTS)
            cfg = Config(
                env="test",
                db_path=fresh_db,
                guild_id=1001,
                discord_token=None,
                log_level="WARNING",
                session_secret=Secret(self.session_secret),
            )
            setup_app = create_app(cfg, fresh_conn, manifests=MANIFESTS, now_fn=lambda: self.now)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=setup_app),
                base_url="http://panel.test",
                follow_redirects=False,
            ) as client:
                r_get = await client.get("/reaction-roles")
                self.assertEqual(r_get.status_code, 303)
                self.assertEqual(r_get.headers["location"], "/setup")
                r_post = await client.post("/reaction-roles/new", data={"title": "x"})
                self.assertEqual(r_post.status_code, 403)
        finally:
            fresh_conn.close()

    async def test_all_mutations_require_session_and_csrf_and_foreign_ids_404(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id="2001",
            title="Board 1",
            description="Desc 1",
            bindings=[BindingInput(0, "👍", "3001")],
            create_key="ck_panel_auth_1",
            actor="test",
            now=self.now,
        )
        # Insert a foreign-guild board directly.
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO reaction_role_boards "
                "(guild_id, channel_id, title, description, create_key, created_at, updated_at) "
                "VALUES ('9999', '8888', 'Foreign', 'Other guild', 'ck_foreign_01', ?, ?)",
                (self.now.isoformat(), self.now.isoformat()),
            )
            foreign_id = int(
                self.conn.execute(
                    "SELECT id FROM reaction_role_boards WHERE create_key = 'ck_foreign_01'"
                ).fetchone()[0]
            )

        post_cases = [
            (
                "/reaction-roles/new",
                {
                    "create_key": "ck_unauth_attempt",
                    "channel_id": "2001",
                    "title": "New",
                    "description": "Desc",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            ),
            (
                f"/reaction-roles/{board.id}",
                {
                    "revision": str(board.revision),
                    "title": "Edited",
                    "description": "Desc",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            ),
            (
                f"/reaction-roles/{board.id}/toggle",
                {"action": "pause", "revision": str(board.revision)},
            ),
            (
                f"/reaction-roles/{board.id}/retry",
                {"revision": str(board.revision)},
            ),
            (
                f"/reaction-roles/{board.id}/delete",
                {"revision": str(board.revision), "confirm_delete": "1"},
            ),
        ]

        before_board = get_board(self.conn, board.id)
        before_count = len(list_boards(self.conn))

        # 1. Missing session -> 303 redirect to /login, zero mutation.
        async with self._client(authenticated=False) as unauth:
            for path, payload in post_cases:
                resp = await unauth.post(path, data={**payload, "csrf_token": self.csrf})
                self.assertEqual(resp.status_code, 303, msg=path)
                self.assertEqual(resp.headers["location"], "/login")

        # 2. Valid session, missing/invalid CSRF -> 403, zero mutation.
        async with self._client(authenticated=True) as auth:
            for path, payload in post_cases:
                resp = await auth.post(path, data=payload)
                self.assertEqual(resp.status_code, 403, msg=path)

        self.assertEqual(len(list_boards(self.conn)), before_count)
        self.assertEqual(get_board(self.conn, board.id), before_board)

        # 3. Unknown and foreign-guild board IDs return 404 after auth & CSRF checks.
        async with self._client(authenticated=True) as auth:
            for bad_id in (999999, foreign_id):
                self.assertEqual((await auth.get(f"/reaction-roles/{bad_id}")).status_code, 404)
                self.assertEqual(
                    (
                        await auth.post(
                            f"/reaction-roles/{bad_id}",
                            data={
                                "csrf_token": self.csrf,
                                "revision": "1",
                                "title": "X",
                                "description": "Y",
                                "binding_emoji": "👍",
                                "binding_role_id": "3001",
                            },
                        )
                    ).status_code,
                    404,
                )
                self.assertEqual(
                    (
                        await auth.post(
                            f"/reaction-roles/{bad_id}/toggle",
                            data={"csrf_token": self.csrf, "action": "pause", "revision": "1"},
                        )
                    ).status_code,
                    404,
                )
                self.assertEqual(
                    (
                        await auth.post(
                            f"/reaction-roles/{bad_id}/retry",
                            data={"csrf_token": self.csrf, "revision": "1"},
                        )
                    ).status_code,
                    404,
                )
                self.assertEqual(
                    (
                        await auth.post(
                            f"/reaction-roles/{bad_id}/delete",
                            data={
                                "csrf_token": self.csrf,
                                "revision": "1",
                                "confirm_delete": "1",
                            },
                        )
                    ).status_code,
                    404,
                )

    async def test_wizard_create_dedup_validation_unlocked_channels_and_escaped_preview(self) -> None:
        async with self._client() as client:
            # GET /reaction-roles shows Members intent delayed banner (off).
            r_list = await client.get("/reaction-roles")
            self.assertEqual(r_list.status_code, 200)
            self.assertIn("Rejoin restore delayed", r_list.text)
            self.assertIn("AIBOT_SERVER_MEMBERS_INTENT", r_list.text)

            # GET /reaction-roles/new shows unlocked channel (#alpha-room) and ineligible role reason.
            r_new = await client.get("/reaction-roles/new")
            self.assertEqual(r_new.status_code, 200)
            self.assertIn("#alpha-room", r_new.text)
            self.assertIn("administrator", r_new.text)

            # Direct POST with unsafe role 3003 is rejected with 422, retaining submitted values and escaping HTML.
            xss_title = "<script>alert(1)</script>Roles"
            r_bad = await client.post(
                "/reaction-roles/new",
                data={
                    "csrf_token": self.csrf,
                    "create_key": "ck_panel_bad_01",
                    "channel_id": "2001",
                    "title": xss_title,
                    "description": "<b>Pick</b> a role",
                    "binding_emoji": "👍",
                    "binding_role_id": "3003",
                },
            )
            self.assertEqual(r_bad.status_code, 422)
            self.assertIn("administrator", r_bad.text)
            self.assertNotIn("<script>alert(1)</script>", r_bad.text)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;Roles", r_bad.text)

            # Valid create redirects to detail page; duplicate create_key redirects to SAME board.
            r_ok = await client.post(
                "/reaction-roles/new",
                data={
                    "csrf_token": self.csrf,
                    "create_key": "ck_panel_good_01",
                    "channel_id": "2001",
                    "title": "Team Roles",
                    "description": "React to pick a team.",
                    "binding_emoji": ["👍", "<:party:4001>"],
                    "binding_role_id": ["3001", "3002"],
                },
            )
            self.assertEqual(r_ok.status_code, 303)
            loc1 = r_ok.headers["location"]
            self.assertRegex(loc1, r"^/reaction-roles/\d+\?notice=reaction-role-created$")
            board_id = int(loc1.split("/")[2].split("?")[0])

            r_dup = await client.post(
                "/reaction-roles/new",
                data={
                    "csrf_token": self.csrf,
                    "create_key": "ck_panel_good_01",
                    "channel_id": "2001",
                    "title": "Duplicate",
                    "description": "Ignored",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            )
            self.assertEqual(r_dup.status_code, 303)
            self.assertEqual(
                r_dup.headers["location"],
                f"/reaction-roles/{board_id}?notice=reaction-role-duplicate",
            )

            # Promote binding with require_fresh_add=True and verify panel discloses permanent v1 restriction.
            board = get_board(self.conn, board_id)
            assert board is not None and board.staged_edit is not None
            record_confirmed_post_message(self.conn, board_id, message_id="99001", now=self.now)
            promote_board_bindings(
                self.conn,
                board_id,
                1,
                staged_bindings=board.staged_edit.bindings,
                existing_nonbot_emoji_keys={"unicode:👍"},
                now=self.now,
            )

            r_detail = await client.get(f"/reaction-roles/{board_id}")
            self.assertEqual(r_detail.status_code, 200)
            self.assertIn("Fresh add required", r_detail.text)
            self.assertIn("replacement board on a new message", r_detail.text)
            self.assertIn("keep already-granted roles", r_detail.text)
            self.assertIn("https://discord.com/channels/1001/2001/99001", r_detail.text)

    async def test_pause_staged_deletion_conflicts_and_readonly_when_module_off(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id="2001",
            title="Board Ops",
            description="Desc",
            bindings=[BindingInput(0, "👍", "3001")],
            create_key="ck_panel_ops_01",
            actor="test",
            now=self.now,
        )

        async with self._client() as client:
            # Make catalog unavailable: create/save blocked (409), but Pause succeeds against current row!
            set_catalog_readiness(self.conn, ready=False, now=self.now)
            r_post_blocked = await client.post(
                "/reaction-roles/new",
                data={
                    "csrf_token": self.csrf,
                    "create_key": "ck_blocked_cat",
                    "channel_id": "2001",
                    "title": "Blocked",
                    "description": "Blocked",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            )
            self.assertEqual(r_post_blocked.status_code, 409)

            # Pause succeeds even with stale revision & unavailable catalog!
            r_pause = await client.post(
                f"/reaction-roles/{board.id}/toggle",
                data={"csrf_token": self.csrf, "action": "pause", "revision": "999"},
            )
            self.assertEqual(r_pause.status_code, 303)
            b_paused = get_board(self.conn, board.id)
            assert b_paused is not None
            self.assertFalse(b_paused.enabled)
            self.assertEqual(b_paused.revision, 2)

            # Restore catalog: editing a paused board succeeds without enabling it!
            self._seed_catalog(members_status="dropped")
            r_edit_paused = await client.post(
                f"/reaction-roles/{board.id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": "2",
                    "title": "Edited While Paused",
                    "description": "Still paused",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            )
            self.assertEqual(r_edit_paused.status_code, 303)
            b_after_edit = get_board(self.conn, board.id)
            assert b_after_edit is not None
            self.assertFalse(b_after_edit.enabled)
            self.assertEqual(b_after_edit.revision, 3)

            # Verify dropped Members intent banner text.
            r_det = await client.get(f"/reaction-roles/{board.id}")
            self.assertIn("Rejoin restore delayed", r_det.text)
            self.assertIn("dropped during startup fallback", r_det.text)

            # Delete without confirm_delete checkbox returns 422.
            r_del_noconfirm = await client.post(
                f"/reaction-roles/{board.id}/delete",
                data={"csrf_token": self.csrf, "revision": "3"},
            )
            self.assertEqual(r_del_noconfirm.status_code, 422)

            # Stage deletion at current revision 3.
            r_del = await client.post(
                f"/reaction-roles/{board.id}/delete",
                data={"csrf_token": self.csrf, "revision": "3", "confirm_delete": "1"},
            )
            self.assertEqual(r_del.status_code, 303)
            self.assertEqual(get_board(self.conn, board.id).revision, 4)

            # While deletion is staged, Save and Enable return 409 even at current revision 4.
            r_save_del = await client.post(
                f"/reaction-roles/{board.id}",
                data={
                    "csrf_token": self.csrf,
                    "revision": "4",
                    "title": "Nope",
                    "description": "Nope",
                    "binding_emoji": "👍",
                    "binding_role_id": "3001",
                },
            )
            self.assertEqual(r_save_del.status_code, 409)

            r_enable_del = await client.post(
                f"/reaction-roles/{board.id}/toggle",
                data={"csrf_token": self.csrf, "action": "enable", "revision": "4"},
            )
            self.assertEqual(r_enable_del.status_code, 409)

            # Duplicate Delete at current revision 4 is idempotent (303, revision stays 4).
            r_del_dup = await client.post(
                f"/reaction-roles/{board.id}/delete",
                data={"csrf_token": self.csrf, "revision": "4", "confirm_delete": "1"},
            )
            self.assertEqual(r_del_dup.status_code, 303)
            self.assertEqual(get_board(self.conn, board.id).revision, 4)

            # Retry conflicts (409) while deletion is already in progress.
            r_retry_active = await client.post(
                f"/reaction-roles/{board.id}/retry",
                data={"csrf_token": self.csrf, "revision": "4"},
            )
            self.assertEqual(r_retry_active.status_code, 409)

            # Pause still succeeds and preserves delete_requested (bumps revision to 5).
            r_pause_del = await client.post(
                f"/reaction-roles/{board.id}/toggle",
                data={"csrf_token": self.csrf, "action": "pause"},
            )
            self.assertEqual(r_pause_del.status_code, 303)
            b_del5 = get_board(self.conn, board.id)
            assert b_del5 is not None
            self.assertTrue(b_del5.delete_requested)
            self.assertEqual(b_del5.revision, 5)

            # When deletion fails (state='error'), Retry succeeds!
            update_board_status(self.conn, board.id, state="error", warning_code="delete_failed", now=self.now)
            r_retry_err = await client.post(
                f"/reaction-roles/{board.id}/retry",
                data={"csrf_token": self.csrf, "revision": "5"},
            )
            self.assertEqual(r_retry_err.status_code, 303)
            self.assertEqual(get_board(self.conn, board.id).retry_request_id, 1)

            # Disable reaction_roles module: list & detail remain visible in read-only mode!
            set_desired(self.conn, "reaction_roles", False, actor="test", manifests=MANIFESTS)
            mark_applied(self.conn, "reaction_roles", 2, "disabled")
            r_ro_list = await client.get("/reaction-roles")
            self.assertEqual(r_ro_list.status_code, 200)
            self.assertIn("Read-only mode", r_ro_list.text)
            r_ro_detail = await client.get(f"/reaction-roles/{board.id}")
            self.assertEqual(r_ro_detail.status_code, 200)
            self.assertIn("Read-only mode", r_ro_detail.text)

    async def test_invalid_board_visible_with_delete_and_replacement_link(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id="2001",
            title="Deleted Msg Board",
            description="Desc",
            bindings=[BindingInput(0, "👍", "3001")],
            create_key="ck_invalid_01",
            actor="test",
            now=self.now,
        )
        invalidate_board(
            self.conn,
            board.id,
            warning_code="message_deleted",
            warning_detail="The tracked Discord message was deleted.",
            now=self.now,
        )
        async with self._client() as client:
            r = await client.get(f"/reaction-roles/{board.id}")
            self.assertEqual(r.status_code, 200)
            self.assertIn("The tracked Discord message was deleted.", r.text)
            self.assertIn("/reaction-roles/new", r.text)
            self.assertIn("Delete board", r.text)

    async def test_board_channel_dropdown_ordering(self) -> None:
        class _BoardChannelSelectParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self._in_select = False
                self.values: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = dict(attrs)
                if tag == "select" and attr_map.get("id") == "board-channel_id":
                    self._in_select = True
                elif self._in_select and tag == "option":
                    val = attr_map.get("value")
                    if val:
                        self.values.append(val)

            def handle_endtag(self, tag: str) -> None:
                if tag == "select" and self._in_select:
                    self._in_select = False

        # Foreign-guild channel must never appear in this guild's dropdown.
        sync_guild_channels(
            self.conn,
            "9999",
            [
                ChannelRecord(
                    channel_id="9991",
                    name="foreign-news",
                    kind="announcement",
                    position=0,
                )
            ],
            now=self.now.isoformat(),
        )

        # 1. Legacy all-NULL ordering across same-named categories merges them by channel name/ID.
        sync_guild_channels(
            self.conn,
            self.guild_id,
            [
                ChannelRecord(
                    channel_id="2010",
                    name="zebra-text",
                    kind="text",
                    category_id="100",
                    category_name="Community",
                ),
                ChannelRecord(
                    channel_id="2011",
                    name="alpha-news",
                    kind="announcement",
                    category_id="200",
                    category_name="Community",
                ),
                ChannelRecord(
                    channel_id="2012",
                    name="info-text",
                    kind="text",
                    category_id="300",
                    category_name="Info",
                ),
                ChannelRecord(
                    channel_id="2013",
                    name="aardvark-uncat",
                    kind="text",
                ),
                ChannelRecord(
                    channel_id="2014",
                    name="a-voice",
                    kind="voice",
                    category_id="100",
                    category_name="Community",
                ),
            ],
            now=self.now.isoformat(),
        )

        async def _dropdown_option_values() -> list[str]:
            async with self._client() as client:
                resp = await client.get("/reaction-roles/new")
            self.assertEqual(resp.status_code, 200)
            parser = _BoardChannelSelectParser()
            parser.feed(resp.text)
            return parser.values

        legacy_values = await _dropdown_option_values()
        self.assertEqual(legacy_values, ["2011", "2010", "2012", "2013"])
        self.assertNotIn("2014", legacy_values)
        self.assertNotIn("9991", legacy_values)

        # 2. Positioned ordering: uncategorized first, category_position order,
        # numeric ID tie-break (9 before 10), text/announcement present, voice/foreign absent.
        sync_guild_channels(
            self.conn,
            self.guild_id,
            [
                ChannelRecord(
                    channel_id="2012",
                    name="info-text",
                    kind="text",
                    category_id="300",
                    category_name="Info",
                    position=0,
                    category_position=2,
                ),
                ChannelRecord(
                    channel_id="2010",
                    name="zebra-text",
                    kind="text",
                    category_id="100",
                    category_name="Community",
                    position=0,
                    category_position=1,
                ),
                ChannelRecord(
                    channel_id="10",
                    name="alpha-tie",
                    kind="announcement",
                    category_id="200",
                    category_name="Community",
                    position=0,
                    category_position=0,
                ),
                ChannelRecord(
                    channel_id="9",
                    name="zeta-tie",
                    kind="text",
                    category_id="200",
                    category_name="Community",
                    position=0,
                    category_position=0,
                ),
                ChannelRecord(
                    channel_id="2013",
                    name="aardvark-uncat",
                    kind="text",
                    position=0,
                ),
                ChannelRecord(
                    channel_id="2014",
                    name="a-voice",
                    kind="voice",
                    category_id="200",
                    category_name="Community",
                    position=0,
                    category_position=0,
                ),
            ],
            now=self.now.isoformat(),
        )

        positioned_values = await _dropdown_option_values()
        self.assertEqual(positioned_values, ["2013", "9", "10", "2010", "2012"])
        self.assertNotIn("2014", positioned_values)
        self.assertNotIn("9991", positioned_values)

    def test_panel_reaction_roles_module_never_imports_discord(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import aibot.core.reaction_roles, aibot.panel.reaction_roles, aibot.panel.app; "
                    "assert 'discord' not in sys.modules, 'discord imported by panel'"
                ),
            ],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
