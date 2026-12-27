"""Black-box cookie isolation tests for multiple panel stacks sharing a hostname."""

from __future__ import annotations

from http.cookiejar import CookieJar
from http.cookies import SimpleCookie
from pathlib import Path
import re
import tempfile
import unittest

try:
    import httpx
    from aibot.panel.app import connect_panel, create_app

    HAS_PANEL_DEPS = True
except ModuleNotFoundError:
    HAS_PANEL_DEPS = False

from aibot.core.config import Config
from aibot.core.migrate import migrate
from aibot.core.registry import MANIFESTS, seed_features


def _extract_csrf(html_text: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if not match:
        raise AssertionError("csrf_token hidden input not found in HTML")
    return match.group(1)


def _set_cookie_names(headers: httpx.Headers, *, include_deleted: bool = False) -> list[str]:
    names: list[str] = []
    for raw in headers.get_list("set-cookie"):
        parsed = SimpleCookie()
        parsed.load(raw)
        for name, morsel in parsed.items():
            max_age = morsel.get("max-age", "")
            is_deleted = max_age == "0" or morsel.value == ""
            if include_deleted or not is_deleted:
                names.append(name)
    return names


@unittest.skipUnless(HAS_PANEL_DEPS, "panel dependencies are not installed")
class TestPanelStackCookies(unittest.IsolatedAsyncioTestCase):
    async def _run_two_stack_flow(self, *, env: str, scheme: str) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_a = root / "stack_a.db"
            db_b = root / "stack_b.db"
            conn_a = connect_panel(db_a)
            conn_b = connect_panel(db_b)
            try:
                for conn in (conn_a, conn_b):
                    migrate(conn)
                    seed_features(conn, MANIFESTS)

                cfg_a = Config(
                    env=env,
                    db_path=db_a,
                    guild_id=None,
                    discord_token=None,
                    log_level="WARNING",
                    session_secret=None,
                )
                cfg_b = Config(
                    env=env,
                    db_path=db_b,
                    guild_id=None,
                    discord_token=None,
                    log_level="WARNING",
                    session_secret=None,
                )
                app_a = create_app(cfg_a, conn_a)
                app_b = create_app(cfg_b, conn_b)

                shared_jar = CookieJar()
                shared_cookies = httpx.Cookies(shared_jar)

                async with (
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app_a),
                        base_url=f"{scheme}://panel.example:8080",
                        cookies=shared_cookies,
                    ) as client_a,
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app_b),
                        base_url=f"{scheme}://panel.example:8082",
                        cookies=shared_cookies,
                    ) as client_b,
                ):
                    # Visit both setup pages before submitting either form.
                    setup_a = await client_a.get("/setup", follow_redirects=False)
                    setup_b = await client_b.get("/setup", follow_redirects=False)
                    self.assertEqual(setup_a.status_code, 200)
                    self.assertEqual(setup_b.status_code, 200)

                    setup_names_a = _set_cookie_names(setup_a.headers)
                    setup_names_b = _set_cookie_names(setup_b.headers)
                    self.assertEqual(len(setup_names_a), 1)
                    self.assertEqual(len(setup_names_b), 1)
                    self.assertNotEqual(setup_names_a[0], setup_names_b[0])

                    csrf_a = _extract_csrf(setup_a.text)
                    csrf_b = _extract_csrf(setup_b.text)

                    # Submit each stack's original setup CSRF token using the shared jar.
                    done_a = await client_a.post(
                        "/setup",
                        data={
                            "csrf_token": csrf_a,
                            "password": "stack-a-admin-password-1",
                            "confirm": "stack-a-admin-password-1",
                        },
                        follow_redirects=False,
                    )
                    done_b = await client_b.post(
                        "/setup",
                        data={
                            "csrf_token": csrf_b,
                            "password": "stack-b-admin-password-2",
                            "confirm": "stack-b-admin-password-2",
                        },
                        follow_redirects=False,
                    )
                    self.assertEqual(done_a.status_code, 303)
                    self.assertEqual(done_b.status_code, 303)
                    self.assertEqual(done_a.headers["location"], "/?notice=setup-complete")
                    self.assertEqual(done_b.headers["location"], "/?notice=setup-complete")

                    sess_names_a = _set_cookie_names(done_a.headers)
                    sess_names_b = _set_cookie_names(done_b.headers)
                    self.assertEqual(len(sess_names_a), 1)
                    self.assertEqual(len(sess_names_b), 1)
                    self.assertNotEqual(sess_names_a[0], sess_names_b[0])
                    self.assertIn(
                        setup_names_a[0],
                        _set_cookie_names(done_a.headers, include_deleted=True),
                    )
                    self.assertNotIn(setup_names_a[0], sess_names_a)
                    self.assertIn(
                        setup_names_b[0],
                        _set_cookie_names(done_b.headers, include_deleted=True),
                    )
                    self.assertNotIn(setup_names_b[0], sess_names_b)
                    if env == "prod":
                        self.assertTrue(sess_names_a[0].startswith("__Host-aibot_session_"))
                        self.assertTrue(sess_names_b[0].startswith("__Host-aibot_session_"))

                    # Both stacks remain authenticated simultaneously via the shared jar.
                    self.assertEqual((await client_a.get("/api/status")).status_code, 200)
                    self.assertEqual((await client_b.get("/api/status")).status_code, 200)

                    # Logging out of stack A does not disturb stack B's session.
                    dash_a = await client_a.get("/")
                    self.assertEqual(dash_a.status_code, 200)
                    logout_csrf_a = _extract_csrf(dash_a.text)
                    logout_a = await client_a.post(
                        "/logout",
                        data={"csrf_token": logout_csrf_a},
                        follow_redirects=False,
                    )
                    self.assertEqual(logout_a.status_code, 303)
                    self.assertEqual(_set_cookie_names(logout_a.headers), [])
                    self.assertEqual(
                        _set_cookie_names(logout_a.headers, include_deleted=True),
                        [sess_names_a[0]],
                    )

                    self.assertEqual((await client_a.get("/api/status")).status_code, 401)
                    self.assertEqual((await client_b.get("/api/status")).status_code, 200)
            finally:
                conn_a.close()
                conn_b.close()

    async def test_two_stacks_share_a_host_without_clobbering_cookies(self) -> None:
        await self._run_two_stack_flow(env="prod", scheme="https")

    async def test_two_stacks_share_a_host_http_non_prod_without_clobbering_cookies(
        self,
    ) -> None:
        await self._run_two_stack_flow(env="test", scheme="http")


if __name__ == "__main__":
    unittest.main()
