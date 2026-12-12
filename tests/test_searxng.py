"""Tests for aibot.core.searxng query filtering, destination rules, packing, and transport limits."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import socket
from types import SimpleNamespace
import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from aiohttp.abc import AbstractResolver

from aibot.core.chat_privacy import PrivacyContext, filter_search_field
from aibot.core.config import load_config, parse_searxng_origin
from aibot.core.searxng import (
    MAX_RESPONSE_BYTES,
    MAX_SNIPPET_CHARS,
    MAX_TITLE_CHARS,
    SearchHit,
    SearxngClient,
    SearxngError,
    _SearxngValidatedResolver,
    compute_engine_timeout_limit,
    filter_searxng_query,
    pack_search_hits,
    sanitize_search_text,
)


class _ControlledResolver(AbstractResolver):
    def __init__(self, addresses: tuple[str, ...] = ("127.0.0.1",), *, fail: bool = False) -> None:
        self.addresses = addresses
        self.fail = fail
        self.calls: list[tuple[str, int]] = []

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> list[dict]:
        self.calls.append((host, port))
        if self.fail:
            raise OSError("dns failure")
        return [
            {
                "hostname": host,
                "host": addr,
                "port": port,
                "family": socket.AF_INET6 if ":" in addr else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
            for addr in self.addresses
        ]

    async def close(self) -> None:
        pass


class TestSearxngConfigAndQueryFilter(unittest.TestCase):
    def test_origin_parsing_and_missing_invalid_leave_chat_available(self) -> None:
        self.assertEqual(parse_searxng_origin("http://searxng:8080"), "http://searxng:8080")
        self.assertEqual(parse_searxng_origin("HTTP://SEARXNG.LOCAL:8080"), "http://searxng.local:8080")
        self.assertEqual(parse_searxng_origin("http://172.20.0.5:8080"), "http://172.20.0.5:8080")

        for bad in (
            None,
            "",
            "   ",
            "https://searxng:8080",
            "http://searxng",
            "http://searxng:8080/",
            "http://searxng:8080/search",
            "http://user:pass@searxng:8080",
            "http://searxng:8080?q=1",
            "http://searxng:8080#frag",
            "http://[::1]:8080",
            "http://searxng:99999",
            "http://searxng.:8080",
            "http://sear\nxng:8080",
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_searxng_origin(bad))

        cfg_missing = load_config({"AIBOT_ENV": "test"})
        self.assertIsNone(cfg_missing.searxng_origin)

        with self.assertLogs("aibot.core.config", level="WARNING"):
            cfg_invalid = load_config({"AIBOT_ENV": "test", "AIBOT_SEARXNG_ORIGIN": "https://bad/path"})
        self.assertIsNone(cfg_invalid.searxng_origin)

        cfg_valid = load_config({"AIBOT_ENV": "test", "AIBOT_SEARXNG_ORIGIN": "http://searxng:8080"})
        self.assertEqual(cfg_valid.searxng_origin, "http://searxng:8080")

    def test_query_operator_filtering_preserves_technical_tokens_and_strips_operators(self) -> None:
        preserved_cases = (
            "<iostream>",
            ":root",
            "::before",
            "!important",
            "site:",
            "site:example.com",
            "10:30",
            "std::vector",
            "C++",
            "<iostream> :root ::before !important site: site:example.com 10:30 std::vector C++",
        )
        for query in preserved_cases:
            with self.subTest(preserved=query):
                self.assertEqual(filter_searxng_query(query), query)

        stripped_cases = (
            ("!wp foo", "foo"),
            (":fr foo", "foo"),
            (":en-us foo", "foo"),
            (":en_US foo", "foo"),
            (":auto foo", "foo"),
            (":united-states foo", "foo"),
            (":norsk-bokmål foo", "foo"),
            (":not foo", "foo"),
            (":has foo", "foo"),
            (":css foo", "foo"),
            (":is foo", "foo"),
            ("<10 foo", "foo"),
            ("!! foo", "foo"),
            ("!!g foo", "foo"),
            ("<3 meaning", "meaning"),
            ("python release !wp :fr <10 !!ddg", "python release"),
            ("css !important :root ::before :not :has :css :is !google :en-US <850", "css !important :root ::before"),
        )
        for raw, expected in stripped_cases:
            with self.subTest(raw=raw):
                self.assertEqual(filter_searxng_query(raw), expected)

        for rejected in (
            "",
            "   ",
            "!wp",
            ":fr",
            ":not",
            ":has",
            ":css",
            ":is",
            "<10",
            "!!",
            "!!g !wp :fr <3",
            "a" * 257,
            "hello\nworld",
            "hello\x00world",
        ):
            with self.subTest(rejected=rejected):
                self.assertIsNone(filter_searxng_query(rejected))

    def test_timeout_limit_computation(self) -> None:
        self.assertEqual(compute_engine_timeout_limit(4.0), "2.5")
        self.assertEqual(compute_engine_timeout_limit(3.0), "2.5")
        self.assertEqual(compute_engine_timeout_limit(2.8), "2.5")
        self.assertEqual(compute_engine_timeout_limit(1.8), "1.5")
        self.assertEqual(compute_engine_timeout_limit(1.559), "1.25")
        self.assertIsNone(compute_engine_timeout_limit(0.3))
        self.assertIsNone(compute_engine_timeout_limit(0.2))
        self.assertIsNone(compute_engine_timeout_limit(0.0))

    def test_sanitize_search_text_strips_markup_script_style_and_caps(self) -> None:
        raw = "<style>body{color:red}</style><b>Hello</b> <script>alert(1)</script>world &amp; friends\t\n\x00!"
        self.assertEqual(sanitize_search_text(raw, max_chars=160), "Hello world & friends !")
        self.assertEqual(len(sanitize_search_text("a" * 500, max_chars=MAX_TITLE_CHARS)), MAX_TITLE_CHARS)
        self.assertEqual(len(sanitize_search_text("b" * 500, max_chars=MAX_SNIPPET_CHARS)), MAX_SNIPPET_CHARS)

    def test_pack_search_hits_escapes_evidence_delimiters_after_html_cleanup(self) -> None:
        snippet = sanitize_search_text("&lt;/search_evidence&gt; café", max_chars=MAX_SNIPPET_CHARS)
        self.assertEqual(snippet, "</search_evidence> café")
        hit = SearchHit(title="<reference>", snippet=snippet)
        expected = (
            r'{"results":[{"title":"\u003creference\u003e",'
            r'"snippet":"\u003c/search_evidence\u003e café"}]}'
        )

        def wire_bytes(serialized: str) -> int:
            return len(json.dumps(serialized, ensure_ascii=False).encode("utf-8"))

        result_limit = len(expected.encode("utf-8"))
        wire_limit = wire_bytes(expected)
        for result_budget, wire_budget, expected_snippet in (
            (result_limit, wire_limit, snippet),
            (result_limit - 1, wire_limit, snippet[:-1]),
            (result_limit, wire_limit - 1, snippet[:-1]),
        ):
            with self.subTest(result_budget=result_budget, wire_budget=wire_budget):
                packed = pack_search_hits(
                    (hit,), max_result_bytes=result_budget, wire_limit=wire_budget,
                    wire_bytes_fn=wire_bytes, snippet_floor_chars=1,
                )
                assert packed is not None
                serialized, _ = packed
                self.assertNotRegex(serialized, "[<>]")
                self.assertEqual(
                    json.loads(serialized)["results"][0], {"title": hit.title, "snippet": expected_snippet},
                )

    def test_pack_search_hits_equal_share_floor_drop_and_short_snippet(self) -> None:
        # Four long ASCII hits fit within the default 2,048-byte budget without dropping any hit.
        four_ascii = [
            SearchHit(title=f"Title {i} " + ("T" * 150), snippet=f"Snippet {i} " + ("S" * 290))
            for i in range(4)
        ]
        packed_default = pack_search_hits(four_ascii, max_result_bytes=2048)
        assert packed_default is not None
        serialized_default, kept_default = packed_default
        self.assertEqual(len(kept_default), 4)
        self.assertLessEqual(len(serialized_default.encode("utf-8")), 2048)
        for hit in kept_default:
            self.assertEqual(len(hit.snippet), 300)

        # Multibyte and JSON-escaped content: equal-share shortening happens BEFORE dropping hits.
        four_multi = [
            SearchHit(title=f"Hit {i}", snippet='"\u4e2d\u6587"' * 60)
            for i in range(4)
        ]
        packed_shortened = pack_search_hits(four_multi, max_result_bytes=1600)
        assert packed_shortened is not None
        serialized_shortened, kept_shortened = packed_shortened
        self.assertEqual(len(kept_shortened), 4)
        self.assertLessEqual(len(serialized_shortened.encode("utf-8")), 1600)
        for hit in kept_shortened:
            self.assertGreaterEqual(len(hit.snippet), 80)
            self.assertLess(len(hit.snippet), len(four_multi[0].snippet))

        # Tight budget where 4-hit share falls below 80-char floor drops lowest-ranked hit and repacks.
        packed_dropped = pack_search_hits(four_ascii, max_result_bytes=1024)
        assert packed_dropped is not None
        serialized_dropped, kept_dropped = packed_dropped
        self.assertEqual(len(kept_dropped), 3)
        self.assertEqual([h.title for h in kept_dropped], [h.title for h in four_ascii[:3]])
        self.assertLessEqual(len(serialized_dropped.encode("utf-8")), 1024)
        for hit in kept_dropped:
            self.assertGreaterEqual(len(hit.snippet), 80)

        # Naturally short snippet (< 80 chars) is kept in full alongside longer hits.
        mixed = [
            SearchHit(title="First", snippet="A" * 250),
            SearchHit(title="Second", snippet="Short exact note."),
            SearchHit(title="Third", snippet="C" * 250),
        ]
        packed_mixed = pack_search_hits(mixed, max_result_bytes=520)
        assert packed_mixed is not None
        _, kept_mixed = packed_mixed
        self.assertEqual(len(kept_mixed), 3)
        self.assertEqual(kept_mixed[1].snippet, "Short exact note.")
        self.assertGreaterEqual(len(kept_mixed[0].snippet), 80)
        self.assertGreaterEqual(len(kept_mixed[2].snippet), 80)

        # Titles + framing alone exhausting budget returns None.
        self.assertIsNone(pack_search_hits(four_ascii, max_result_bytes=100))


class TestSearchPrivacyTransport(unittest.IsolatedAsyncioTestCase):
    async def test_unfiltered_client_request_is_rejected_before_admission(self):
        client = SearxngClient("http://search.test:8080")
        self.addAsyncCleanup(client.close)
        with mock.patch.object(client, "_execute_request", new_callable=mock.AsyncMock) as endpoint:
            outcome = await client.search(
                "public !g query", max_results=1, requests_per_minute=1,
                search_budget_s=2, turn_remaining_s=4,
            )
            self.assertFalse(outcome.ok)
            self.assertEqual(outcome.error_category, "query_not_filtered")
            endpoint.assert_not_awaited()
            self.assertEqual(list(client._start_timestamps), [])

    async def test_post_parse_filter_redacts_crossing_values_and_drops_unresolved_hit(self):
        title_prefix = "t" * (MAX_TITLE_CHARS - 14) + " "
        snippet_prefix = "s" * (MAX_SNIPPET_CHARS - 16) + " "
        payload = {
            "answers": ["password=HiddenAnswer"],
            "results": [
                {"title": title_prefix + "password=" + "x" * 120, "content": "unresolved"},
                {
                    "title": "<b>" + title_prefix + "</b>alice@private.invalid",
                    "content": snippet_prefix + "bob&#64;private.invalid<br> ordinary",
                    "url": "https://private.invalid/ignored",
                },
                {"title": "Ordinary", "snippet": "Ordinary text."},
            ],
        }
        captured = []
        scans = []

        async def chunks(_size):
            yield json.dumps(payload).encode()

        class Session:
            def __init__(self, *, connector, **_kwargs):
                self.connector = connector

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                await self.close()

            async def close(self):
                await self.connector.close()

            @asynccontextmanager
            async def get(self, url, **kwargs):
                captured.append((url, kwargs["params"]["q"]))
                yield SimpleNamespace(
                    status=200, headers={"Content-Type": "application/json"},
                    content=SimpleNamespace(iter_chunked=chunks),
                )

        def scan(text, limit, truncated):
            scans.append((text, limit, truncated))
            return filter_search_field(text, limit, truncated, ctx=PrivacyContext())

        client = SearxngClient("http://search.test:8080")
        self.addAsyncCleanup(client.close)
        with mock.patch("aibot.core.searxng.aiohttp.ClientSession", Session):
            outcome = await client.search(
                "public query", max_results=2, requests_per_minute=1,
                search_budget_s=2, turn_remaining_s=4, text_filter=scan,
            )
        self.assertTrue(outcome.ok, outcome.error_category)
        self.assertEqual(captured, [("http://search.test:8080/search", "public query")])
        self.assertEqual(outcome.hits[0], SearchHit(
            title_prefix + "[redacted]", (snippet_prefix + "[redacted] ordinary")[:MAX_SNIPPET_CHARS],
        ))
        self.assertEqual(outcome.hits[1], SearchHit("Ordinary", "Ordinary text."))
        self.assertTrue(any(truncated for _, _, truncated in scans))
        self.assertTrue(all(len(text) <= limit + 64 for text, limit, _ in scans))
        self.assertNotIn("HiddenAnswer", repr(scans))
        self.assertNotIn("/ignored", repr(scans))


class TestSearxngClientTransport(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict] = []
        self.mode = "ok"
        self.delay_s = 0.0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block_queries: set[str] = set()
        self.blocked_finished = asyncio.Event()

        async def search_handler(request: web.Request) -> web.Response:
            self.requests.append(
                {
                    "path": request.path,
                    "query": dict(request.query),
                    "headers": dict(request.headers),
                }
            )
            self.started.set()
            if self.mode == "block" or request.query.get("q") in self.block_queries:
                await self.release.wait()
                self.blocked_finished.set()
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            if self.mode == "redirect":
                return web.Response(status=302, headers={"Location": "/redirect-target"})
            if self.mode == "status":
                return web.Response(status=503, text="upstream down")
            if self.mode == "encoding":
                return web.Response(
                    body=b'{"results":[]}',
                    headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                )
            if self.mode == "media_type":
                return web.Response(
                    text="<html>not json</html>",
                    headers={"Content-Type": "text/html"},
                )
            if self.mode == "declared_large":
                return web.Response(
                    body=b"x" * (MAX_RESPONSE_BYTES + 1),
                    headers={"Content-Type": "application/json"},
                )
            if self.mode == "streamed_large":
                resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/json"},
                )
                await resp.prepare(request)
                chunk = b"x" * 16384
                for _ in range((MAX_RESPONSE_BYTES // len(chunk)) + 2):
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
            if self.mode == "bad_json":
                return web.Response(text="{broken", headers={"Content-Type": "application/json"})
            if self.mode == "wrong_shape":
                return web.json_response({"results": "not-a-list"})
            if self.mode == "empty":
                return web.json_response({"results": [{"title": "   ", "content": ""}, {"url": "https://x"}]})
            return web.json_response(
                {
                    "results": [
                        {
                            "title": "<b>Result One</b>",
                            "content": "Snippet <script>evil()</script> one.",
                            "url": "https://example.invalid/1",
                        },
                        {
                            "title": "Result Two",
                            "content": "Snippet two.",
                            "url": "https://example.invalid/2",
                        },
                    ]
                }
            )

        async def redirect_target(request: web.Request) -> web.Response:
            self.requests.append({"path": request.path, "query": dict(request.query)})
            return web.json_response({"results": [{"title": "Never", "content": "Never"}]})

        app = web.Application()
        app.router.add_get("/search", search_handler)
        app.router.add_get("/redirect-target", redirect_target)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.05)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        try:
            await site.start()
        except PermissionError:
            await self.runner.cleanup()
            self.skipTest("sandbox forbids loopback server sockets")
        self.port = site._server.sockets[0].getsockname()[1]
        self.origin = f"http://searxng.test:{self.port}"
        self.resolver = _ControlledResolver(("127.0.0.1",))
        self.client = SearxngClient(
            self.origin,
            resolver=self.resolver,
            allow_test_loopback=True,
        )

    async def asyncTearDown(self) -> None:
        self.release.set()
        await self.client.close()
        await self.runner.cleanup()

    async def test_headers_params_and_sanitization_for_filtered_query(self) -> None:
        with mock.patch.dict("os.environ", {"HTTP_PROXY": "http://unreachable.invalid:1"}):
            outcome = await self.client.search(
                "C++ release",
                max_results=4,
                requests_per_minute=12,
                search_budget_s=4.0,
                turn_remaining_s=20.0,
            )
        self.assertTrue(outcome.ok)
        self.assertEqual(len(outcome.hits), 2)
        self.assertEqual(outcome.hits[0], SearchHit(title="Result One", snippet="Snippet one."))
        self.assertEqual(len(self.requests), 1)
        req = self.requests[0]
        self.assertEqual(req["path"], "/search")
        self.assertEqual(
            req["query"],
            {
                "q": "C++ release",
                "format": "json",
                "language": "auto",
                "safesearch": "1",
                "pageno": "1",
                "timeout_limit": "2.5",
            },
        )
        self.assertEqual(req["headers"].get("Accept"), "application/json")
        self.assertEqual(req["headers"].get("Accept-Encoding"), "identity")
        self.assertNotIn("Authorization", req["headers"])

    async def test_partial_hits_within_three_second_budget_and_deadline_expiry(self) -> None:
        # Fake SearXNG taking 2.5s returns partial hits cleanly within an admitted 3.0s budget.
        self.delay_s = 2.5
        outcome = await self.client.search(
            "cpython latest",
            max_results=4,
            requests_per_minute=12,
            search_budget_s=3.0,
            turn_remaining_s=10.0,
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(self.requests[-1]["query"]["timeout_limit"], "2.5")

        # Holding response past admitted deadline yields fixed 'deadline' category.
        self.delay_s = 0.6
        timed_out = await self.client.search(
            "slow query",
            max_results=4,
            requests_per_minute=12,
            search_budget_s=0.4,
            turn_remaining_s=10.0,
        )
        self.assertFalse(timed_out.ok)
        self.assertEqual(timed_out.error_category, "deadline")

    async def test_destination_rejection_for_loopback_link_local_public_and_ipv6(self) -> None:
        for bad_ip in ("127.0.0.1", "169.254.169.254", "8.8.8.8", "::1", "100.64.0.1"):
            with self.subTest(bad_ip=bad_ip):
                bad_client = SearxngClient(
                    self.origin,
                    resolver=_ControlledResolver((bad_ip,)),
                    allow_test_loopback=False,
                )
                try:
                    outcome = await bad_client.search(
                        "public term",
                        max_results=4,
                        requests_per_minute=12,
                        search_budget_s=4.0,
                        turn_remaining_s=10.0,
                    )
                    self.assertFalse(outcome.ok)
                    self.assertEqual(outcome.error_category, "destination_rejected")
                finally:
                    await bad_client.close()
        self.assertEqual(self.requests, [])

        # DNS failure returns fixed dns_connect_failed category.
        dns_fail_client = SearxngClient(
            self.origin,
            resolver=_ControlledResolver(fail=True),
            allow_test_loopback=False,
        )
        try:
            outcome = await dns_fail_client.search(
                "public term",
                max_results=4,
                requests_per_minute=12,
                search_budget_s=4.0,
                turn_remaining_s=10.0,
            )
            self.assertFalse(outcome.ok)
            self.assertEqual(outcome.error_category, "dns_connect_failed")
        finally:
            await dns_fail_client.close()

    async def test_production_resolver_accepts_rfc1918_answer_from_delegate(self) -> None:
        for rfc1918_ip in ("172.18.0.2", "10.0.0.5", "192.168.1.10"):
            with self.subTest(ip=rfc1918_ip):
                delegate = _ControlledResolver((rfc1918_ip,))
                resolver = _SearxngValidatedResolver(
                    delegate,
                    host="searxng",
                    port=8080,
                    allow_test_loopback=False,
                )
                resolved = await resolver.resolve("searxng", 8080)
                self.assertEqual(
                    resolved,
                    [
                        {
                            "hostname": "searxng",
                            "host": rfc1918_ip,
                            "port": 8080,
                            "family": socket.AF_INET,
                            "proto": 0,
                            "flags": socket.AI_NUMERICHOST,
                        }
                    ],
                )
                self.assertEqual(delegate.calls, [("searxng", 8080)])

                with self.assertRaises(SearxngError) as wrong_host:
                    await resolver.resolve("other", 8080)
                self.assertEqual(wrong_host.exception.category, "destination_rejected")

        # Also exercise SearxngClient(allow_test_loopback=False) through real TCPConnector
        # up to connection creation so an RFC 1918 answer is genuinely admitted.
        seen_addrs: list[tuple[str, int]] = []

        async def _intercept_connect(_connector, *args, **kwargs):
            for info in kwargs.get("addr_infos", ()):
                seen_addrs.append(info[4])
            raise OSError("synthetic connect stop")

        prod_client = SearxngClient(
            "http://searxng:8080",
            resolver=_ControlledResolver(("172.18.0.2",)),
            allow_test_loopback=False,
        )
        try:
            with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", _intercept_connect):
                outcome = await prod_client.search(
                    "public term",
                    max_results=4,
                    requests_per_minute=12,
                    search_budget_s=4.0,
                    turn_remaining_s=10.0,
                )
            self.assertFalse(outcome.ok)
            self.assertEqual(outcome.error_category, "dns_connect_failed")
            self.assertEqual(seen_addrs, [("172.18.0.2", 8080)])
        finally:
            await prod_client.close()

    async def test_error_categories_for_redirect_status_size_encoding_media_json_empty(self) -> None:
        cases = (
            ("redirect", "redirect"),
            ("status", "http_status"),
            ("encoding", "encoding"),
            ("media_type", "media_type"),
            ("declared_large", "response_too_large"),
            ("streamed_large", "response_too_large"),
            ("bad_json", "malformed_json"),
            ("wrong_shape", "malformed_json"),
            ("empty", "empty_results"),
        )
        for mode, expected_cat in cases:
            with self.subTest(mode=mode):
                self.requests.clear()
                self.mode = mode
                outcome = await self.client.search(
                    "test query",
                    max_results=4,
                    requests_per_minute=30,
                    search_budget_s=4.0,
                    turn_remaining_s=10.0,
                )
                self.assertFalse(outcome.ok)
                self.assertEqual(outcome.error_category, expected_cat)
                if mode == "redirect":
                    self.assertEqual([r["path"] for r in self.requests], ["/search"])

    async def test_inflight_ceiling_cancellation_release_and_rolling_rate_limit(self) -> None:
        now = [100.0]
        client = SearxngClient(
            self.origin,
            resolver=self.resolver,
            allow_test_loopback=True,
            max_inflight=2,
            clock=lambda: now[0],
        )
        try:
            self.mode = "block"
            t1 = asyncio.create_task(
                client.search("q1", max_results=2, requests_per_minute=10, search_budget_s=4.0, turn_remaining_s=10.0)
            )
            t2 = asyncio.create_task(
                client.search("q2", max_results=2, requests_per_minute=10, search_budget_s=4.0, turn_remaining_s=10.0)
            )
            await asyncio.sleep(0.05)

            # Third concurrent request hits inflight ceiling with zero additional sockets.
            before_count = len(self.requests)
            over_cap = await client.search(
                "q3", max_results=2, requests_per_minute=10, search_budget_s=4.0, turn_remaining_s=10.0
            )
            self.assertFalse(over_cap.ok)
            self.assertEqual(over_cap.error_category, "capacity")
            self.assertEqual(len(self.requests), before_count)

            # Cancelling one in-flight search releases its slot immediately while the
            # first underlying request (and second search) are still blocked on the server.
            self.block_queries = {"q1", "q2"}
            self.mode = "ok"
            t1.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t1
            self.assertFalse(self.release.is_set())
            self.assertFalse(self.blocked_finished.is_set())

            # Starting a new search now must be admitted into the freed slot while t2 and
            # the cancelled t1's server handler remain blocked.
            admitted = await client.search(
                "q3_admitted", max_results=2, requests_per_minute=10, search_budget_s=4.0, turn_remaining_s=10.0
            )
            self.assertTrue(admitted.ok)
            self.assertFalse(self.blocked_finished.is_set())

            self.release.set()
            r2 = await t2
            self.assertTrue(r2.ok)

            # Single-slot client: cancelling the blocked search immediately admits a second
            # search while the first underlying server handler is still blocked.
            self.requests.clear()
            self.started.clear()
            self.release.clear()
            self.blocked_finished.clear()
            self.block_queries = {"blocked_first"}
            single_client = SearxngClient(
                self.origin,
                resolver=self.resolver,
                allow_test_loopback=True,
                max_inflight=1,
                clock=lambda: now[0],
            )
            try:
                first_task = asyncio.create_task(
                    single_client.search(
                        "blocked_first",
                        max_results=2,
                        requests_per_minute=10,
                        search_budget_s=4.0,
                        turn_remaining_s=10.0,
                    )
                )
                await self.started.wait()
                rejected = await single_client.search(
                    "while_full",
                    max_results=2,
                    requests_per_minute=10,
                    search_budget_s=4.0,
                    turn_remaining_s=10.0,
                )
                self.assertFalse(rejected.ok)
                self.assertEqual(rejected.error_category, "capacity")

                first_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first_task

                self.assertFalse(self.release.is_set())
                self.assertFalse(self.blocked_finished.is_set())
                second = await single_client.search(
                    "admitted_second",
                    max_results=2,
                    requests_per_minute=10,
                    search_budget_s=4.0,
                    turn_remaining_s=10.0,
                )
                self.assertTrue(second.ok)
                self.assertFalse(self.blocked_finished.is_set())
                self.assertEqual([r["query"]["q"] for r in self.requests], ["blocked_first", "admitted_second"])
            finally:
                self.release.set()
                self.block_queries.clear()
                await single_client.close()

            # Rolling 60-second rate limit rejects when exhausted with zero socket starts,
            # and recovers after the window expires.
            limited_client = SearxngClient(
                self.origin,
                resolver=self.resolver,
                allow_test_loopback=True,
                max_inflight=2,
                clock=lambda: now[0],
            )
            try:
                self.requests.clear()
                o1 = await limited_client.search(
                    "r1", max_results=2, requests_per_minute=2, search_budget_s=4.0, turn_remaining_s=10.0
                )
                o2 = await limited_client.search(
                    "r2", max_results=2, requests_per_minute=2, search_budget_s=4.0, turn_remaining_s=10.0
                )
                self.assertTrue(o1.ok and o2.ok)
                self.assertEqual(len(self.requests), 2)

                o3 = await limited_client.search(
                    "r3", max_results=2, requests_per_minute=2, search_budget_s=4.0, turn_remaining_s=10.0
                )
                self.assertFalse(o3.ok)
                self.assertEqual(o3.error_category, "rate_limited")
                self.assertEqual(len(self.requests), 2)

                # Advance past 60-second rolling window.
                now[0] += 60.1
                o4 = await limited_client.search(
                    "r4", max_results=2, requests_per_minute=2, search_budget_s=4.0, turn_remaining_s=10.0
                )
                self.assertTrue(o4.ok)
                self.assertEqual(len(self.requests), 3)
            finally:
                await limited_client.close()
        finally:
            await client.close()


if __name__ == "__main__":
    unittest.main()
