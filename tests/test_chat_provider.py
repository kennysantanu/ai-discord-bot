"""Defensive provider tests use only controlled resolvers and loopback servers."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import ssl
import tempfile
import unittest
from unittest import mock

from aibot.core.config import Config, Secret

try:
    import aiohttp
    from aiohttp import web
    from aiohttp.abc import AbstractResolver
    from aibot.core.chat_provider import (
        ChatMessage, ChatProvider, ChatProviderError, MAX_MESSAGE_BYTES, MAX_RESPONSE_BYTES,
        PROBE_PROMPT, SYSTEM_INSTRUCTION, _ValidatedResolver, build_mention_messages,
    )
    HAS_AIOHTTP = True
except ModuleNotFoundError:
    HAS_AIOHTTP = False
    AbstractResolver = object


class ControlledResolver(AbstractResolver):
    def __init__(self, addresses: tuple[str, ...] = ("127.0.0.1",)) -> None:
        self.addresses = addresses
        self.calls: list[tuple[str, int]] = []

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> list[dict]:
        self.calls.append((host, port))
        return [
            {"hostname": host, "host": address, "port": port,
             "family": socket.AF_INET6 if ":" in address else socket.AF_INET,
             "proto": 0, "flags": socket.AI_NUMERICHOST}
            for address in self.addresses
        ]

    async def close(self) -> None:
        pass


def _msg(text: str = "hi") -> list[ChatMessage]:
    return [ChatMessage("user", text)]


@unittest.skipUnless(HAS_AIOHTTP, "aiohttp is not installed")
class TestChatProvider(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict] = []
        self.mode = "ok"
        self.started = asyncio.Event()
        self.release = asyncio.Event()

        async def endpoint(request: web.Request) -> web.Response:
            self.requests.append({
                "path": request.path,
                "headers": dict(request.headers),
                "json": await request.json(),
            })
            self.started.set()
            if self.mode == "block":
                await self.release.wait()
            if self.mode == "slow":
                await asyncio.sleep(0.15)
            if self.mode == "redirect":
                return web.Response(status=302, headers={"Location": "/redirect-target"})
            if self.mode == "status":
                return web.Response(status=500, text="CANDIDATE_KEY provider secret body")
            if self.mode == "large":
                return web.Response(body=b"x" * (MAX_RESPONSE_BYTES + 1))
            if self.mode == "compressed":
                return web.Response(body=b"not-a-compressed-payload", headers={"Content-Encoding": "gzip"})
            if self.mode == "bad_json":
                return web.Response(text="provider secret body")
            if self.mode == "wrong_shape":
                return web.json_response({"choices": [{"message": {"content": [{"text": "bad"}]}}]})
            if self.mode == "empty":
                return web.json_response({"choices": [{"message": {"content": " "}}]})
            text = "x" * 5000 if self.mode == "long_output" else "hello @everyone <@123>"
            return web.json_response({"choices": [{"message": {"content": text}}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", endpoint)
        app.router.add_post("/redirect-target", endpoint)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.05)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        try:
            await site.start()
        except PermissionError:
            await self.runner.cleanup()
            self.skipTest("sandbox forbids loopback server sockets; rerun socket tests on an unrestricted local host")
        self.port = site._server.sockets[0].getsockname()[1]
        self.origin = f"http://arky.test:{self.port}"
        self.base = self.origin + "/v1"
        self.config = Config(
            env="test", db_path=Path("unused-test-provider.db"), guild_id=1,
            discord_token=None, log_level="WARNING", chat_local_origin=self.origin,
            chat_local_ip="127.0.0.1",
        )
        self.resolver = ControlledResolver()
        self.provider = ChatProvider(self.config, resolver=self.resolver)

    async def asyncTearDown(self) -> None:
        self.release.set()
        await self.provider.close()
        await self.runner.cleanup()

    async def test_real_connector_uses_validated_address_and_fixed_request_shape(self) -> None:
        with mock.patch.dict("os.environ", {"HTTP_PROXY": "http://unreachable.invalid:1"}):
            result = await self.provider.complete(
                self.base, "test-model", None, build_mention_messages("current text"),
            )
        self.assertEqual(result, "hello @everyone <@123>")
        self.assertEqual(self.resolver.calls, [("arky.test", self.port)])
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertNotIn("Authorization", request["headers"])
        self.assertNotIn("x-opencode-session", {k.lower() for k in request["headers"]})
        self.assertNotEqual(request["headers"].get("User-Agent"), "ai-discord-bot/1.0")
        self.assertEqual(request["headers"]["Host"], f"arky.test:{self.port}")
        self.assertEqual(request["json"], {
            "model": "test-model", "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": "current text"},
            ], "stream": False, "max_tokens": 512,
        })

    async def test_https_hostname_verification_with_ephemeral_certificate(self) -> None:
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
            from cryptography.x509.oid import NameOID
        except ModuleNotFoundError:
            self.skipTest("cryptography is needed for the isolated TLS fixture")
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "arky.test")])
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("arky.test")]), critical=False)
            .sign(key, hashes.SHA256())
        )
        with tempfile.TemporaryDirectory() as tmp:
            cert_path, key_path = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
            cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
            key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
            server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_tls.load_cert_chain(cert_path, key_path)
            client_tls = ssl.create_default_context(cafile=str(cert_path))

            async def endpoint(request):
                self.requests.append({"path": request.path, "json": await request.json()})
                return web.json_response({"choices": [{"message": {"content": "tls ok"}}]})

            app = web.Application()
            app.router.add_post("/v1/chat/completions", endpoint)
            runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.05)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_tls)
            await site.start()
            tls_port = site._server.sockets[0].getsockname()[1]
            provider = ChatProvider(self.config, resolver=ControlledResolver(("8.8.8.8",)))
            original_connect = aiohttp.TCPConnector._wrap_create_connection

            async def connect_owned_fixture(connector, *args, **kwargs):
                self.assertEqual(kwargs["addr_infos"][0][4][0], "8.8.8.8")
                kwargs["addr_infos"] = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", tls_port))]
                return await original_connect(connector, *args, **kwargs)

            try:
                with mock.patch.object(aiohttp.TCPConnector, "_get_ssl_context", return_value=client_tls):
                    with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", connect_owned_fixture):
                        self.assertEqual(await provider.complete("https://arky.test:8443/v1", "m", None, _msg()), "tls ok")
                        with self.assertRaises(ChatProviderError):
                            await provider.complete("https://wrong.test:8443/v1", "m", None, _msg())
                self.assertEqual(len(self.requests), 1)
                self.assertTrue(client_tls.check_hostname)
                self.assertEqual(client_tls.verify_mode, ssl.CERT_REQUIRED)
            finally:
                await provider.close()
                await runner.cleanup()

    async def test_probe_uses_same_transport_and_fixed_nonprivate_prompt(self) -> None:
        await self.provider.probe(self.base, "probe-model", None)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["json"], {
            "model": "probe-model",
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": PROBE_PROMPT},
            ],
            "stream": False,
            "max_tokens": 512,
        })

    async def test_every_call_resolves_again_and_rebinding_is_rejected(self) -> None:
        await self.provider.complete(self.base, "m", None, _msg("first"))
        self.resolver.addresses = ("127.0.0.2",)
        with self.assertRaises(ChatProviderError):
            await self.provider.complete(self.base, "m", None, _msg("second"))
        self.assertEqual(len(self.resolver.calls), 2)
        self.assertEqual(len(self.requests), 1)

    async def test_mixed_local_dns_answers_fail_before_any_connection(self) -> None:
        self.resolver.addresses = ("127.0.0.1", "127.0.0.2")
        with self.assertRaises(ChatProviderError):
            await self.provider.complete(self.base, "m", None, _msg("hello"))
        self.assertEqual(self.requests, [])

    async def test_local_http_requires_exact_origin_and_rejects_all_credentials(self) -> None:
        for url, key in (
            (self.base, Secret("CANDIDATE_KEY")),
            (self.base, Secret("")),
            (self.base.replace("arky.test", "other.test"), None),
            (self.base.replace(str(self.port), str(self.port + 1)), None),
            (self.base.replace("arky.test", "127.0.0.1"), None),
        ):
            with self.subTest(url=url, has_key=key is not None):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete(url, "m", key, _msg("hello"))
                self.assertNotIn("CANDIDATE_KEY", str(cm.exception))
        self.assertEqual(self.resolver.calls, [])
        self.assertEqual(self.requests, [])

    async def test_ip_literal_validated_even_when_connector_skips_resolver(self) -> None:
        literal_origin = f"http://127.0.0.1:{self.port}"
        config = Config(
            env="test", db_path=Path("unused"), guild_id=1, discord_token=None,
            log_level="WARNING", chat_local_origin=literal_origin, chat_local_ip="127.0.0.2",
        )
        provider = ChatProvider(config, resolver=self.resolver)
        try:
            with self.assertRaises(ChatProviderError):
                await provider.complete(literal_origin + "/v1", "m", None, _msg())
            self.assertEqual(self.requests, [])
            self.assertEqual(self.resolver.calls, [])
        finally:
            await provider.close()

    async def test_allowed_local_literal_connects_without_resolving(self) -> None:
        literal_origin = f"http://127.0.0.1:{self.port}"
        config = Config(
            env="test", db_path=Path("unused"), guild_id=1, discord_token=None,
            log_level="WARNING", chat_local_origin=literal_origin, chat_local_ip="127.0.0.1",
        )
        provider = ChatProvider(config, resolver=self.resolver)
        try:
            self.assertEqual(await provider.complete(literal_origin + "/v1", "m", None, _msg()), "hello @everyone <@123>")
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(self.resolver.calls, [])
        finally:
            await provider.close()

    async def test_public_https_rejects_non_global_literals_without_network(self) -> None:
        for host in (
            "127.0.0.1", "10.0.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
            "224.0.0.1", "192.0.2.1", "[::1]", "[fe80::1]", "[fc00::1]",
            "[::ffff:8.8.8.8]", "[2002:0808:0808::1]", "[64:ff9b::808:808]",
        ):
            with self.subTest(host=host):
                with self.assertRaises(ChatProviderError):
                    await self.provider.complete(f"https://{host}/v1", "m", Secret("CANDIDATE_KEY"), _msg())
        self.assertEqual(self.requests, [])
        self.assertEqual(self.resolver.calls, [])

    async def test_public_https_mixed_dns_rejected_before_connect(self) -> None:
        self.resolver.addresses = ("8.8.8.8", "127.0.0.1")
        with self.assertRaises(ChatProviderError):
            await self.provider.complete(f"https://arky.test:{self.port}/v1", "m", Secret("CANDIDATE_KEY"), _msg())
        self.assertEqual(self.resolver.calls, [("arky.test", self.port)])
        self.assertEqual(self.requests, [])

    async def test_public_https_cannot_reuse_local_private_exception(self) -> None:
        with self.assertRaises(ChatProviderError):
            await self.provider.complete(self.base.replace("http:", "https:"), "m", Secret("CANDIDATE_KEY"), _msg())
        self.assertEqual(self.requests, [])

    async def test_url_syntax_rejected_without_network(self) -> None:
        for url in (
            "https://user:CANDIDATE_KEY@arky.test/v1", "https://arky.test/v1?x=1",
            "https://arky.test/v1#x", "ftp://arky.test/v1", "https://2130706433/v1",
            "https://0x7f000001/v1", "https://127.1/v1", "https://[bad/v1",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ChatProviderError):
                    await self.provider.complete(url, "m", None, _msg())
        self.assertEqual(self.resolver.calls, [])

    async def test_redirect_is_not_followed_and_status_body_is_not_disclosed(self) -> None:
        for mode in ("redirect", "status"):
            self.mode = mode
            with self.subTest(mode=mode):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete(self.base, "m", None, _msg("PRIVATE_PROMPT"))
                self.assertEqual(cm.exception.category, "upstream_status")
                self.assertEqual(str(cm.exception), "Chat provider is unavailable.")
        self.assertEqual(len(self.requests), 2)
        self.assertTrue(all(request["path"] == "/v1/chat/completions" for request in self.requests))

    async def test_response_read_and_shape_limits(self) -> None:
        for mode, category in (
            ("large", "response_too_large"), ("bad_json", "invalid_response"),
            ("wrong_shape", "invalid_response"), ("empty", "invalid_response"),
            ("compressed", "invalid_response"),
        ):
            self.mode = mode
            with self.subTest(mode=mode):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete(self.base, "m", None, _msg())
                self.assertEqual(cm.exception.category, category)
        self.mode = "long_output"
        self.assertEqual(await self.provider.complete(self.base, "m", None, _msg()), "x" * 2000)

    async def test_deadline_and_capacity_are_bounded_without_retry(self) -> None:
        provider = ChatProvider(self.config, resolver=self.resolver, deadline=0.05, max_inflight=1)
        self.mode = "block"
        task = asyncio.create_task(provider.complete(self.base, "m", None, _msg("first")))
        try:
            await self.started.wait()
            with self.assertRaises(ChatProviderError) as capacity:
                await provider.complete(self.base, "m", None, _msg("second"))
            self.assertEqual(capacity.exception.category, "capacity")
            with self.assertRaises(ChatProviderError) as timeout:
                await task
            self.assertEqual(timeout.exception.category, "deadline")
            self.assertEqual(len(self.requests), 1)
            self.release.set()
            self.mode = "ok"
            self.assertEqual(await provider.complete(self.base, "m", None, _msg("third")), "hello @everyone <@123>")
            self.assertEqual(len(self.requests), 2)
        finally:
            self.release.set()
            await provider.close()

    async def test_bad_request_never_reaches_upstream_and_closed_transport_fails(self) -> None:
        invalid_cases = (
            ("", _msg()),
            ("m\n", _msg()),
            ("m", []),
            ("m", ()),
            ("m", "hi"),
            ("m", [ChatMessage("tool", "hi")]),
            ("m", [ChatMessage("user", "")]),
            ("m", [ChatMessage("user", "   \n\t")]),
            ("m", [ChatMessage("user", "x" * (MAX_MESSAGE_BYTES + 1))]),
        )
        for model, messages in invalid_cases:
            with self.subTest(model=model, messages=messages):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete(self.base, model, None, messages)
                self.assertEqual(cm.exception.category, "invalid_request")
        self.assertEqual(self.requests, [])
        await self.provider.close()
        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete(self.base, "m", None, _msg())
        self.assertEqual(cm.exception.category, "transport_closed")


@unittest.skipUnless(HAS_AIOHTTP, "aiohttp is not installed")
class TestChatProviderWithoutSockets(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.config = Config(
            env="test", db_path=Path("unused"), guild_id=1, discord_token=None,
            log_level="WARNING", chat_local_origin="http://arky.test:7777",
            chat_local_ip="127.0.0.1",
        )
        self.resolver = ControlledResolver()
        self.provider = ChatProvider(self.config, resolver=self.resolver)

    async def asyncTearDown(self) -> None:
        await self.provider.close()

    async def test_private_literals_and_numeric_aliases_rejected_before_connector(self) -> None:
        urls = [f"https://{host}/v1" for host in (
            "127.0.0.1", "10.0.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
            "224.0.0.1", "192.0.2.1", "[::1]", "[fe80::1]", "[fc00::1]",
            "[::ffff:8.8.8.8]", "[2002:0808:0808::1]", "[64:ff9b::808:808]",
            "2130706433", "0x7f000001", "127.1",
        )]
        with mock.patch("aiohttp.TCPConnector") as connector:
            for url in urls:
                with self.subTest(url=url):
                    with self.assertRaises(ChatProviderError):
                        await self.provider.complete(url, "m", Secret("CANDIDATE_KEY"), _msg())
            connector.assert_not_called()
        self.assertEqual(self.resolver.calls, [])

    async def test_invalid_urls_and_local_credentials_rejected_before_connector(self) -> None:
        cases = [
            ("https://user:CANDIDATE_KEY@arky.test/v1", None),
            ("https://arky.test/v1?x=1", None), ("https://arky.test/v1#x", None),
            ("ftp://arky.test/v1", None), ("https://[bad/v1", None),
            ("http://arky.test:7777/v1", Secret("CANDIDATE_KEY")),
            ("http://other.test:7777/v1", None), ("http://arky.test:7778/v1", None),
        ]
        with mock.patch("aiohttp.TCPConnector") as connector:
            for url, key in cases:
                with self.subTest(url=url):
                    with self.assertRaises(ChatProviderError) as cm:
                        await self.provider.complete(url, "m", key, _msg())
                    self.assertNotIn("CANDIDATE_KEY", str(cm.exception))
            connector.assert_not_called()

    async def test_invalid_messages_rejected_before_connector(self) -> None:
        cases = (
            [],
            (),
            "hi",
            [ChatMessage("tool", "hi")],
            [ChatMessage("user", "   ")],
            [ChatMessage("user", "x" * (MAX_MESSAGE_BYTES + 1))],
        )
        with mock.patch("aiohttp.TCPConnector") as connector:
            for messages in cases:
                with self.subTest(messages=messages):
                    with self.assertRaises(ChatProviderError) as cm:
                        await self.provider.complete("https://arky.test/v1", "m", None, messages)
                    self.assertEqual(cm.exception.category, "invalid_request")
            connector.assert_not_called()

    async def test_real_connector_receives_validated_public_addresses_and_verified_sni(self) -> None:
        self.resolver.addresses = ("8.8.8.8", "2001:4860:4860::8888")
        seen = []

        async def intercept(_connector, *args, **kwargs):
            seen.append(kwargs)
            raise ChatProviderError("transport_error")

        with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", intercept):
            with self.assertRaises(ChatProviderError) as cm:
                await self.provider.complete("https://arky.test:8443/v1", "m", Secret("CANDIDATE_KEY"), _msg())
        self.assertEqual(cm.exception.category, "transport_error")
        self.assertEqual(self.resolver.calls, [("arky.test", 8443)])
        self.assertEqual(len(seen), 1)
        addresses = seen[0]["addr_infos"]
        self.assertEqual({entry[4][0] for entry in addresses}, {"8.8.8.8", "2001:4860:4860::8888"})
        self.assertTrue(all(entry[4][1] == 8443 for entry in addresses))
        self.assertEqual(seen[0]["server_hostname"], "arky.test")
        self.assertTrue(seen[0]["ssl"].check_hostname)
        self.assertEqual(seen[0]["ssl"].verify_mode, ssl.CERT_REQUIRED)

    async def test_real_connector_rejects_mixed_public_dns_before_connect(self) -> None:
        self.resolver.addresses = ("8.8.8.8", "127.0.0.1")
        with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", new_callable=mock.AsyncMock) as connect:
            with self.assertRaises(ChatProviderError):
                await self.provider.complete("https://arky.test/v1", "m", Secret("CANDIDATE_KEY"), _msg())
            connect.assert_not_called()
        self.assertEqual(self.resolver.calls, [("arky.test", 443)])

    async def test_real_connector_rejects_local_aliases_and_https_private_exception(self) -> None:
        for url, addresses in (
            ("http://arky.test:7777/v1", ("127.0.0.1", "127.0.0.2")),
            ("https://arky.test:7777/v1", ("127.0.0.1",)),
            ("https://arky.test:7777/v1", ("::ffff:8.8.8.8",)),
        ):
            self.resolver.addresses = addresses
            with self.subTest(url=url, addresses=addresses):
                with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", new_callable=mock.AsyncMock) as connect:
                    with self.assertRaises(ChatProviderError):
                        await self.provider.complete(url, "m", None, _msg())
                    connect.assert_not_called()

    async def test_real_connector_revalidates_dns_each_call(self) -> None:
        seen = []

        async def intercept(_connector, *args, **kwargs):
            seen.append(kwargs["addr_infos"])
            raise ChatProviderError("transport_error")

        with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", intercept):
            with self.assertRaises(ChatProviderError):
                await self.provider.complete("http://arky.test:7777/v1", "m", None, _msg())
            self.resolver.addresses = ("127.0.0.2",)
            with self.assertRaises(ChatProviderError):
                await self.provider.complete("http://arky.test:7777/v1", "m", None, _msg())
        self.assertEqual(len(self.resolver.calls), 2)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0][4], ("127.0.0.1", 7777))

    async def test_real_connector_checks_literals_without_resolver(self) -> None:
        config = Config(
            env="test", db_path=Path("unused"), guild_id=1, discord_token=None,
            log_level="WARNING", chat_local_origin="http://127.0.0.1:7777", chat_local_ip="127.0.0.2",
        )
        provider = ChatProvider(config, resolver=self.resolver)
        try:
            with mock.patch.object(aiohttp.TCPConnector, "_wrap_create_connection", new_callable=mock.AsyncMock) as connect:
                with self.assertRaises(ChatProviderError):
                    await provider.complete("http://127.0.0.1:7777/v1", "m", None, _msg())
                connect.assert_not_called()
            self.assertEqual(self.resolver.calls, [])
        finally:
            await provider.close()

    async def test_real_resolver_rebuilds_numeric_answers_and_rejects_empty(self) -> None:
        resolver = _ValidatedResolver(self.resolver, host="arky.test", port=7777, local_ip="127.0.0.1")
        self.assertEqual(await resolver.resolve("arky.test", 7777), [{
            "hostname": "arky.test", "host": "127.0.0.1", "port": 7777,
            "family": socket.AF_INET, "proto": 0, "flags": socket.AI_NUMERICHOST,
        }])
        for host, port, addresses in (("other.test", 7777, ("127.0.0.1",)), ("arky.test", 7778, ("127.0.0.1",)), ("arky.test", 7777, ())):
            self.resolver.addresses = addresses
            with self.assertRaises(ChatProviderError):
                await resolver.resolve(host, port)


class _FakeResponse:
    def __init__(self, body: bytes, *, status=200, headers=None, wait=None):
        self.body = body
        self.status = status
        self.headers = headers or {}
        self.content = self
        self.wait = wait

    async def __aenter__(self):
        if self.wait is not None:
            await self.wait.wait()
        return self

    async def __aexit__(self, *args):
        return None

    async def iter_chunked(self, size):
        for offset in range(0, len(self.body), size):
            yield self.body[offset:offset + size]


def _completion(content: str | None, *, reasoning_content: str = "", finish_reason: str = "stop") -> _FakeResponse:
    return _FakeResponse(json.dumps({"choices": [{
        "message": {"content": content, "reasoning_content": reasoning_content},
        "finish_reason": finish_reason,
    }]}).encode())


@unittest.skipUnless(HAS_AIOHTTP, "aiohttp is not installed")
class TestChatProviderResponses(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.config = Config(env="test", db_path=Path("unused"), guild_id=1, discord_token=None, log_level="WARNING")
        self.provider = ChatProvider(self.config, resolver=ControlledResolver())
        self.request_calls = []
        self.session_options = []
        self.started = asyncio.Event()
        self.response = _FakeResponse(json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode())
        self.responses: deque[_FakeResponse] = deque()
        owner = self

        class FakeSession:
            def __init__(self, **kwargs):
                owner.session_options.append(kwargs)
                self.connector = kwargs["connector"]

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                await self.close()

            def post(self, url, **kwargs):
                owner.request_calls.append((url, kwargs))
                owner.started.set()
                return owner.responses.popleft() if owner.responses else owner.response

            async def close(self):
                await self.connector.close()

        self.patch = mock.patch("aibot.core.chat_provider.aiohttp.ClientSession", FakeSession)
        self.patch.start()

    async def asyncTearDown(self) -> None:
        await self.provider.close()
        self.patch.stop()

    async def test_empty_reasoning_answer_retries_with_reasoning_disabled(self) -> None:
        cases = (("", "analysis", "length"), (None, "analysis", "stop"), (" \t", "", "length"))
        for content, reasoning, finish in cases:
            with self.subTest(content=content, reasoning=reasoning, finish=finish):
                self.request_calls.clear()
                self.responses = deque([
                    _completion(content, reasoning_content=reasoning, finish_reason=finish),
                    _completion("recovered"),
                ])

                result = await self.provider.complete("https://arky.test/v1", "m", None, _msg())

                self.assertEqual(result, "recovered")
                self.assertEqual(len(self.request_calls), 2)
                (_, first), (_, second) = self.request_calls
                self.assertEqual(first["json"], {
                    "model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "stream": False, "max_tokens": 512,
                })
                self.assertEqual(second["json"], {**first["json"], "reasoning_effort": "none"})

    async def test_empty_answer_without_reasoning_evidence_does_not_retry(self) -> None:
        self.response = _completion(" ")

        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete("https://arky.test/v1", "m", None, _msg())

        self.assertEqual(cm.exception.category, "invalid_response")
        self.assertEqual(len(self.request_calls), 1)
        self.assertNotIn("reasoning_effort", self.request_calls[0][1]["json"])

    async def test_retry_with_empty_answer_fails_without_another_request(self) -> None:
        self.responses.extend([
            _completion("", finish_reason="length"),
            _completion(" \n", reasoning_content="more analysis", finish_reason="length"),
            _completion("unexpected third answer"),
        ])

        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete("https://arky.test/v1", "m", None, _msg())

        self.assertEqual(cm.exception.category, "invalid_response")
        self.assertEqual(len(self.request_calls), 2)

    async def test_retry_slices_long_output(self) -> None:
        retry = _completion("😀" * 5000)
        retry.body = retry.body.ljust(MAX_RESPONSE_BYTES)
        self.responses.extend([_completion(None, finish_reason="length"), retry])

        result = await self.provider.complete("https://arky.test/v1", "m", None, _msg())

        self.assertEqual(result, "😀" * 2000)
        self.assertEqual(len(self.request_calls), 2)

    async def test_retry_rejects_a_response_over_the_byte_cap(self) -> None:
        retry = _completion("valid answer")
        retry.body = retry.body.ljust(MAX_RESPONSE_BYTES + 1)
        self.responses.extend([_completion(None, finish_reason="length"), retry])

        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete("https://arky.test/v1", "m", None, _msg())

        self.assertEqual(cm.exception.category, "response_too_large")
        self.assertEqual(len(self.request_calls), 2)

    async def test_retry_keeps_auth_and_session_headers_and_refuses_redirect(self) -> None:
        self.responses.extend([
            _completion(None, finish_reason="length"),
            _FakeResponse(b"", status=307, headers={"Location": "https://other.test/"}),
        ])

        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete(
                "https://opencode.ai/v1", "m", Secret("CANDIDATE_KEY"), _msg(), session_id="aibot-retry",
            )

        self.assertEqual(cm.exception.category, "upstream_status")
        self.assertEqual(len(self.request_calls), 2)
        (first_url, first), (second_url, second) = self.request_calls
        self.assertEqual(first_url, "https://opencode.ai/v1/chat/completions")
        self.assertEqual(second_url, first_url)
        self.assertEqual(first["headers"]["Authorization"], "Bearer CANDIDATE_KEY")
        self.assertEqual(first["headers"]["x-opencode-session"], "aibot-retry")
        self.assertEqual(second["headers"], first["headers"])
        self.assertFalse(second["allow_redirects"])

    async def test_retry_does_not_start_after_the_deadline(self) -> None:
        self.provider = ChatProvider(self.config, resolver=ControlledResolver(), deadline=0.04)
        self.response = _completion(None, finish_reason="length")
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        # Advance past the deadline before the first response reaches the retry check.
        with mock.patch.object(loop, "time", side_effect=lambda: started_at + (0.06 if self.request_calls else 0)):
            with self.assertRaises(ChatProviderError) as cm:
                await self.provider.complete("https://arky.test/v1", "m", None, _msg())

        self.assertEqual(cm.exception.category, "deadline")
        self.assertEqual(len(self.request_calls), 1)

    async def test_retry_shares_deadline_with_first_attempt(self) -> None:
        self.provider = ChatProvider(self.config, resolver=ControlledResolver(), deadline=0.04)
        release = asyncio.Event()
        retry = _completion("late answer")
        retry.wait = release
        self.responses.extend([_completion(None, finish_reason="length"), retry])
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        # The first attempt uses half the deadline. The retry finishes 0.03 seconds after it starts.
        offsets = (0, 0.02, 0.05)
        with mock.patch.object(loop, "time", side_effect=lambda: started_at + offsets[len(self.request_calls)]):
            release_handle = loop.call_later(0.05, release.set)
            try:
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete("https://arky.test/v1", "m", None, _msg())
            finally:
                release_handle.cancel()

        self.assertEqual(cm.exception.category, "deadline")
        self.assertEqual(len(self.request_calls), 2)

    async def test_auth_request_probe_and_limits(self) -> None:
        result = await self.provider.complete(
            "HTTPS://ARKY.TEST:443/v1/", "m", Secret("CANDIDATE_KEY"), build_mention_messages("CURRENT_TEXT"),
        )
        self.assertEqual(result, "hello")
        url, request = self.request_calls[0]
        self.assertEqual(url, "https://arky.test/v1/chat/completions")
        self.assertEqual(request["headers"]["Authorization"], "Bearer CANDIDATE_KEY")
        self.assertFalse(request["allow_redirects"])
        self.assertEqual(request["json"], {
            "model": "m", "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": "CURRENT_TEXT"}],
            "stream": False, "max_tokens": 512,
        })
        self.assertFalse(self.session_options[0]["trust_env"])
        self.assertFalse(self.session_options[0]["auto_decompress"])
        await self.provider.probe("https://arky.test/v1", "m", None)
        self.assertEqual(self.request_calls[1][1]["json"], {
            "model": "m",
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": PROBE_PROMPT},
            ],
            "stream": False,
            "max_tokens": 512,
        })
        self.assertNotIn("Authorization", self.request_calls[1][1]["headers"])
        self.response = _FakeResponse(json.dumps({"choices": [{"message": {"content": "x" * 5000}}]}).encode())
        self.assertEqual(await self.provider.complete("https://arky.test/v1", "m", None, _msg()), "x" * 2000)

    async def test_mention_helper_caps_ascii_and_emoji_at_4000_code_points(self) -> None:
        for char in ("a", "😀"):
            with self.subTest(char=char):
                exact = build_mention_messages(char * 4000)
                capped = build_mention_messages(char * 4005)
                self.assertEqual(exact, capped)
                self.assertEqual(len(exact[1].content), 4000)
                self.assertEqual(exact[1].content, char * 4000)
                self.assertEqual(await self.provider.complete("https://arky.test/v1", "m", None, exact), "hello")
                self.assertEqual(self.request_calls[-1][1]["json"], {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": SYSTEM_INSTRUCTION},
                        {"role": "user", "content": char * 4000},
                    ],
                    "stream": False,
                    "max_tokens": 512,
                })

    async def test_aggregate_utf8_content_byte_limit_and_all_roles(self) -> None:
        accepted_cases = (
            (
                ChatMessage("system", "s" * 10000),
                ChatMessage("assistant", "a" * 4576),
                ChatMessage("user", "u" * 10000),
            ),
            [
                ChatMessage("system", "😀" * 1000),
                ChatMessage("user", "😀" * 5144),
            ],
        )
        for messages in accepted_cases:
            with self.subTest(case="accepted", count=len(messages)):
                self.assertEqual(sum(len(m.content.encode("utf-8")) for m in messages), MAX_MESSAGE_BYTES)
                self.assertEqual(await self.provider.complete("https://arky.test/v1", "m", None, messages), "hello")
                self.assertEqual(
                    self.request_calls[-1][1]["json"]["messages"],
                    [{"role": m.role, "content": m.content} for m in messages],
                )
        dispatched = len(self.request_calls)
        rejected_cases = (
            [
                ChatMessage("system", "s" * 10000),
                ChatMessage("assistant", "a" * 4576),
                ChatMessage("user", "u" * 10001),
            ],
            [
                ChatMessage("system", "😀" * 1000),
                ChatMessage("user", "😀" * 5144 + "x"),
            ],
        )
        for messages in rejected_cases:
            with self.subTest(case="rejected", count=len(messages)):
                self.assertEqual(sum(len(m.content.encode("utf-8")) for m in messages), MAX_MESSAGE_BYTES + 1)
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete("https://arky.test/v1", "m", None, messages)
                self.assertEqual(cm.exception.category, "invalid_request")
                self.assertEqual(str(cm.exception), "Chat provider is unavailable.")
        self.assertEqual(len(self.request_calls), dispatched)

    async def test_failed_status_redirect_body_and_shapes_are_redacted(self) -> None:
        cases = [
            (_FakeResponse(b"CANDIDATE_KEY PRIVATE_PROMPT", status=500), "upstream_status"),
            (_FakeResponse(b"", status=302, headers={"Location": "https://other.test/"}), "upstream_status"),
            (_FakeResponse(b"x" * (MAX_RESPONSE_BYTES + 1)), "response_too_large"),
            (_FakeResponse(b"provider secret body"), "invalid_response"),
            (_FakeResponse(b"{}"), "invalid_response"),
            (_FakeResponse(b'{"choices":[{"message":{"content":[]}}]}'), "invalid_response"),
            (_FakeResponse(b'{"choices":[{"message":{"content":" "}}]}'), "invalid_response"),
            (_FakeResponse(b"gzip", headers={"Content-Encoding": "gzip"}), "invalid_response"),
        ]
        for response, category in cases:
            self.response = response
            with self.subTest(category=category):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete("https://arky.test/v1", "m", Secret("CANDIDATE_KEY"), _msg("PRIVATE_PROMPT"))
                self.assertEqual(cm.exception.category, category)
                self.assertEqual(str(cm.exception), "Chat provider is unavailable.")
        self.assertEqual(len(self.request_calls), len(cases))

    async def test_immediate_capacity_deadline_release_and_no_retry(self) -> None:
        release = asyncio.Event()
        self.response.wait = release
        provider = ChatProvider(self.config, resolver=ControlledResolver(), deadline=0.03, max_inflight=1)
        first = asyncio.create_task(provider.complete("https://arky.test/v1", "m", None, _msg()))
        try:
            await self.started.wait()
            with self.assertRaises(ChatProviderError) as cm:
                await provider.complete("https://arky.test/v1", "m", None, _msg())
            self.assertEqual(cm.exception.category, "capacity")
            with self.assertRaises(ChatProviderError) as cm:
                await first
            self.assertEqual(cm.exception.category, "deadline")
            self.assertEqual(len(self.request_calls), 1)
            release.set()
            self.assertEqual(await provider.complete("https://arky.test/v1", "m", None, _msg()), "hello")
            self.assertEqual(len(self.request_calls), 2)
        finally:
            release.set()
            await provider.close()

    async def test_invalid_requests_and_closed_transport_never_send(self) -> None:
        invalid_cases = (
            ("", _msg(), None),
            ("m\n", _msg(), None),
            ("m", _msg(), Secret("bad\nkey")),
            ("m", [], None),
            ("m", (), None),
            ("m", "hi", None),
            ("m", None, None),
            ("m", [{"role": "user", "content": "hi"}], None),
            ("m", [ChatMessage("tool", "hi")], None),
            ("m", [ChatMessage("developer", "hi")], None),
            ("m", [ChatMessage("USER", "hi")], None),
            ("m", [ChatMessage("", "hi")], None),
            ("m", [ChatMessage("user", "")], None),
            ("m", [ChatMessage("user", " \n\t ")], None),
            ("m", [ChatMessage("system", SYSTEM_INSTRUCTION), ChatMessage("user", "   ")], None),
            ("m", [ChatMessage("user", None)], None),
            ("m", [ChatMessage("user", "\ud800")], None),
            ("m", [ChatMessage("user", "x" * (MAX_MESSAGE_BYTES + 1))], None),
        )
        for model, messages, key in invalid_cases:
            with self.subTest(model=model, messages=messages):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete("https://arky.test/v1", model, key, messages)
                self.assertEqual(cm.exception.category, "invalid_request")
                self.assertEqual(str(cm.exception), "Chat provider is unavailable.")
        self.assertEqual(self.request_calls, [])
        await self.provider.close()
        with self.assertRaises(ChatProviderError) as cm:
            await self.provider.complete("https://arky.test/v1", "m", None, _msg())
        self.assertEqual(cm.exception.category, "transport_closed")

    async def test_opencode_host_and_subdomains_send_exact_headers_and_clean_json_body(self) -> None:
        result = await self.provider.complete(
            "https://opencode.ai/inference/go/openai/v1",
            "deepseek-v4.1-flash",
            Secret("CANDIDATE_KEY"),
            _msg("hello"),
            session_id="aibot-custom123",
        )
        self.assertEqual(result, "hello")
        url, request = self.request_calls[0]
        self.assertEqual(url, "https://opencode.ai/inference/go/openai/v1/chat/completions")
        self.assertEqual(
            request["headers"],
            {
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "Authorization": "Bearer CANDIDATE_KEY",
                "User-Agent": "ai-discord-bot/1.0",
                "x-opencode-session": "aibot-custom123",
            },
        )
        self.assertEqual(set(request["json"].keys()), {"model", "messages", "stream", "max_tokens"})
        self.assertNotIn("x-opencode-session", request["json"])
        self.assertNotIn("session_id", request["json"])

        await self.provider.complete(
            "HTTPS://GO.OPENCODE.AI/v1",
            "deepseek-v4.1-flash",
            None,
            _msg("sub"),
            session_id="aibot-sub",
        )
        sub_url, sub_request = self.request_calls[1]
        self.assertEqual(sub_url, "https://go.opencode.ai/v1/chat/completions")
        self.assertEqual(
            sub_request["headers"],
            {
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "User-Agent": "ai-discord-bot/1.0",
                "x-opencode-session": "aibot-sub",
            },
        )
        self.assertEqual(set(sub_request["json"].keys()), {"model", "messages", "stream", "max_tokens"})

    async def test_opencode_probe_and_missing_session_fallback(self) -> None:
        await self.provider.probe(
            "https://opencode.ai/inference/go/openai/v1",
            "deepseek-v4.1-flash",
            Secret("CANDIDATE_KEY"),
        )
        _, probe_req = self.request_calls[0]
        self.assertEqual(
            probe_req["headers"],
            {
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "Authorization": "Bearer CANDIDATE_KEY",
                "User-Agent": "ai-discord-bot/1.0",
                "x-opencode-session": "aibot-probe",
            },
        )
        self.assertEqual(
            probe_req["json"],
            {
                "model": "deepseek-v4.1-flash",
                "messages": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": PROBE_PROMPT},
                ],
                "stream": False,
                "max_tokens": 512,
            },
        )

        for missing in (None, "", "   "):
            with self.subTest(session_id=missing):
                await self.provider.complete(
                    "https://opencode.ai/inference/go/openai/v1",
                    "deepseek-v4.1-flash",
                    None,
                    _msg("fallback"),
                    session_id=missing,
                )
                _, req = self.request_calls[-1]
                self.assertEqual(
                    req["headers"],
                    {
                        "Accept": "application/json",
                        "Accept-Encoding": "identity",
                        "User-Agent": "ai-discord-bot/1.0",
                        "x-opencode-session": "aibot-default",
                    },
                )
                self.assertNotIn("x-opencode-session", req["json"])
                self.assertNotIn("session_id", req["json"])

    async def test_non_opencode_hosts_never_receive_opencode_headers_or_session_body(self) -> None:
        for base_url in (
            "https://arky.test/v1",
            "https://notopencode.ai/v1",
            "https://opencode.ai.example.test/v1",
        ):
            with self.subTest(base_url=base_url):
                await self.provider.complete(
                    base_url,
                    "m",
                    Secret("CANDIDATE_KEY"),
                    _msg("hi"),
                    session_id="aibot-custom",
                )
                _, complete_req = self.request_calls[-1]
                self.assertEqual(
                    complete_req["headers"],
                    {
                        "Accept": "application/json",
                        "Accept-Encoding": "identity",
                        "Authorization": "Bearer CANDIDATE_KEY",
                    },
                )
                self.assertNotIn("User-Agent", complete_req["headers"])
                self.assertNotIn("x-opencode-session", complete_req["headers"])
                self.assertEqual(set(complete_req["json"].keys()), {"model", "messages", "stream", "max_tokens"})

                await self.provider.probe(base_url, "m", None)
                _, probe_req = self.request_calls[-1]
                self.assertEqual(
                    probe_req["headers"],
                    {
                        "Accept": "application/json",
                        "Accept-Encoding": "identity",
                    },
                )
                self.assertNotIn("User-Agent", probe_req["headers"])
                self.assertNotIn("x-opencode-session", probe_req["headers"])
                self.assertEqual(set(probe_req["json"].keys()), {"model", "messages", "stream", "max_tokens"})

    async def test_invalid_session_id_rejected_before_sending(self) -> None:
        for bad_session in ("aibot-bad\nid", "\r\n", "aibot-\x7f", "aibot-é", "a" * 257, 123):
            with self.subTest(session_id=bad_session):
                with self.assertRaises(ChatProviderError) as cm:
                    await self.provider.complete(
                        "https://opencode.ai/inference/go/openai/v1",
                        "deepseek-v4.1-flash",
                        None,
                        _msg("hi"),
                        session_id=bad_session,  # type: ignore[arg-type]
                    )
                self.assertEqual(cm.exception.category, "invalid_request")
        self.assertEqual(self.request_calls, [])


if __name__ == "__main__":
    unittest.main()
