"""Bounded Chat Completions transport shared by settings probes and mention replies."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import ipaddress
import json
import socket
from typing import Any, Literal
from urllib.parse import urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver

from aibot.core.chat_settings import canonical_origin, canonicalize_base_url
from aibot.core.config import Config, Secret

MAX_RESPONSE_BYTES = 65536
MAX_OUTPUT_CHARS = 2000
MAX_INPUT_CHARS = 4000
MAX_MESSAGE_BYTES = 24 * 1024
SYSTEM_INSTRUCTION = (
    "You are a helpful Discord assistant. Reply concisely in plain text. "
    "Do not request tools or claim to have accessed attachments or conversation history."
)
PROBE_PROMPT = "Reply with OK."
OPENCODE_USER_AGENT = "ai-discord-bot/1.0"
OPENCODE_SESSION_HEADER = "x-opencode-session"
PROBE_SESSION_ID = "aibot-probe"
DEFAULT_OPENCODE_SESSION_ID = "aibot-default"
ChatRole = Literal["system", "user", "assistant"]
_VALID_ROLES = frozenset({"system", "user", "assistant"})
_ERROR_CATEGORIES = frozenset({
    "destination_rejected", "local_credentials_rejected", "deadline", "capacity",
    "upstream_status", "invalid_provider", "invalid_request", "invalid_response",
    "response_too_large", "transport_closed", "transport_error",
})


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str


PROBE_MESSAGES: tuple[ChatMessage, ...] = (
    ChatMessage(role="system", content=SYSTEM_INSTRUCTION),
    ChatMessage(role="user", content=PROBE_PROMPT),
)


def utf8_byte_length(text: str) -> int:
    """Return the exact UTF-8 byte length of ``text``."""
    return len(text.encode("utf-8"))


def build_mention_messages(text: str) -> list[ChatMessage]:
    """Build the legacy mention payload capped at 4,000 Unicode code points."""
    return [
        ChatMessage(role="system", content=SYSTEM_INSTRUCTION),
        ChatMessage(role="user", content=text.strip()[:MAX_INPUT_CHARS]),
    ]


class ChatProviderError(Exception):
    """Only fixed categories and a generic message cross the provider boundary."""

    def __init__(self, category: str) -> None:
        super().__init__("Chat provider is unavailable.")
        self.category = category if category in _ERROR_CATEGORIES else "transport_error"


def _serialize_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)) or not messages:
        raise ChatProviderError("invalid_request")
    serialized: list[dict[str, str]] = []
    total_bytes = 0
    for message in messages:
        if not isinstance(message, ChatMessage):
            raise ChatProviderError("invalid_request")
        if not isinstance(message.role, str) or message.role not in _VALID_ROLES:
            raise ChatProviderError("invalid_request")
        if not isinstance(message.content, str) or not message.content.strip():
            raise ChatProviderError("invalid_request")
        try:
            total_bytes += utf8_byte_length(message.content)
        except UnicodeEncodeError:
            raise ChatProviderError("invalid_request") from None
        if total_bytes > MAX_MESSAGE_BYTES:
            raise ChatProviderError("invalid_request")
        serialized.append({"role": message.role, "content": message.content})
    return serialized


def _is_opencode_host(host: str) -> bool:
    normalized = host.lower()
    return normalized == "opencode.ai" or normalized.endswith(".opencode.ai")


def _normalize_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    if (
        not isinstance(session_id, str)
        or len(session_id) > 256
        or not session_id.isascii()
        or any(ord(c) < 32 or ord(c) == 127 for c in session_id)
    ):
        raise ChatProviderError("invalid_request")
    stripped = session_id.strip()
    return stripped or None


def _address(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        if "%" in raw:
            raise ValueError
        address = ipaddress.ip_address(raw)
    except ValueError:
        raise ChatProviderError("destination_rejected") from None
    if isinstance(address, ipaddress.IPv6Address):
        if (
            address.ipv4_mapped is not None
            or address.sixtofour is not None
            or address.teredo is not None
            or address in ipaddress.ip_network("64:ff9b::/96")
            or address in ipaddress.ip_network("64:ff9b:1::/48")
        ):
            raise ChatProviderError("destination_rejected")
    return address


def _validate_address(raw: str, local_ip: str | None) -> str:
    address = _address(raw)
    if local_ip is not None:
        if address != _address(local_ip):
            raise ChatProviderError("destination_rejected")
    elif (
        not address.is_global
        or address.is_multicast
        or address.is_reserved
        or address.is_loopback
        or address.is_link_local
        or address.is_unspecified
    ):
        raise ChatProviderError("destination_rejected")
    return address.compressed


class _ValidatedResolver(AbstractResolver):
    def __init__(self, delegate: AbstractResolver, *, host: str, port: int, local_ip: str | None):
        self.delegate = delegate
        self.host = host
        self.port = port
        self.local_ip = local_ip

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> list[dict[str, Any]]:
        if host != self.host or port != self.port:
            raise ChatProviderError("destination_rejected")
        answers = await self.delegate.resolve(host, port, family)
        if not answers:
            raise ChatProviderError("destination_rejected")
        validated = []
        for answer in answers:
            ip = _validate_address(answer["host"], self.local_ip)
            validated.append({
                "hostname": host,
                "host": ip,
                "port": port,
                "family": socket.AF_INET6 if ":" in ip else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            })
        return validated

    async def close(self) -> None:
        # The transport owns its default resolver; injected test resolvers remain caller-owned.
        pass


class ChatProvider:
    def __init__(
        self,
        config: Config,
        *,
        resolver: AbstractResolver | None = None,
        deadline: float = 20.0,
        max_inflight: int = 4,
    ) -> None:
        if deadline <= 0 or max_inflight < 1:
            raise ValueError("Invalid chat transport limits")
        self.config = config
        self._resolver = resolver
        self._deadline = deadline
        self._max_inflight = max_inflight
        self._inflight = 0
        self._closed = False
        self._sessions: set[aiohttp.ClientSession] = set()

    async def complete(
        self,
        base_url: str,
        model: str,
        api_key: Secret | None,
        messages: Sequence[ChatMessage],
        *,
        session_id: str | None = None,
    ) -> str:
        if self._closed:
            raise ChatProviderError("transport_closed")
        if self._inflight >= self._max_inflight:
            raise ChatProviderError("capacity")
        self._inflight += 1
        try:
            deadline_at = asyncio.get_running_loop().time() + self._deadline
            async with asyncio.timeout_at(deadline_at):
                return await self._request(
                    base_url,
                    model,
                    api_key,
                    messages,
                    deadline_at=deadline_at,
                    session_id=session_id,
                )
        except ChatProviderError:
            raise
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            raise ChatProviderError("deadline") from None
        except Exception:
            raise ChatProviderError("transport_error") from None
        finally:
            self._inflight -= 1

    async def probe(self, base_url: str, model: str, api_key: Secret | None) -> None:
        await self.complete(
            base_url,
            model,
            api_key,
            PROBE_MESSAGES,
            session_id=PROBE_SESSION_ID,
        )

    async def _request(
        self,
        base_url: str,
        model: str,
        api_key: Secret | None,
        messages: Sequence[ChatMessage],
        *,
        deadline_at: float,
        session_id: str | None = None,
    ) -> str:
        if self._closed:
            raise ChatProviderError("transport_closed")
        try:
            base = canonicalize_base_url(base_url)
            origin = canonical_origin(base)
            parsed = urlsplit(base)
        except (TypeError, ValueError):
            raise ChatProviderError("invalid_provider") from None
        host = parsed.hostname
        assert host is not None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        local_ip: str | None = None
        if parsed.scheme == "http":
            if origin != self.config.chat_local_origin or not self.config.chat_local_ip:
                raise ChatProviderError("destination_rejected")
            if api_key is not None:
                raise ChatProviderError("local_credentials_rejected")
            local_ip = self.config.chat_local_ip
        elif parsed.scheme != "https":
            raise ChatProviderError("destination_rejected")

        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            _validate_address(host, local_ip)

        if (
            not isinstance(model, str) or not model.strip() or len(model) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in model)
        ):
            raise ChatProviderError("invalid_request")
        payload_messages = _serialize_messages(messages)
        normalized_session_id = _normalize_session_id(session_id)
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if api_key is not None:
            if not isinstance(api_key, Secret):
                raise ChatProviderError("invalid_request")
            raw_key = api_key.reveal()
            if not raw_key or len(raw_key) > 4096 or any(ord(c) < 32 or ord(c) == 127 for c in raw_key):
                raise ChatProviderError("invalid_request")
            headers["Authorization"] = f"Bearer {raw_key}"
        if _is_opencode_host(host):
            headers["User-Agent"] = OPENCODE_USER_AGENT
            headers[OPENCODE_SESSION_HEADER] = normalized_session_id or DEFAULT_OPENCODE_SESSION_ID

        payload = {
            "model": model,
            "messages": payload_messages,
            "stream": False,
            "max_tokens": 512,
        }
        owned_resolver = self._resolver is None
        delegate = self._resolver if self._resolver is not None else aiohttp.resolver.DefaultResolver()
        resolver = _ValidatedResolver(delegate, host=host, port=port, local_ip=local_ip)
        connector = aiohttp.TCPConnector(
            resolver=resolver, use_dns_cache=False, force_close=True, limit=1
        )
        session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=self._deadline),
            trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            auto_decompress=False,
        )
        self._sessions.add(session)
        try:
            async with session:
                for attempt in range(2):
                    async with session.post(
                        base + "/chat/completions",
                        headers=headers,
                        json=payload,
                        allow_redirects=False,
                    ) as response:
                        if not 200 <= response.status < 300:
                            raise ChatProviderError("upstream_status")
                        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                            raise ChatProviderError("invalid_response")
                        body = bytearray()
                        async for chunk in response.content.iter_chunked(8192):
                            body.extend(chunk)
                            if len(body) > MAX_RESPONSE_BYTES:
                                raise ChatProviderError("response_too_large")
                        try:
                            choice = json.loads(body)["choices"][0]
                            message = choice["message"]
                            content = message["content"]
                            finish_reason = choice.get("finish_reason")
                            reasoning_content = message.get("reasoning_content")
                        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                            raise ChatProviderError("invalid_response") from None
                    if isinstance(content, str) and content.strip():
                        return content[:MAX_OUTPUT_CHARS]
                    if attempt or (content is not None and not isinstance(content, str)):
                        break
                    has_reasoning = isinstance(reasoning_content, str) and bool(reasoning_content)
                    if not has_reasoning and finish_reason != "length":
                        break
                    # Reasoning tokens share the completion budget and can leave the answer empty.
                    if asyncio.get_running_loop().time() >= deadline_at:
                        raise ChatProviderError("deadline")
                    payload = {**payload, "reasoning_effort": "none"}
                raise ChatProviderError("invalid_response")
        finally:
            self._sessions.discard(session)
            await session.close()
            if owned_resolver:
                await delegate.close()

    async def close(self) -> None:
        self._closed = True
        for session in tuple(self._sessions):
            await session.close()
