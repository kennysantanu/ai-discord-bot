"""Bounded Chat Completions transport shared by settings probes and mention replies."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import ipaddress
import json
import math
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
MAX_TOOL_WIRE_BYTES = 24 * 1024
MAX_TOOL_ID_BYTES = 128
MAX_TOOL_NAME_BYTES = 128
MAX_TOOL_ARGUMENTS_BYTES = 4 * 1024
DEFAULT_MAX_TOKENS = 512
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


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Single function tool call returned by or replayed to the chat provider."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class AssistantToolCallsMessage:
    """Assistant message carrying a batch of provider tool calls with null content."""

    tool_calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    """Tool-role continuation message carrying one compact JSON result string."""

    tool_call_id: str
    content: str


ProviderMessage = ChatMessage | AssistantToolCallsMessage | ToolResultMessage


@dataclass(frozen=True, slots=True)
class FullReply:
    """Text retained within the transport response bound for inspection."""

    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class TextTurn:
    """Provider turn that yielded text (or non-dispatchable finish state)."""

    text: str
    finish_reason: str | None = None
    had_tool_calls: bool = False
    malformed_tool_calls: bool = False


@dataclass(frozen=True, slots=True)
class FullTextTurn(TextTurn):
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ToolCallTurn:
    """Provider turn requesting execution of a validated tool-call batch."""

    tool_calls: tuple[ToolCall, ...]
    finish_reason: str = "tool_calls"


ProviderTurn = TextTurn | ToolCallTurn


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


def _validate_tool_call_fields(call: ToolCall) -> None:
    if not isinstance(call, ToolCall):
        raise ChatProviderError("invalid_request")
    if not isinstance(call.id, str) or not call.id.strip():
        raise ChatProviderError("invalid_request")
    if not isinstance(call.name, str) or not call.name.strip():
        raise ChatProviderError("invalid_request")
    if not isinstance(call.arguments, str):
        raise ChatProviderError("invalid_request")
    try:
        if utf8_byte_length(call.id) > MAX_TOOL_ID_BYTES:
            raise ChatProviderError("invalid_request")
        if utf8_byte_length(call.name) > MAX_TOOL_NAME_BYTES:
            raise ChatProviderError("invalid_request")
        if utf8_byte_length(call.arguments) > MAX_TOOL_ARGUMENTS_BYTES:
            raise ChatProviderError("invalid_request")
    except UnicodeEncodeError:
        raise ChatProviderError("invalid_request") from None


def _validate_max_tool_calls(max_tool_calls: int) -> int:
    if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls < 1:
        raise ChatProviderError("invalid_request")
    return max_tool_calls


def serialize_provider_messages(
    messages: Sequence[ProviderMessage],
    *,
    max_tool_calls: int = 1,
) -> list[dict[str, Any]]:
    """Validate message ordering, tool-call bounds, and result matching; return JSON-ready list."""
    limit = _validate_max_tool_calls(max_tool_calls)
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)) or not messages:
        raise ChatProviderError("invalid_request")

    serialized: list[dict[str, Any]] = []
    pending_ids: set[str] = set()
    seen_result_ids: set[str] = set()

    for message in messages:
        if isinstance(message, ChatMessage):
            if pending_ids:
                raise ChatProviderError("invalid_request")
            if not isinstance(message.role, str) or message.role not in _VALID_ROLES:
                raise ChatProviderError("invalid_request")
            if not isinstance(message.content, str) or not message.content.strip():
                raise ChatProviderError("invalid_request")
            try:
                utf8_byte_length(message.content)
            except UnicodeEncodeError:
                raise ChatProviderError("invalid_request") from None
            serialized.append({"role": message.role, "content": message.content})
        elif isinstance(message, AssistantToolCallsMessage):
            if pending_ids:
                raise ChatProviderError("invalid_request")
            if not isinstance(message.tool_calls, (tuple, list)) or not message.tool_calls:
                raise ChatProviderError("invalid_request")
            if len(message.tool_calls) > limit:
                raise ChatProviderError("invalid_request")
            batch_ids: set[str] = set()
            serialized_calls: list[dict[str, Any]] = []
            for call in message.tool_calls:
                _validate_tool_call_fields(call)
                if call.id in batch_ids:
                    raise ChatProviderError("invalid_request")
                batch_ids.add(call.id)
                serialized_calls.append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                )
            pending_ids = set(batch_ids)
            seen_result_ids = set()
            serialized.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": serialized_calls,
                }
            )
        elif isinstance(message, ToolResultMessage):
            if not pending_ids:
                raise ChatProviderError("invalid_request")
            if not isinstance(message.tool_call_id, str) or not message.tool_call_id.strip():
                raise ChatProviderError("invalid_request")
            try:
                if utf8_byte_length(message.tool_call_id) > MAX_TOOL_ID_BYTES:
                    raise ChatProviderError("invalid_request")
            except UnicodeEncodeError:
                raise ChatProviderError("invalid_request") from None
            if message.tool_call_id not in pending_ids or message.tool_call_id in seen_result_ids:
                raise ChatProviderError("invalid_request")
            if not isinstance(message.content, str) or not message.content.strip():
                raise ChatProviderError("invalid_request")
            try:
                utf8_byte_length(message.content)
            except UnicodeEncodeError:
                raise ChatProviderError("invalid_request") from None
            pending_ids.remove(message.tool_call_id)
            seen_result_ids.add(message.tool_call_id)
            serialized.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": message.content,
                }
            )
        else:
            raise ChatProviderError("invalid_request")

    if pending_ids:
        raise ChatProviderError("invalid_request")

    return serialized


def _validate_tool_definitions(
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if tools is None:
        return None
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)) or not tools:
        raise ChatProviderError("invalid_request")
    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for entry in tools:
        if not isinstance(entry, Mapping):
            raise ChatProviderError("invalid_request")
        if entry.get("type") != "function":
            raise ChatProviderError("invalid_request")
        func = entry.get("function")
        if not isinstance(func, Mapping):
            raise ChatProviderError("invalid_request")
        name = func.get("name")
        description = func.get("description")
        parameters = func.get("parameters")
        if (
            not isinstance(name, str)
            or not name.strip()
            or utf8_byte_length(name) > MAX_TOOL_NAME_BYTES
            or name in seen_names
        ):
            raise ChatProviderError("invalid_request")
        if not isinstance(description, str) or not description.strip():
            raise ChatProviderError("invalid_request")
        if not isinstance(parameters, Mapping):
            raise ChatProviderError("invalid_request")
        seen_names.add(name)
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": dict(parameters),
                },
            }
        )
    return normalized


def build_tool_request_payload(
    model: str,
    messages: Sequence[ProviderMessage],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tool_calls: int = 1,
) -> dict[str, Any]:
    """Validate and construct the compact tool-loop Chat Completions request dictionary."""
    if (
        not isinstance(model, str)
        or not model.strip()
        or len(model) > 256
        or any(ord(c) < 32 or ord(c) == 127 for c in model)
    ):
        raise ChatProviderError("invalid_request")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ChatProviderError("invalid_request")
    payload_messages = serialize_provider_messages(messages, max_tool_calls=max_tool_calls)
    validated_tools = _validate_tool_definitions(tools)
    payload: dict[str, Any] = {
        "model": model,
        "messages": payload_messages,
        "stream": False,
        "max_tokens": max_tokens,
    }
    if validated_tools is not None:
        payload["tools"] = validated_tools
        payload["tool_choice"] = "auto"
    return payload


def serialize_tool_request_bytes(
    model: str,
    messages: Sequence[ProviderMessage],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tool_calls: int = 1,
) -> bytes:
    """Serialize one tool-loop request once as compact UTF-8 JSON bytes."""
    payload = build_tool_request_payload(
        model,
        messages,
        tools=tools,
        max_tokens=max_tokens,
        max_tool_calls=max_tool_calls,
    )
    return _encode_tool_request(payload)


def _encode_tool_request(payload: dict[str, Any]) -> bytes:
    try:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        raise ChatProviderError("invalid_request") from None


def _wants_reasoning_retry(reasoning_content: object, finish_reason: object) -> bool:
    # Reasoning tokens share the completion budget and can leave the answer empty.
    return (isinstance(reasoning_content, str) and bool(reasoning_content)) or finish_reason == "length"


async def _read_response_json(response: aiohttp.ClientResponse) -> Any:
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
        return json.loads(body)
    except (ValueError, RecursionError):
        raise ChatProviderError("invalid_response") from None


def _parse_provider_turn(
    decoded: Any, *, max_tool_calls: int, full_text: bool = False,
) -> ProviderTurn:
    if not isinstance(decoded, dict):
        raise ChatProviderError("invalid_response")
    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ChatProviderError("invalid_response")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ChatProviderError("invalid_response")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ChatProviderError("invalid_response")

    raw_finish = choice.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) else None

    text_turn = FullTextTurn if full_text else TextTurn
    raw_content = message.get("content")
    if raw_content is None:
        text = ""
    elif isinstance(raw_content, str):
        text = raw_content if raw_content.strip() else ""
        if not full_text:
            text = text[:MAX_OUTPUT_CHARS]
    else:
        raise ChatProviderError("invalid_response")

    raw_calls = message.get("tool_calls")
    has_raw_calls = raw_calls is not None and raw_calls != []

    if finish_reason == "tool_calls":
        if not isinstance(raw_calls, list) or not (1 <= len(raw_calls) <= max_tool_calls):
            return text_turn(
                text=text,
                finish_reason=finish_reason,
                had_tool_calls=has_raw_calls,
                malformed_tool_calls=True,
            )
        parsed_calls: list[ToolCall] = []
        seen_ids: set[str] = set()
        for entry in raw_calls:
            if not isinstance(entry, dict):
                return text_turn(
                    text=text,
                    finish_reason=finish_reason,
                    had_tool_calls=True,
                    malformed_tool_calls=True,
                )
            call_id = entry.get("id")
            call_type = entry.get("type")
            func = entry.get("function")
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or call_type != "function"
                or not isinstance(func, dict)
            ):
                return text_turn(
                    text=text,
                    finish_reason=finish_reason,
                    had_tool_calls=True,
                    malformed_tool_calls=True,
                )
            func_name = func.get("name")
            func_args = func.get("arguments")
            if (
                not isinstance(func_name, str)
                or not func_name.strip()
                or not isinstance(func_args, str)
            ):
                return text_turn(
                    text=text,
                    finish_reason=finish_reason,
                    had_tool_calls=True,
                    malformed_tool_calls=True,
                )
            try:
                if (
                    utf8_byte_length(call_id) > MAX_TOOL_ID_BYTES
                    or utf8_byte_length(func_name) > MAX_TOOL_NAME_BYTES
                    or utf8_byte_length(func_args) > MAX_TOOL_ARGUMENTS_BYTES
                ):
                    return text_turn(
                        text=text,
                        finish_reason=finish_reason,
                        had_tool_calls=True,
                        malformed_tool_calls=True,
                    )
            except UnicodeEncodeError:
                return text_turn(
                    text=text,
                    finish_reason=finish_reason,
                    had_tool_calls=True,
                    malformed_tool_calls=True,
                )
            if call_id in seen_ids:
                return text_turn(
                    text=text,
                    finish_reason=finish_reason,
                    had_tool_calls=True,
                    malformed_tool_calls=True,
                )
            seen_ids.add(call_id)
            parsed_calls.append(ToolCall(id=call_id, name=func_name, arguments=func_args))
        return ToolCallTurn(tool_calls=tuple(parsed_calls), finish_reason="tool_calls")

    return text_turn(
        text=text,
        finish_reason=finish_reason,
        had_tool_calls=has_raw_calls,
        malformed_tool_calls=False,
    )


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
        full_text: bool = False,
    ) -> str | FullReply:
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
                    full_text=full_text,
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

    async def complete_turn(
        self,
        base_url: str,
        model: str,
        api_key: Secret | None,
        messages: Sequence[ProviderMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        timeout: float | None = None,
        session_id: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_tool_calls: int = 1,
        full_text: bool = False,
    ) -> ProviderTurn:
        """Execute one bounded tool-capable Chat Completions request with per-call timeout."""
        if self._closed:
            raise ChatProviderError("transport_closed")
        effective_timeout = self._deadline if timeout is None else float(timeout)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ChatProviderError("deadline")
        if self._inflight >= self._max_inflight:
            raise ChatProviderError("capacity")
        self._inflight += 1
        try:
            deadline_at = asyncio.get_running_loop().time() + effective_timeout
            async with asyncio.timeout_at(deadline_at):
                return await self._request_turn(
                    base_url,
                    model,
                    api_key,
                    messages,
                    tools=tools,
                    deadline_at=deadline_at,
                    session_id=session_id,
                    max_tokens=max_tokens,
                    max_tool_calls=max_tool_calls,
                    full_text=full_text,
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

    def _prepare_endpoint(
        self,
        base_url: str,
        api_key: Secret | None,
        *,
        session_id: str | None,
    ) -> tuple[str, str, int, str | None, dict[str, str]]:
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
        return base, host, port, local_ip, headers

    @asynccontextmanager
    async def _request_session(
        self,
        *,
        host: str,
        port: int,
        local_ip: str | None,
        timeout: float,
    ) -> AsyncIterator[aiohttp.ClientSession]:
        owned_resolver = self._resolver is None
        delegate = self._resolver if self._resolver is not None else aiohttp.resolver.DefaultResolver()
        resolver = _ValidatedResolver(delegate, host=host, port=port, local_ip=local_ip)
        connector = aiohttp.TCPConnector(
            resolver=resolver, use_dns_cache=False, force_close=True, limit=1
        )
        session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=timeout),
            trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            auto_decompress=False,
        )
        self._sessions.add(session)
        try:
            async with session:
                yield session
        finally:
            self._sessions.discard(session)
            await session.close()
            if owned_resolver:
                await delegate.close()

    async def _post_and_read_json(
        self,
        *,
        base: str,
        host: str,
        port: int,
        local_ip: str | None,
        headers: dict[str, str],
        timeout: float,
        raw_body: bytes,
    ) -> Any:
        async with self._request_session(host=host, port=port, local_ip=local_ip, timeout=timeout) as session:
            async with session.post(
                base + "/chat/completions", headers=headers, data=raw_body, allow_redirects=False,
            ) as response:
                return await _read_response_json(response)

    async def _request_turn(
        self,
        base_url: str,
        model: str,
        api_key: Secret | None,
        messages: Sequence[ProviderMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        deadline_at: float,
        session_id: str | None,
        max_tokens: int,
        max_tool_calls: int,
        full_text: bool = False,
    ) -> ProviderTurn:
        base, host, port, local_ip, headers = self._prepare_endpoint(
            base_url, api_key, session_id=session_id
        )
        payload = build_tool_request_payload(
            model,
            messages,
            tools=tools,
            max_tokens=max_tokens,
            max_tool_calls=max_tool_calls,
        )
        headers["Content-Type"] = "application/json"
        loop = asyncio.get_running_loop()
        wire_bytes = _encode_tool_request(payload)
        if len(wire_bytes) > MAX_TOOL_WIRE_BYTES:
            raise ChatProviderError("invalid_request")
        for attempt in range(2):
            remaining = deadline_at - loop.time()
            if remaining <= 0:
                raise ChatProviderError("deadline")
            decoded = await self._post_and_read_json(
                base=base,
                host=host,
                port=port,
                local_ip=local_ip,
                headers=headers,
                timeout=remaining,
                raw_body=wire_bytes,
            )
            turn = _parse_provider_turn(decoded, max_tool_calls=max_tool_calls, full_text=full_text)
            if isinstance(turn, ToolCallTurn) or turn.had_tool_calls or turn.text:
                return turn
            if attempt:
                break
            reasoning_content = decoded["choices"][0]["message"].get("reasoning_content")
            if not _wants_reasoning_retry(reasoning_content, turn.finish_reason):
                return turn
            payload["reasoning_effort"] = "none"
            wire_bytes = _encode_tool_request(payload)
            if len(wire_bytes) > MAX_TOOL_WIRE_BYTES:
                return turn
        raise ChatProviderError("invalid_response")

    async def _request(
        self,
        base_url: str,
        model: str,
        api_key: Secret | None,
        messages: Sequence[ChatMessage],
        *,
        deadline_at: float,
        session_id: str | None = None,
        full_text: bool = False,
    ) -> str | FullReply:
        base, host, port, local_ip, headers = self._prepare_endpoint(
            base_url, api_key, session_id=session_id
        )
        if (
            not isinstance(model, str) or not model.strip() or len(model) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in model)
        ):
            raise ChatProviderError("invalid_request")
        payload_messages = _serialize_messages(messages)
        payload = {
            "model": model,
            "messages": payload_messages,
            "stream": False,
            "max_tokens": 512,
        }
        async with self._request_session(host=host, port=port, local_ip=local_ip, timeout=self._deadline) as session:
            for attempt in range(2):
                async with session.post(
                    base + "/chat/completions", headers=headers, json=payload, allow_redirects=False,
                ) as response:
                    decoded = await _read_response_json(response)
                    try:
                        choice = decoded["choices"][0]
                        message = choice["message"]
                        content = message["content"]
                        finish_reason = choice.get("finish_reason")
                        reasoning_content = message.get("reasoning_content")
                    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                        raise ChatProviderError("invalid_response") from None
                if isinstance(content, str) and content.strip():
                    return FullReply(content) if full_text else content[:MAX_OUTPUT_CHARS]
                if attempt or (content is not None and not isinstance(content, str)):
                    break
                if not _wants_reasoning_retry(reasoning_content, finish_reason):
                    break
                payload = {**payload, "reasoning_effort": "none"}
                if asyncio.get_running_loop().time() >= deadline_at:
                    raise ChatProviderError("deadline")
            raise ChatProviderError("invalid_response")

    async def close(self) -> None:
        self._closed = True
        for session in tuple(self._sessions):
            await session.close()
