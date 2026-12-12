"""Bounded local SearXNG search client with strict destination, budget, and sanitization guards."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
import ipaddress
import json
import math
import re
import socket
import time
from typing import Any
import unicodedata
from urllib.parse import urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver

from aibot.core._searxng_selectors import (
    SEARXNG_BANG_TARGETS,
    SEARXNG_LOCALE_COUNTRIES,
    SEARXNG_LOCALE_NAMES,
)
from aibot.core.config import parse_searxng_origin

MAX_QUERY_CHARS = 256
MAX_RESPONSE_BYTES = 256 * 1024
MAX_TITLE_CHARS = 160
MAX_SNIPPET_CHARS = 300
RESULT_SCAN_LOOKAHEAD = 64
MIN_SNIPPET_FLOOR_CHARS = 80
MAX_INFLIGHT = 2
CONNECT_TIMEOUT_S = 1.0
ENGINE_TIMEOUT_HEADROOM_S = 0.3
MAX_ENGINE_TIMEOUT_S = 2.5
RATE_WINDOW_S = 60.0

_RFC1918_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_STRIPPED_TEXT_CATEGORIES = frozenset({"Cc", "Cf"})
_VALID_LANGUAGE_CODE_RE = re.compile(r"^[a-z]{2,3}(-[a-zA-Z]{2})?$")
_ERROR_CATEGORIES = frozenset(
    {
        "destination_rejected",
        "dns_connect_failed",
        "deadline",
        "redirect",
        "http_status",
        "rate_limited",
        "capacity",
        "response_too_large",
        "encoding",
        "media_type",
        "malformed_json",
        "empty_results",
        "bad_args",
        "query_not_filtered",
        "unavailable",
    }
)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Sanitized, bounded search result containing only title and snippet."""

    title: str
    snippet: str


SearchTextFilter = Callable[[str, int, bool], str | None]


@dataclass(frozen=True, slots=True)
class SearxngSearchOutcome:
    """Categorized outcome of one SearXNG search attempt."""

    ok: bool
    hits: tuple[SearchHit, ...] = ()
    error_category: str | None = None


class SearxngError(Exception):
    """Internal search transport error carrying only a fixed category."""

    def __init__(self, category: str) -> None:
        super().__init__("Search request failed.")
        self.category = category if category in _ERROR_CATEGORIES else "dns_connect_failed"


def _has_disallowed_query_control(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            return True
        if ch in ("\u2028", "\u2029"):
            return True
        if unicodedata.category(ch) in ("Cc", "Cf"):
            return True
    return False


def _is_searxng_operator_token(token: str, *, strip_google_alias: bool = True) -> bool:
    if not token:
        return False
    if token.startswith("!!"):
        return True
    if token.startswith("!"):
        if len(token) == 1:
            return False
        normalized = token[1:].replace("-", " ").replace("_", " ").lower()
        return normalized in SEARXNG_BANG_TARGETS or (strip_google_alias and normalized == "g")
    if token.startswith(":"):
        if len(token) == 1:
            return False
        normalized = token[1:].lower().replace("_", "-")
        if not normalized:
            return False
        if normalized == "auto":
            return True
        if normalized in SEARXNG_LOCALE_NAMES:
            return True
        spaced = normalized.replace("-", " ")
        if spaced in SEARXNG_LOCALE_NAMES or spaced in SEARXNG_LOCALE_COUNTRIES:
            return True
        return _VALID_LANGUAGE_CODE_RE.fullmatch(normalized) is not None
    if token.startswith("<"):
        rest = token[1:]
        return bool(rest) and rest.isdigit()
    return False


def filter_searxng_query(raw_query: str, *, strip_google_alias: bool = True) -> str | None:
    """Validate query controls/length and strip recognized SearXNG operator tokens.

    Returns the cleaned query string, or ``None`` if the input is invalid or empty after filtering.
    """
    if not isinstance(raw_query, str):
        return None
    if _has_disallowed_query_control(raw_query):
        return None
    if len(raw_query) > MAX_QUERY_CHARS:
        return None
    stripped = raw_query.strip()
    if not stripped:
        return None
    kept = [
        token for token in stripped.split()
        if not _is_searxng_operator_token(token, strip_google_alias=strip_google_alias)
    ]
    if not kept:
        return None
    return " ".join(kept)


def has_search_operator(text: str) -> bool:
    return any(_is_searxng_operator_token(token) for token in text.split())


class _TextExtractor(HTMLParser):
    """Strip HTML markup and skip script/style contents."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in ("script", "style"):
            self._skip_depth += 1
        elif self._skip_depth == 0:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in ("script", "style"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
        elif self._skip_depth == 0:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def sanitize_search_text(
    raw: str, *, max_chars: int, text_filter: SearchTextFilter | None = None,
) -> str | None:
    """Extract display text and optionally filter it with bounded lookahead."""
    if not isinstance(raw, str) or not raw:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        parser.close()
        extracted = parser.get_text()
    except Exception:
        extracted = raw
    cleaned_chars: list[str] = []
    for ch in extracted:
        if ch in ("\r", "\n", "\t", "\x0b", "\x0c", "\x85", "\u2028", "\u2029"):
            cleaned_chars.append(" ")
            continue
        if unicodedata.category(ch) in _STRIPPED_TEXT_CATEGORIES:
            continue
        cleaned_chars.append(ch)
    collapsed = " ".join("".join(cleaned_chars).split())
    if text_filter is not None and collapsed:
        scan_limit = max_chars + RESULT_SCAN_LOOKAHEAD
        filtered = text_filter(collapsed[:scan_limit], max_chars, len(collapsed) > scan_limit)
        return None if filtered is None else filtered[:max_chars].strip()
    return collapsed[:max_chars].strip()


def compute_engine_timeout_limit(remaining_search_s: float) -> str | None:
    """Compute SearXNG ``timeout_limit`` in decimal seconds rounded down, or ``None`` if nonpositive."""
    if not math.isfinite(remaining_search_s):
        return None
    raw_budget = min(MAX_ENGINE_TIMEOUT_S, remaining_search_s - ENGINE_TIMEOUT_HEADROOM_S)
    if raw_budget <= 0:
        return None
    rounded = math.floor(raw_budget * 100.0 + 1e-9) / 100.0
    if rounded <= 0:
        return None
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _escape_json_angles(serialized: str) -> str:
    return serialized.replace("<", r"\u003c").replace(">", r"\u003e")


def serialize_search_hits(hits: Sequence[SearchHit]) -> str:
    """Serialize packed hits as compact UTF-8 JSON safe for the evidence block."""
    payload = {
        "results": [{"title": hit.title, "snippet": hit.snippet} for hit in hits],
    }
    return _escape_json_angles(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _inner_json_string_bytes(text: str) -> int:
    return _utf8_len(_escape_json_angles(json.dumps(text, ensure_ascii=False))) - 2


def _outer_json_string_bytes(text: str) -> int:
    inner = _escape_json_angles(json.dumps(text, ensure_ascii=False))[1:-1]
    return _utf8_len(json.dumps(inner, ensure_ascii=False)) - 2


def _fit_snippet_prefix(
    snippet: str,
    *,
    max_inner_bytes: int,
    max_outer_bytes: int | None,
) -> str:
    """Return the longest Unicode prefix of ``snippet`` fitting both JSON-escaped byte shares."""
    if not snippet or max_inner_bytes <= 0:
        return ""
    if max_outer_bytes is not None and max_outer_bytes <= 0:
        return ""

    def _fits(candidate: str) -> bool:
        if _inner_json_string_bytes(candidate) > max_inner_bytes:
            return False
        if max_outer_bytes is not None and _outer_json_string_bytes(candidate) > max_outer_bytes:
            return False
        return True

    if _fits(snippet):
        return snippet

    lo = 1
    hi = len(snippet)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(snippet[:mid]):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return snippet[:best] if best > 0 else ""


def pack_search_hits(
    hits: Sequence[SearchHit],
    *,
    max_result_bytes: int,
    wire_limit: int | None = None,
    wire_bytes_fn: Callable[[str], int] | None = None,
    snippet_floor_chars: int = MIN_SNIPPET_FLOOR_CHARS,
    filter_hits: Callable[[Sequence[SearchHit]], tuple[SearchHit, ...]] | None = None,
) -> tuple[str, tuple[SearchHit, ...]] | None:
    """Pack search hits in rank order using equal-share shortening before dropping hits.

    Accounts for capped titles and JSON framing under ``max_result_bytes`` and optional
    ``wire_limit``. Shortens snippets to equal shares first; drops the lowest-ranked hit
    and retries only when a hit falls below ``snippet_floor_chars`` (or when titles and
    framing alone exceed a limit). Returns ``(serialized_json, packed_hits)`` or ``None``.
    """
    if not hits or max_result_bytes <= 0:
        return None
    if wire_limit is not None and wire_bytes_fn is None:
        raise ValueError("wire_bytes_fn is required when wire_limit is set")

    active = [
        SearchHit(
            title=hit.title[:MAX_TITLE_CHARS],
            snippet=hit.snippet[:MAX_SNIPPET_CHARS],
        )
        for hit in hits
    ]

    while active:
        k = len(active)
        empty_hits = [SearchHit(title=h.title, snippet="") for h in active]
        base_json = serialize_search_hits(empty_hits)
        base_result_bytes = _utf8_len(base_json)
        base_wire_bytes = wire_bytes_fn(base_json) if wire_bytes_fn is not None else 0

        result_rem = max(0, max_result_bytes - base_result_bytes)
        wire_rem = (
            max(0, wire_limit - base_wire_bytes)
            if wire_limit is not None
            else None
        )

        # If titles + framing alone exhaust a limit, snippet space is 0; also cannot exceed limit.
        if base_result_bytes > max_result_bytes or (
            wire_limit is not None and base_wire_bytes > wire_limit
        ):
            active.pop()
            continue

        share_result = result_rem // k
        share_wire = (wire_rem // k) if wire_rem is not None else None

        packed: list[SearchHit] = []
        floor_ok = True
        for h in active:
            fitted = _fit_snippet_prefix(
                h.snippet,
                max_inner_bytes=share_result,
                max_outer_bytes=share_wire,
            )
            if len(fitted) < snippet_floor_chars and fitted != h.snippet:
                floor_ok = False
                break
            packed.append(SearchHit(title=h.title, snippet=fitted))

        if not floor_ok:
            active.pop()
            continue

        checked = filter_hits(packed) if filter_hits is not None else tuple(packed)
        if not checked:
            active.pop()
            continue
        serialized = serialize_search_hits(checked)
        if _utf8_len(serialized) <= max_result_bytes and (
            wire_limit is None or wire_bytes_fn is None or wire_bytes_fn(serialized) <= wire_limit
        ):
            return serialized, checked

        active.pop()

    return None


def _validate_searxng_address(raw: str, *, allow_test_loopback: bool = False) -> str:
    try:
        if "%" in raw:
            raise ValueError
        address = ipaddress.ip_address(raw)
    except ValueError:
        raise SearxngError("destination_rejected") from None

    if not isinstance(address, ipaddress.IPv4Address):
        raise SearxngError("destination_rejected")

    if allow_test_loopback and address == ipaddress.IPv4Address("127.0.0.1"):
        return address.compressed

    if (
        address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    ):
        raise SearxngError("destination_rejected")

    if not any(address in net for net in _RFC1918_NETWORKS):
        raise SearxngError("destination_rejected")

    return address.compressed


class _SearxngValidatedResolver(AbstractResolver):
    """Search-only resolver accepting only the configured host/port and RFC 1918 IPv4 answers."""

    def __init__(
        self,
        delegate: AbstractResolver,
        *,
        host: str,
        port: int,
        allow_test_loopback: bool = False,
    ) -> None:
        self.delegate = delegate
        self.host = host
        self.port = port
        self._allow_test_loopback = allow_test_loopback

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: int = socket.AF_INET,
    ) -> list[dict[str, Any]]:
        if host != self.host or port != self.port:
            raise SearxngError("destination_rejected")
        try:
            answers = await self.delegate.resolve(host, port, family)
        except SearxngError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            raise SearxngError("dns_connect_failed") from None
        if not answers:
            raise SearxngError("dns_connect_failed")
        validated: list[dict[str, Any]] = []
        for answer in answers:
            ip = _validate_searxng_address(
                str(answer["host"]),
                allow_test_loopback=self._allow_test_loopback,
            )
            validated.append(
                {
                    "hostname": host,
                    "host": ip,
                    "port": port,
                    "family": socket.AF_INET,
                    "proto": 0,
                    "flags": socket.AI_NUMERICHOST,
                }
            )
        return validated

    async def close(self) -> None:
        pass


class SearxngClient:
    """Process-wide bounded local SearXNG HTTP client."""

    def __init__(
        self,
        origin: str | None,
        *,
        resolver: AbstractResolver | None = None,
        allow_test_loopback: bool = False,
        max_inflight: int = MAX_INFLIGHT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be at least 1")
        self._origin = parse_searxng_origin(origin)
        self._resolver = resolver
        self._allow_test_loopback = bool(allow_test_loopback)
        self._max_inflight = max_inflight
        self._clock = clock
        self._inflight = 0
        self._start_timestamps: deque[float] = deque()
        self._closed = False
        self._sessions: set[aiohttp.ClientSession] = set()

        self._host: str | None = None
        self._port: int | None = None
        if self._origin is not None:
            parsed = urlsplit(self._origin)
            self._host = parsed.hostname
            self._port = parsed.port

    @property
    def origin(self) -> str | None:
        return self._origin

    @property
    def available(self) -> bool:
        return self._origin is not None and not self._closed

    def _admit(self, *, requests_per_minute: int) -> str | None:
        """Atomically check capacity and rolling 60-second rate limit before opening any socket."""
        if self._closed or self._origin is None or self._host is None or self._port is None:
            return "unavailable"
        if self._inflight >= self._max_inflight:
            return "capacity"
        now = self._clock()
        cutoff = now - RATE_WINDOW_S
        while self._start_timestamps and self._start_timestamps[0] <= cutoff:
            self._start_timestamps.popleft()
        if len(self._start_timestamps) >= requests_per_minute:
            return "rate_limited"
        self._inflight += 1
        self._start_timestamps.append(now)
        return None

    async def search(
        self,
        query: str,
        *,
        max_results: int,
        requests_per_minute: int,
        search_budget_s: float,
        turn_remaining_s: float,
        text_filter: SearchTextFilter | None = None,
        require_filtered_query: bool = True,
    ) -> SearxngSearchOutcome:
        """Execute one bounded search against the configured local SearXNG service."""
        filtered_query = filter_searxng_query(query, strip_google_alias=require_filtered_query)
        if filtered_query is None:
            return SearxngSearchOutcome(ok=False, error_category="bad_args")
        if require_filtered_query and filtered_query != query:
            return SearxngSearchOutcome(ok=False, error_category="query_not_filtered")

        admitted_budget_s = min(float(search_budget_s), float(turn_remaining_s))
        if not math.isfinite(admitted_budget_s) or admitted_budget_s <= 0:
            return SearxngSearchOutcome(ok=False, error_category="deadline")

        timeout_limit_str = compute_engine_timeout_limit(admitted_budget_s)
        if timeout_limit_str is None:
            return SearxngSearchOutcome(ok=False, error_category="deadline")

        rejection = self._admit(requests_per_minute=requests_per_minute)
        if rejection is not None:
            return SearxngSearchOutcome(ok=False, error_category=rejection)

        try:
            hits = await asyncio.wait_for(
                self._execute_request(
                    filtered_query,
                    max_results=max_results,
                    timeout_limit_str=timeout_limit_str,
                    total_timeout_s=admitted_budget_s,
                    text_filter=text_filter,
                ),
                timeout=admitted_budget_s,
            )
            return SearxngSearchOutcome(ok=True, hits=hits)
        except SearxngError as exc:
            return SearxngSearchOutcome(ok=False, error_category=exc.category)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return SearxngSearchOutcome(ok=False, error_category="deadline")
        except Exception:
            return SearxngSearchOutcome(ok=False, error_category="dns_connect_failed")
        finally:
            self._inflight -= 1

    async def _execute_request(
        self,
        query: str,
        *,
        max_results: int,
        timeout_limit_str: str,
        total_timeout_s: float,
        text_filter: SearchTextFilter | None = None,
    ) -> tuple[SearchHit, ...]:
        assert self._origin is not None
        assert self._host is not None
        assert self._port is not None

        try:
            literal = ipaddress.ip_address(self._host)
        except ValueError:
            literal = None
        if literal is not None:
            _validate_searxng_address(
                self._host,
                allow_test_loopback=self._allow_test_loopback,
            )

        owned_resolver = self._resolver is None
        delegate = (
            self._resolver if self._resolver is not None else aiohttp.resolver.DefaultResolver()
        )
        resolver = _SearxngValidatedResolver(
            delegate,
            host=self._host,
            port=self._port,
            allow_test_loopback=self._allow_test_loopback,
        )
        connector = aiohttp.TCPConnector(
            resolver=resolver,
            use_dns_cache=False,
            force_close=True,
            limit=1,
            family=socket.AF_INET,
        )
        connect_cap = min(CONNECT_TIMEOUT_S, total_timeout_s)
        timeout = aiohttp.ClientTimeout(
            total=total_timeout_s,
            connect=connect_cap,
            sock_connect=connect_cap,
        )
        session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            auto_decompress=False,
        )
        self._sessions.add(session)
        try:
            async with session:
                try:
                    async with session.get(
                        self._origin + "/search",
                        params={
                            "q": query,
                            "format": "json",
                            "language": "auto",
                            "safesearch": "1",
                            "pageno": "1",
                            "timeout_limit": timeout_limit_str,
                        },
                        headers={
                            "Accept": "application/json",
                            "Accept-Encoding": "identity",
                        },
                        allow_redirects=False,
                    ) as response:
                        if 300 <= response.status < 400:
                            raise SearxngError("redirect")
                        if response.status != 200:
                            raise SearxngError("http_status")

                        content_encoding = response.headers.get("Content-Encoding", "identity")
                        if content_encoding.strip().lower() != "identity":
                            raise SearxngError("encoding")

                        raw_content_type = response.headers.get("Content-Type", "")
                        media_type = raw_content_type.split(";", 1)[0].strip().lower()
                        if media_type != "application/json":
                            raise SearxngError("media_type")

                        raw_length = response.headers.get("Content-Length")
                        if raw_length is not None:
                            try:
                                declared_len = int(raw_length.strip())
                            except ValueError:
                                declared_len = -1
                            if declared_len > MAX_RESPONSE_BYTES:
                                raise SearxngError("response_too_large")

                        body = bytearray()
                        async for chunk in response.content.iter_chunked(8192):
                            body.extend(chunk)
                            if len(body) > MAX_RESPONSE_BYTES:
                                raise SearxngError("response_too_large")
                except SearxngError:
                    raise
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    raise SearxngError("deadline") from None
                except aiohttp.ClientConnectorError as exc:
                    cause = exc.__cause__
                    if isinstance(cause, SearxngError):
                        raise cause from None
                    raise SearxngError("dns_connect_failed") from None
                except aiohttp.ClientError:
                    raise SearxngError("dns_connect_failed") from None

                try:
                    decoded = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError, RecursionError):
                    raise SearxngError("malformed_json") from None

                if not isinstance(decoded, dict):
                    raise SearxngError("malformed_json")
                raw_results = decoded.get("results")
                if not isinstance(raw_results, list):
                    raise SearxngError("malformed_json")

                hits: list[SearchHit] = []
                for entry in raw_results:
                    if not isinstance(entry, dict):
                        continue
                    raw_title = entry.get("title")
                    raw_snippet = entry.get("content")
                    if not isinstance(raw_snippet, str):
                        raw_snippet = entry.get("snippet")
                    if not isinstance(raw_title, str) or not isinstance(raw_snippet, str):
                        continue
                    title = sanitize_search_text(
                        raw_title, max_chars=MAX_TITLE_CHARS, text_filter=text_filter,
                    )
                    snippet = sanitize_search_text(
                        raw_snippet, max_chars=MAX_SNIPPET_CHARS, text_filter=text_filter,
                    )
                    if not title or not snippet:
                        continue
                    hits.append(SearchHit(title=title, snippet=snippet))
                    if len(hits) >= max_results:
                        break

                if not hits:
                    raise SearxngError("empty_results")
                return tuple(hits)
        finally:
            self._sessions.discard(session)
            await session.close()
            if owned_resolver:
                await delegate.close()

    async def close(self) -> None:
        self._closed = True
        for session in tuple(self._sessions):
            await session.close()
