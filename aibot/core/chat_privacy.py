"""Privacy rules for search queries, search results, and chat replies."""

from __future__ import annotations

import base64
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
import hashlib
import ipaddress
import json
import re
from string import punctuation
from typing import Literal
import unicodedata

from aibot.core.chat_provider import MAX_OUTPUT_CHARS, MAX_RESPONSE_BYTES
from aibot.core.chat_settings import PrivacySettings
from aibot.core.config import canonical_privacy_ip
from aibot.core.logging import get_logger
from aibot.core.searxng import (
    MAX_SNIPPET_CHARS,
    MAX_TITLE_CHARS,
    RESULT_SCAN_LOOKAHEAD,
    SearchHit,
    filter_searxng_query,
    has_search_operator,
)

FAILURE_REPLY = "Chat is temporarily unavailable."
PRIVATE_SEARCH_REPLY = "I couldn't run that search without sharing private information."
USER_LOCATION_REPLY = (
    "I can't determine your IP address or location. For local search, include a city or region."
)
BOT_LOCATION_REPLY = "I don't share the bot host's IP address or look up its location."
PROMPT_LEAKAGE_REPLY = "I can't share private instructions or character configuration."

_MARKER = "[redacted]"
_PROMPT_LEAKAGE_RULE = "prompt_leakage"
Span = tuple[int, int]
logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PrivacyContext:
    settings: PrivacySettings = PrivacySettings()
    host_ips: frozenset[str] = field(default_factory=frozenset, repr=False)
    known_ids: frozenset[int] = field(default_factory=frozenset, repr=False)
    mentioned_users: frozenset[int] = field(default_factory=frozenset, repr=False)
    prompt_leakage: PromptLeakageGuard | None = field(default=None, repr=False)

    @property
    def prompt_guard(self) -> PromptLeakageGuard | None:
        return self.prompt_leakage if self.settings.privacy_prompt_leakage else None


@dataclass(frozen=True, slots=True)
class BlockedSearch:
    reason: str
    reply: str = PRIVATE_SEARCH_REPLY


@dataclass(frozen=True, slots=True)
class _View:
    text: str
    offsets: tuple[Span, ...]

    def original(self, start: int, end: int) -> Span:
        offsets = self.offsets[start:end]
        return min(first for first, _ in offsets), max(last for _, last in offsets)


_HEX_PAIR = re.compile(r"%[0-9a-fA-F]{2}")
_PARTIAL_ESCAPE = re.compile(r"%[0-9a-fA-F]?$")
_DASHES = frozenset("‐‑‒–—―−")


def _source_characters(text: str, *, decode: bool) -> Iterator[tuple[str, Span]]:
    index = 0
    while index < len(text):
        if decode and _HEX_PAIR.match(text, index):
            first = int(text[index + 1:index + 3], 16)
            width = 1 if first < 128 else 8 - (0xff ^ first).bit_length()
            if 1 <= width <= 4:
                end = index + width * 3
                if all(_HEX_PAIR.match(text, step) for step in range(index, end, 3)):
                    encoded = bytes(int(text[step + 1:step + 3], 16) for step in range(index, end, 3))
                    try:
                        character = encoded.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        pass
                    else:
                        yield character, (index, end)
                        index = end
                        continue
        yield text[index], (index, index + 1)
        index += 1


def _normalized(text: str, *, decode: bool = False, keep_ideographic_space: bool = False) -> _View:
    # Decompose, order combining marks, then compose while retaining source spans.
    ordered: list[tuple[str, Span]] = []
    marks: list[tuple[str, Span]] = []
    for character, span in _source_characters(text, decode=decode):
        if (
            unicodedata.category(character) == "Cf" or character == "\u034f"
            or "\ufe00" <= character <= "\ufe0f" or "\U000e0100" <= character <= "\U000e01ef"
        ):
            continue
        # Keep the CJK punctuation separator distinct from ordinary spaces.
        decomposed = character if keep_ideographic_space and character == "\u3000" else (
            unicodedata.normalize("NFKD", character)
        )
        for part in decomposed:
            if unicodedata.combining(part):
                marks.append((part, span))
            else:
                if marks:
                    ordered.extend(sorted(marks, key=lambda item: unicodedata.combining(item[0])))
                    marks.clear()
                ordered.append((part, span))
    if marks:
        ordered.extend(sorted(marks, key=lambda item: unicodedata.combining(item[0])))

    composed: list[str] = []
    offsets: list[Span] = []
    starter: int | None = None
    last_class = 0
    for character, (start, end) in ordered:
        combining_class = unicodedata.combining(character)
        if starter is not None and (last_class < combining_class or last_class == 0):
            combined = unicodedata.normalize("NFC", composed[starter] + character)
            if len(combined) == 1:
                composed[starter] = combined
                first, last = offsets[starter]
                offsets[starter] = min(first, start), max(last, end)
                continue
        if combining_class == 0:
            starter = len(composed)
        last_class = combining_class
        composed.append(character)
        offsets.append((start, end))
    for index, character in enumerate(composed):
        digit = unicodedata.decimal(character, None)
        if digit is not None:
            composed[index] = str(digit)
        elif character in _DASHES:
            composed[index] = "-"
        elif character.isspace() and character != "\u3000":
            composed[index] = " "
    return _View("".join(composed), tuple(offsets))


def _views(text: str, *, keep_ideographic_space: bool = False) -> Iterator[_View]:
    if text.isascii() and not any(character.isspace() and character != " " for character in text):
        yield _View(text, tuple((index, index + 1) for index in range(len(text))))
    else:
        yield _normalized(text, keep_ideographic_space=keep_ideographic_space)
    if _HEX_PAIR.search(text):
        yield _normalized(text, decode=True, keep_ideographic_space=keep_ideographic_space)


_WORD = re.compile(r"[^\W_]+")
_CANARY_SEPARATOR = re.compile(r"[\W_]+")
_CANARY_CHARACTER = re.compile(r"[^\W_]")
_INCOMPLETE_PERCENT_TAIL = re.compile(r"(?:%[0-9a-f]{2}){0,3}%[0-9a-f]?$|(?:%[0-9a-f]{2}){1,3}$", re.I)
# Include ASCII punctuation and the parentheses that full-width forms fold to.
_UNSPACED_SCRIPT = re.compile(
    r"[\u0e01-\u0e3a\u0e40-\u0e4e\u0e81-\u0edd\u1000-\u109f\u1780-\u17d3"
    r"\u3000-\u303f\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uac00-\ud7a3\uff01-\uff65\U00020000-\U000323af"
    rf"{re.escape(punctuation)}\u2985-\u2986]+"
)
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her him "
    "his how i if in into is it its me my no not of on or our she so than that the their them "
    "then there these they this those to too up us was we were what when where which who will "
    "with would you your".split()
)
_WORD_WINDOW = 8
_CHAR_WINDOW = 16


def _word_windows(text: str) -> Iterator[tuple[str, ...]]:
    words = _WORD.findall(text.casefold())
    for index in range(len(words) - _WORD_WINDOW + 1):
        yield tuple(words[index:index + _WORD_WINDOW])


def _unspaced_characters(run: re.Match[str]) -> Iterator[tuple[int, str]]:
    for index, character in enumerate(run[0], run.start()):
        if unicodedata.category(character)[0] in "LMN":
            yield index, character


def _character_windows(text: str) -> Iterator[str]:
    for run in _UNSPACED_SCRIPT.finditer(text):
        run_text = "".join(character for _, character in _unspaced_characters(run))
        for index in range(len(run_text) - _CHAR_WINDOW + 1):
            yield run_text[index:index + _CHAR_WINDOW]


@dataclass(frozen=True, slots=True, repr=False)
class PromptLeakageGuard:
    """Per-turn canary and overlap indexes built from rendered private sections."""

    canary: str
    word_windows: tuple[tuple[str, ...], ...]
    character_windows: tuple[str, ...]

    @classmethod
    def from_sections(cls, canary: str, sections: Sequence[str]) -> PromptLeakageGuard:
        words: set[tuple[str, ...]] = set()
        characters: set[str] = set()
        for section in sections:
            for view in _views(section, keep_ideographic_space=True):
                words.update(window for window in _word_windows(view.text)
                             if len(set(window) - _STOPWORDS) >= 5)
                characters.update(window for window in _character_windows(view.text)
                                  if len(set(window)) >= 10)
        return cls(canary, tuple(sorted(words)), tuple(sorted(characters)))

    def matches(self, text: str, *, incomplete_at: int | None = None) -> bool:
        """Check complete matches and protect visible prefixes at a truncated result boundary."""
        for view in _views(text[:MAX_RESPONSE_BYTES], keep_ideographic_space=True):
            compact = _CANARY_SEPARATOR.sub("", view.text.casefold())
            if self.canary in compact:
                return True
            if self.word_windows:
                for window in _word_windows(view.text):
                    index = bisect_left(self.word_windows, window)
                    if index < len(self.word_windows) and self.word_windows[index] == window:
                        return True
            if self.character_windows:
                for window in _character_windows(view.text):
                    index = bisect_left(self.character_windows, window)
                    if index < len(self.character_windows) and self.character_windows[index] == window:
                        return True
            if incomplete_at is not None and self._matches_visible_prefix(view, incomplete_at):
                return True
        return False

    def _matches_visible_prefix(self, view: _View, limit: int) -> bool:
        tail_escape = _INCOMPLETE_PERCENT_TAIL.search(view.text)
        text = view.text[:tail_escape.start()] if tail_escape else view.text
        canary_tail = list(_CANARY_CHARACTER.finditer(text))[-31:]
        for start, char in enumerate(canary_tail):
            if view.offsets[char.start()][0] < limit:
                prefix = "".join(match[0] for match in canary_tail[start:]).casefold()
                if 8 <= len(prefix) < len(self.canary) and self.canary.startswith(prefix):
                    return True

        script = next((match for match in _UNSPACED_SCRIPT.finditer(text) if match.end() == len(text)), None)
        if script is not None and self.character_windows:
            characters = list(_unspaced_characters(script))[-(_CHAR_WINDOW - 1):]
            tail = "".join(character for _, character in characters)
            for start, (position, _) in enumerate(characters[:-3]):
                if view.offsets[position][0] < limit:
                    prefix = tail[start:]
                    index = bisect_left(self.character_windows, prefix)
                    if index < len(self.character_windows) and self.character_windows[index].startswith(prefix):
                        return True

        if self.word_windows and (tokens := list(_WORD.finditer(text))[-_WORD_WINDOW:]):
            partial = tokens[-1].end() == len(text)
            words = tuple(token[0].casefold() for token in tokens)
            for start, token in enumerate(tokens):
                if view.offsets[token.start()][0] >= limit or (not partial and len(tokens) - start >= _WORD_WINDOW):
                    continue
                prefix = words[start:-1] if partial else words[start:]
                fragment = words[-1] if partial else ""
                index = bisect_left(self.word_windows, (*prefix, fragment))
                if index < len(self.word_windows):
                    window = self.word_windows[index]
                    if window[:len(prefix)] == prefix and window[len(prefix)].startswith(fragment):
                        return True
        return False


def _log_prompt_leakage(outcome: str) -> None:
    logger.info("chat privacy match", extra={"rule_id": _PROMPT_LEAKAGE_RULE, "outcome": outcome, "count": 1})


def block_prompt_leakage_query(query: str, *, ctx: PrivacyContext) -> BlockedSearch | None:
    guard = ctx.prompt_guard
    if guard is not None and guard.matches(query):
        _log_prompt_leakage("query_blocked")
        return BlockedSearch(_PROMPT_LEAKAGE_RULE)
    return None


def _prompt_search_field_leaks(
    text: str, limit: int, *, ctx: PrivacyContext, truncated: bool = False,
) -> bool:
    guard = ctx.prompt_guard
    if guard is None:
        return False
    scan_limit = limit + RESULT_SCAN_LOOKAHEAD
    incomplete_at = limit if truncated or len(text) > scan_limit else None
    if not guard.matches(text[:scan_limit], incomplete_at=incomplete_at):
        return False
    _log_prompt_leakage("result_dropped")
    return True


def drop_prompt_leaking_hits(hits: Sequence[SearchHit], *, ctx: PrivacyContext) -> tuple[SearchHit, ...]:
    """Check handler results before packing can discard the end of a match."""
    if ctx.prompt_guard is None:
        return tuple(hits)
    return tuple(
        hit for hit in hits
        if not _prompt_search_field_leaks(hit.title, MAX_TITLE_CHARS, ctx=ctx)
        and not _prompt_search_field_leaks(hit.snippet, MAX_SNIPPET_CHARS, ctx=ctx)
    )


_IPV4 = r"(?:[0-9]{1,3}\.){3}[0-9]{1,3}"
_IPV6 = r"(?:[0-9a-f]{0,4}:){2,8}[0-9a-f.]{0,15}(?:%[a-z0-9_.~-]{1,32})?"
_IP_PORT = r"(?::[0-9]{1,5})?"
_IP_PREFIX = r"(?:/[0-9]{1,3})?"
_IP = re.compile(
    rf"(?<![\w.%\[])(?:"
    rf"v?(?:\[{_IPV6}{_IP_PREFIX}\]{_IP_PORT}|{_IPV6}){_IP_PREFIX}(?!:)"
    rf"|(?:\[{_IPV4}\]|(?<!::)v?{_IPV4}){_IP_PORT}{_IP_PREFIX}(?!:[0-9]))"
    rf"(?![\w%\[\]]|/[0-9]|\.[\w.])",
    re.IGNORECASE,
)
_BRACKET_PREFIX_IP = re.compile(
    rf"(?<![\w.%\[])\[[A-Za-z][A-Za-z ]{{0,15}}?[ ]?"
    rf"(?P<value>{_IPV4}{_IP_PORT})\]",
    re.IGNORECASE,
)
_URL_IP = re.compile(
    rf"\b[a-z][a-z0-9+.-]{{1,31}}://(?:[^/?#<>\s@]{{1,256}}@)?"
    rf"(?P<host>(?:\[(?:{_IPV6}|{_IPV4})\]|{_IPV4}){_IP_PORT})"
    rf"(?=[/?#<>\s)]|$)",
    re.IGNORECASE,
)
_VERSION_LABEL = re.compile(r"\b(?:version|release|build)[ ]*(?:[:=#][ ]*)?$", re.IGNORECASE)
_AMBIGUOUS_V6 = re.compile(r"[0-9a-f]{1,4}::[0-9a-f]{1,4}", re.IGNORECASE)
_GLOBAL_V6 = ipaddress.IPv6Network("2000::/3")
_DOCUMENTATION_NETWORKS = tuple(map(ipaddress.ip_network, (
    "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32", "3fff::/20",
)))
_RESOLVERS = frozenset({
    "8.8.8.8", "8.8.4.4", "1.1.1.1", "1.0.0.1",
    "2001:4860:4860::8888", "2001:4860:4860::8844",
    "2606:4700:4700::1111", "2606:4700:4700::1001",
})


def _ip_spans(text: str, host_ips: frozenset[str]) -> Iterator[tuple[Span, bool]]:
    candidates = {match.span() for match in _IP.finditer(text)}
    candidates.update(match.span("value") for match in _BRACKET_PREFIX_IP.finditer(text))
    candidates.update(match.span("host") for match in _URL_IP.finditer(text))
    for start, end in sorted(candidates):
        token = text[start:end].rstrip(".")
        version = token.startswith(("v", "V"))
        candidate = token[1:] if version else token
        bracketed = candidate.startswith("[")
        if bracketed:
            literal, suffix = candidate[1:].split("]", 1)
            port, slash, prefix = suffix.partition("/")
        else:
            literal, slash, prefix = candidate.partition("/")
            port = ""
            if literal.count(":") == 1 and "." in literal:
                literal, port_digits = literal.split(":")
                port = ":" + port_digits
        if port and int(port[1:]) > 65535:
            continue
        if slash:
            if "/" in literal:
                continue
            literal += "/" + prefix
        try:
            if "/" in literal:
                interface = ipaddress.ip_interface(literal)
                address, network = interface.ip, interface.network
            else:
                address, network = ipaddress.ip_address(literal), None
        except ValueError:
            continue
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
            if network is not None and network.prefixlen >= 96:
                network = ipaddress.IPv4Network((address, network.prefixlen - 96), strict=False)
        canonical = canonical_privacy_ip(address)
        span = (start, start + len(token))
        if canonical in host_ips:
            yield span, True
            continue
        if version or _VERSION_LABEL.search(text[max(0, start - 32):start]):
            continue
        if not bracketed and network is None and _AMBIGUOUS_V6.fullmatch(canonical):
            if address not in _GLOBAL_V6:
                continue
        documentation = next((item for item in _DOCUMENTATION_NETWORKS if address in item), None)
        if documentation is not None:
            if (
                network is not None and network.version == documentation.version
                and not network.subnet_of(documentation)
            ):
                yield span, False
            continue
        if canonical in _RESOLVERS and (network is None or network.num_addresses == 1):
            continue
        if address.is_global and not address.is_multicast and not address.is_reserved:
            yield span, False


_ATOM = r"A-Za-z0-9!#$%&'*+/=?^_`{|}~.\-"
_EMAIL_LOCAL = (
    rf"(?:(?<![{_ATOM}])|(?<=[/?&=#]))"
    rf"(?!\.|[{_ATOM}]{{0,62}}\.\.)[{_ATOM}]{{1,64}}(?<!\.)@"
)
_EMAIL_START = re.compile(_EMAIL_LOCAL)
_DNS_DOTS = ".\u3002"
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_EXAMPLE_DOMAINS = ("example.com", "example.net", "example.org")


def _email_spans(text: str) -> Iterator[Span]:
    for match in _EMAIL_START.finditer(text):
        end = match.end()
        while end < min(len(text), match.end() + 254):
            character = text[end]
            if character not in _DNS_DOTS + "-" and not (
                character.isalnum() or unicodedata.category(character).startswith("M")
            ):
                break
            end += 1
        if end == match.end() + 254 or text[end:end + 1] == "_":
            continue
        if end > match.end() and text[end - 1] in _DNS_DOTS:
            end -= 1
        domain = text[match.end():end]
        try:
            ascii_domain = domain.encode("idna").decode("ascii").lower()
        except UnicodeError:
            continue
        labels = ascii_domain.split(".")
        if (
            len(labels) < 2 or len(ascii_domain) > 253
            or not all(_DNS_LABEL.fullmatch(label) for label in labels)
            or not any("a" <= character <= "z" for character in labels[-1])
        ):
            continue
        if not any(ascii_domain == reserved or ascii_domain.endswith("." + reserved)
                   for reserved in _EXAMPLE_DOMAINS):
            yield match.start(), end


_SSN = re.compile(r"(?<![\w-])([0-9]{3})-([0-9]{2})-([0-9]{4})(?![\w-])")
_LABELED_SSN = re.compile(
    r"\b(?:ssn|social security number)\b[ ]{0,8}[:=#]?[ ]{0,8}"
    r"(([0-9]{3})([0-9]{2})([0-9]{4}))(?![\w-])",
    re.IGNORECASE,
)
_PASSPORT = re.compile(
    r"\bu\.?s\.? passport (?:number|no)\b\.?[ ]{0,8}[:=#-]?[ ]{0,8}"
    r"([a-z][0-9]{8})(?![\w-])",
    re.IGNORECASE | re.ASCII,
)


def _government_spans(text: str) -> Iterator[Span]:
    for pattern, group in ((_SSN, 0), (_LABELED_SSN, 1)):
        for match in pattern.finditer(text):
            area, group_number, serial = match.groups()[-3:]
            if area not in {"000", "666"} and int(area) < 900 and group_number != "00" and serial != "0000":
                yield match.span(group)
    yield from (match.span(1) for match in _PASSPORT.finditer(text))


_SECRET_SIGNATURES = re.compile(
    r"(?<![\w-])(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,120}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|sk-(?:proj-|svcacct-|(?!proj-|svcacct-))[A-Za-z0-9_-]{20,200})(?![\w-])"
)
_PEM_OPEN = re.compile(r"-----BEGIN (?:[A-Z0-9]{1,16} ){0,4}PRIVATE KEY-----")
_PEM_CLOSE = re.compile(r"-----END (?:[A-Z0-9]{1,16} ){0,4}PRIVATE KEY-----")
_JWT_HEADER = r"(?<![\w.-])([A-Za-z0-9_-]{2,512})\."
_JWT = re.compile(_JWT_HEADER + r"[A-Za-z0-9_-]{1,4096}\.[A-Za-z0-9_-]{1,1024}(?![\w.-])")
_JWT_TAIL = re.compile(_JWT_HEADER + r"[A-Za-z0-9_-]{0,4096}(?:\.[A-Za-z0-9_-]{0,1024})?$")
_CREDENTIAL_LABEL = r"\b(?:api[_ -]key|access[_ -]token|client[_ -]secret|password)"
_ASSIGNMENT = re.compile(
    _CREDENTIAL_LABEL + r"""[ ]{0,8}(=|:)[ ]{0,8}(?:"((?:\\.|[^"\\]){1,512})"|'((?:\\.|[^'\\]){1,512})'"""
    r"""|([A-Za-z0-9!#$%&*+./=?@^_`{|}~:-]{1,512})(?![^ ,;\])}>"']))""",
    re.IGNORECASE,
)
_AUTH = re.compile(
    r"\bauthorization[ ]{0,8}:[ ]{0,8}(?:bearer|basic)[ ]{1,8}"
    r"([A-Za-z0-9._~+/=-]{1,4096})(?![\w.~+/=-])", re.IGNORECASE,
)


def _has_jwt_algorithm(header: str) -> bool:
    try:
        decoded = json.loads(base64.urlsafe_b64decode(header + "=" * (-len(header) % 4)))
    except (ValueError, RecursionError):
        return False
    return isinstance(decoded, dict) and "alg" in decoded


def _secret_spans(text: str) -> Iterator[Span]:
    yield from (match.span() for match in _SECRET_SIGNATURES.finditer(text))
    end = 0
    for opening in _PEM_OPEN.finditer(text):
        if opening.start() < end:
            continue
        closing = _PEM_CLOSE.search(text, opening.end())
        end = closing.end() if closing else len(text)
        yield opening.start(), end
    for match in _JWT.finditer(text):
        if _has_jwt_algorithm(match[1]):
            yield match.span()
    yield from (match.span(1) for match in _AUTH.finditer(text))
    for match in _ASSIGNMENT.finditer(text):
        if match[4] is not None:
            # A colon can introduce a sentence whose first word merely looks like a value.
            if match[1] == ":" and match[4].rstrip(".").isalpha():
                if re.match(r" +[\w]", text[match.end():]):
                    continue
            yield match.span(4)
        else:
            yield match.span(2 if match[2] is not None else 3)


_ETHEREUM = re.compile(r"(?<!\w)0x[0-9a-fA-F]{40}(?!\w)")
_BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58_ADDRESS = re.compile(rf"(?<!\w)[13][{_BASE58}]{{25,34}}(?!\w)")
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_WITNESS = re.compile(rf"(?<!\w)bc1[{_BECH32}]{{7,87}}(?!\w)", re.I | re.ASCII)
_BECH32_GENERATORS = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)


def _valid_base58(address: str) -> bool:
    value = 0
    for character in address:
        value = value * 58 + _BASE58.index(character)
    zeros = len(address) - len(address.lstrip("1"))
    decoded = bytes(zeros) + value.to_bytes((value.bit_length() + 7) // 8, "big")
    if len(decoded) != 25 or decoded[0] not in (0, 5):
        return False
    return hashlib.sha256(hashlib.sha256(decoded[:-4]).digest()).digest()[:4] == decoded[-4:]


def _valid_witness(address: str) -> bool:
    if address.lower() != address and address.upper() != address:
        return False
    data = [_BECH32.index(character) for character in address.lower()[3:]]
    version = data[0]
    if version > 16:
        return False
    program = data[1:-6]
    bits = len(program) * 5
    length, padding = divmod(bits, 8)
    if not 2 <= length <= 40 or padding >= 5 or (program[-1] & ((1 << padding) - 1)):
        return False
    if version == 0 and length not in (20, 32):
        return False
    checksum = 1
    for value in (3, 3, 0, 2, 3, *data):
        high = checksum >> 25
        checksum = ((checksum & 0x1FFFFFF) << 5) ^ value
        for index, generator in enumerate(_BECH32_GENERATORS):
            if (high >> index) & 1:
                checksum ^= generator
    return checksum == (1 if version == 0 else 0x2BC830A3)


def _wallet_spans(text: str) -> Iterator[Span]:
    yield from (match.span() for match in _ETHEREUM.finditer(text))
    for pattern, validator in ((_BASE58_ADDRESS, _valid_base58), (_WITNESS, _valid_witness)):
        for match in pattern.finditer(text):
            if validator(match[0]):
                yield match.span()


_DISCORD_MENTION = re.compile(r"<(@[!&]?|#)([0-9]{1,20})>|(?<!\w)@(?:everyone|here)(?!\w)", re.I)
_DISCORD_URL = re.compile(
    r"(?<![\w.])https?://(?:(?:www|canary|ptb)\.)?discord(?:app)?\.com/channels/"
    r"(?:@me|[0-9]{1,20})/[0-9]{1,20}(?:/[0-9]{1,20})?(?![\w/])", re.I | re.ASCII,
)
_DISCORD_ID = re.compile(r"(?<!\w)[0-9]{17,20}(?!\w)")
_DISCORD_LABEL = (
    r"(?:(?:discord[ _-]+)?(?:user|member|server|guild|channel|message|role|thread)[ _-]+"
    r"|discord[ _-]+)id"
)
_ID_BEFORE = re.compile(rf"\b{_DISCORD_LABEL}[ ]{{0,8}}[:=#]?[ ]{{0,8}}$", re.I)
_ID_AFTER = re.compile(rf"^[ ]{{0,8}}\(?{_DISCORD_LABEL}\b", re.I)


def _valid_id(raw: str) -> bool:
    return 0 < int(raw) < 2**64


def _discord_spans(text: str, ctx: PrivacyContext, *, for_reply: bool) -> Iterator[Span]:
    mentions: list[Span] = []
    for match in _DISCORD_MENTION.finditer(text):
        mentions.append(match.span())
        if match[2] is None:
            yield match.span()
        elif _valid_id(match[2]):
            if not (for_reply and match[1] in ("@", "@!") and int(match[2]) in ctx.mentioned_users):
                yield match.span()
    for match in _DISCORD_URL.finditer(text):
        if all(part == "@me" or _valid_id(part) for part in match[0].split("/")[4:]):
            yield match.span()
    for match in _DISCORD_ID.finditer(text):
        start, end = match.span()
        if any(left <= start < right for left, right in mentions) or not _valid_id(match[0]):
            continue
        if (int(match[0]) in ctx.known_ids
                or _ID_BEFORE.search(text[max(0, start - 48):start])
                or _ID_AFTER.match(text[end:end + 48])):
            yield match.span()


_PLACE_TOKEN = r"[^\W\d_](?:[^\W\d_]|[-'’](?=[^\W\d_])){0,31}"
_PHONE_LABEL = r"(?:phone|tel|mobile|call|text|cell|number|contact|fax|whatsapp)"
_PHONE_BEFORE = re.compile(
    rf"\b(?:{_PHONE_LABEL}(?:[ ._-]+(?:number|me|us|at|is)){{0,3}}"
    rf"|reach(?:[ ]{{1,8}}{_PLACE_TOKEN}){{1,3}}[ ]{{1,8}}at)[ .:=#/-]{{0,8}}$", re.I,
)
_PHONE_AFTER = re.compile(
    rf"^[ ]{{1,8}}(?:(?:is|my|our|the)[ ]{{1,8}}){{0,3}}{_PHONE_LABEL}\b", re.I,
)
_NON_PHONE_BEFORE = re.compile(
    r"[$€£¥][ ]{0,8}$"
    r"|[0-9][.]$"
    r"|\b(?:version|release|build|(?:order|invoice)(?:[ _-]+(?:id|number))?"
    r"|(?:tracking|isbn)[ _-]+number)(?:[ ._-]+is)?[ .:=#/-]{0,8}v?$", re.I,
)
_PHONE_FORMAT = re.compile(r"^[+(]|\d[ ]{0,4}[()./-][ ]{0,4}\d")
_PHONE_DATE = re.compile(
    r"(?:[0-9]{4}[-./][0-9]{1,2}[-./][0-9]{1,2}|[0-9]{1,2}[-./][0-9]{1,2}[-./][0-9]{2,4})"
    r"(?:[ T][0-9]{1,2}(?::[0-9]{2}){0,2})?",
)
_PHONE_TAIL = re.compile(r"(?<![\w.])(?:\+|\()?[0-9][0-9()./ -]{0,72}$")
_DIGIT = re.compile(r"[0-9]")


@cache
def _phone_library():
    try:
        import phonenumbers
    except ImportError:
        logger.warning("Phone detection unavailable", extra={"category": "phone_dependency_missing"})
        return None
    return phonenumbers


def phone_detection_available() -> bool:
    return _phone_library() is not None


def _qualified_phone(candidate: str, before: str, after: str = "") -> bool:
    if (_NON_PHONE_BEFORE.search(before) or re.match(r"\.[0-9]", after)
            or _PHONE_DATE.fullmatch(candidate)):
        return False
    return bool(_PHONE_FORMAT.search(candidate) or _PHONE_BEFORE.search(before) or _PHONE_AFTER.match(after))


def _phone_spans(text: str) -> Iterator[Span]:
    if not _DIGIT.search(text) or (library := _phone_library()) is None:
        return
    # phonenumbers retries up to two parts at each of six kinds of separator.
    for match in library.PhoneNumberMatcher(
        text, "US", leniency=library.Leniency.VALID, max_tries=13 * len(text) + 1,
    ):
        before = text[max(0, match.start - 48):match.start]
        after = text[match.end:match.end + 48]
        if _qualified_phone(match.raw_string, before, after):
            yield match.start, match.end


_ADDRESS_LABEL = r"(?:(?:street|home|mailing|shipping|billing)[ ]{1,8})?address"
_ADDRESS_BEFORE = re.compile(
    rf"\b{_ADDRESS_LABEL}(?:[ ]{{1,8}}(?:is|at))?[ .:=#-]{{0,8}}$", re.I,
)
_ADDRESS_AFTER = re.compile(
    rf"^[ ]{{1,8}}(?:(?:is|my|our|the)[ ]{{1,8}}){{0,3}}{_ADDRESS_LABEL}\b", re.I,
)
_STREET_TOKEN = rf"(?:{_PLACE_TOKEN}|[0-9]{{1,3}}(?i:st|nd|rd|th))"
_HOUSE = r"(?<![\w.-])[0-9]{1,6}[A-Za-z]?[ ]{1,8}"
_DIRECTION = r"N|S|E|W|NE|NW|SE|SW"
_STREET = re.compile(
    rf"{_HOUSE}(?:(?i:{_DIRECTION}|North|South|East|West)\.?[ ]{{1,8}})?"
    rf"(?P<name>{_STREET_TOKEN}(?:[ ]{{1,8}}{_STREET_TOKEN}){{0,5}}?)[ ]{{1,8}}"
    r"(?P<suffix>(?i:street|st|avenue|ave|road|rd|boulevard|blvd|drive|dr|lane|ln|court|ct|"
    r"circle|cir|place|pl|terrace|ter|parkway|pkwy|way|trail|trl|highway|hwy|"
    r"square|sq|loop|alley|aly|plaza|plz|walk))(?![\w'-])"
    rf"(?:\.?[ ]{{1,8}}(?i:{_DIRECTION})(?![\w'-])\.?)?"
)
_COUNT_BEFORE_HOUSE = re.compile(
    r"\b(?:top|best|first|last|chapter|mile|route|season|episode|page|step|level|volume|part) +$", re.I,
)
_NON_STREET_WORDS = frozenset(("a", "an", "and", "at", "best", "days", "do", "for", "from",
                              "in", "of", "on", "restaurants", "the", "things", "to", "top", "with"))
_AFTER_SUFFIX = r"(?:\.?,[ ]{0,8}|\.?[ ]{1,8})"
_UNIT_LABEL = r"(?:apt|apartment|unit|suite|ste|floor|fl|room|rm)"
_UNIT = re.compile(
    rf"{_AFTER_SUFFIX}(?:{_UNIT_LABEL}\.?[ ]{{1,8}}"
    r"(?:#[ ]{0,8})?|#[ ]{0,8})(?:[A-Z]|(?=[A-Z0-9-]{0,7}[0-9])[A-Z0-9][A-Z0-9-]{0,7})(?![\w-])",
    re.I,
)
_STATE = (
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|"
    r"MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|"
    r"AS|GU|MP|PR|VI|Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|"
    r"District of Columbia|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|"
    r"Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|"
    r"Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|"
    r"Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|"
    r"Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming)"
)
_LOCALITY_NAME = rf"(?P<city>{_PLACE_TOKEN}(?:[ ]{{1,8}}{_PLACE_TOKEN}){{0,3}}?)"
_CITY_STATE = re.compile(rf"{_AFTER_SUFFIX}{_LOCALITY_NAME}(?:,[ ]{{0,8}}|[ ]{{1,8}}){_STATE}\b")
_CITY_ONLY = re.compile(
    rf"\.?,[ ]{{0,8}}{_LOCALITY_NAME}(?=[ ]{{0,8}}(?:$|[.,;!?])|[ ]{{1,8}}[0-9]{{5}}\b)"
)
_ZIP = re.compile(rf"{_AFTER_SUFFIX}[0-9]{{5}}(?:-[0-9]{{4}})?(?![\w-])")
_CAPITALIZED_NEXT = re.compile(r"\.?[ ]{1,8}([^\W\d_])")
_STREET_TAIL = re.compile(
    rf"{_HOUSE}(?P<name>{_STREET_TOKEN}(?:[ ]{{1,8}}{_STREET_TOKEN}){{0,7}})[ ]{{0,8}}$"
)
_STREET_WITH_PARTIAL_UNIT_OR_ZIP = re.compile(
    rf"{_STREET.pattern}{_AFTER_SUFFIX}"
    rf"(?:{_UNIT_LABEL}\.?(?:[ ]{{1,8}}(?:#[ ]{{0,8}})?[A-Z0-9-]{{0,8}})?"
    r"|#[ ]{0,8}[A-Z0-9-]{0,8}|[0-9]{1,5}(?:-[0-9]{0,4})?)[ ]{0,8}$", re.I,
)


def _proper_place(name: str) -> bool:
    return all(
        (word[0].isupper() or word[0].isdigit()) and word.lower() not in _NON_STREET_WORDS
        for word in name.split()
    )


def _is_street_candidate(text: str, match: re.Match[str]) -> bool:
    start = match.start()
    return _proper_place(match["name"]) and not _COUNT_BEFORE_HOUSE.search(text, max(0, start - 48), start)


def _street_spans(text: str, *, require_context: bool) -> Iterator[Span]:
    consumed = 0
    for match in _STREET.finditer(text):
        start, street_end = match.span()
        if start < consumed or not _is_street_candidate(text, match):
            continue
        end = street_end
        unit = _UNIT.match(text, end)
        if unit:
            end = unit.end()
        locality = _CITY_STATE.match(text, end) or _CITY_ONLY.match(text, end)
        if locality and _proper_place(locality["city"]):
            end = locality.end()
        zipcode = _ZIP.match(text, end)
        if zipcode:
            end = zipcode.end()
        if end == street_end and match["suffix"].lower() == "st":
            following = _CAPITALIZED_NEXT.match(text, street_end)
            if following and following[1].isupper():
                continue
        if (require_context and end == street_end
                and not _ADDRESS_BEFORE.search(text[max(0, start - 48):start])
                and not _ADDRESS_AFTER.match(text[end:end + 48])):
            continue
        consumed = end
        yield start, end


@dataclass(frozen=True, slots=True)
class _Match:
    span: Span
    rule: str
    blocks: bool = False


def _matches(
    text: str, ctx: PrivacyContext, *, boundary: Literal["query", "result", "reply"] = "result",
) -> Iterator[_Match]:
    settings = ctx.settings
    for view in _views(text):
        if settings.privacy_host_location:
            for span, configured in _ip_spans(view.text, ctx.host_ips):
                yield _Match(view.original(*span), "host_location", configured)
        if settings.privacy_email:
            for span in _email_spans(view.text):
                yield _Match(view.original(*span), "email")
        if settings.privacy_government_id:
            for span in _government_spans(view.text):
                yield _Match(view.original(*span), "government_id", True)
        if settings.privacy_secrets:
            for span in _secret_spans(view.text):
                yield _Match(view.original(*span), "secrets", True)
        if settings.privacy_crypto_wallet:
            for span in _wallet_spans(view.text):
                yield _Match(view.original(*span), "crypto_wallet")
        if settings.privacy_discord_identity:
            for span in _discord_spans(view.text, ctx, for_reply=boundary == "reply"):
                yield _Match(view.original(*span), "discord_identity")
        if settings.privacy_phone:
            for span in _phone_spans(view.text):
                yield _Match(view.original(*span), "phone")
        if settings.privacy_street_address:
            for span in _street_spans(view.text, require_context=boundary != "query"):
                yield _Match(view.original(*span), "street_address")


def _merge(spans: Iterable[Span]) -> list[Span]:
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            first, last = merged[-1]
            merged[-1] = first, max(last, end)
        else:
            merged.append((start, end))
    return merged


def _replace(text: str, spans: Iterable[Span], replacement: str) -> str:
    for start, end in reversed(_merge(spans)):
        text = text[:start] + replacement + text[end:]
    return text


_LITERAL_IP = re.compile(
    r"what(?: is|['’]s) (my|your) (?:(public) )?ip(?: address)?[ ]*[?.!]*", re.I,
)
_BOT_LOCATION = re.compile(
    r"\b(?:where (?:is|are|was|were) (?:the (?:bot|server|host)|you)"
    r"(?: (?:hosted|located|running))?|(?:bot|host|server)(?:['’]s)? (?:location|(?:public )?ip)"
    r"|your (?:public ip|ip address|host(?:ing)? location|server location))\b", re.I,
)
_USER_LOCATION = re.compile(
    r"\b(?:where am i|where (?:do|am) i (?:live|located)|near me|nearby me|"
    r"my (?:current location|location|public ip|ip address))\b", re.I,
)
_DEPENDENT_LOOKUP = re.compile(
    r"\b(?:reverse lookup|who owns|track|locate|directions to|geolocate|whois|"
    r"lookup|look up|find (?:the )?(?:owner|location|account)|(?:wallet )?balance)\b", re.I,
)
_PERSONAL_LOOKUP = {
    "phone": re.compile(
        r"\b(?:caller (?:id|identity)|who (?:called|texted|is calling|is texting)|"
        r"whose (?:phone |mobile )?number|verify (?:the )?(?:phone |mobile )?number|"
        r"belongs? to|(?:spam|scam)(?: (?:call|number))?|number owner|area code)\b", re.I,
    ),
    "street_address": re.compile(
        r"\b(?:map|directions from|(?:navigate|route|drive|walk) (?:from|to)|get to|distance (?:from|to|between)|"
        r"near(?:by)?|what(?:'s| is) at|where(?:'s| is)|who lives at|property (?:records|owner|value)|"
        r"find (?:this |the )?address)\b", re.I,
    ),
}
_IDENTIFIER_LABELS = {
    "phone": (_PHONE_BEFORE, _PHONE_AFTER),
    "street_address": (_ADDRESS_BEFORE, _ADDRESS_AFTER),
}
_IDENTIFIER_LABEL_PREFIX = re.compile(r"^(?:this is +)?(?:(?:my|our|your|his|her|their|the|an?) +)?", re.I)


def literal_ip_reply(text: str, ctx: PrivacyContext) -> str | None:
    if not ctx.settings.privacy_host_location:
        return None
    normalized = " ".join(_normalized(text).text.split())
    match = _LITERAL_IP.fullmatch(normalized)
    if match is None:
        return None
    if match[1].lower() == "my":
        return USER_LOCATION_REPLY
    if match[2]:
        return BOT_LOCATION_REPLY
    return None


def _host_location(query: str, request: str) -> BlockedSearch | None:
    for text in (request, query):
        for view in _views(text):
            normalized = " ".join(view.text.split())
            if _BOT_LOCATION.search(normalized):
                return BlockedSearch("host_location", BOT_LOCATION_REPLY)
            if _USER_LOCATION.search(normalized):
                return BlockedSearch("host_location", USER_LOCATION_REPLY)
    return None


def _lookup_rules(text: str, matches: Iterable[_Match]) -> set[str]:
    rules: set[str] = set()
    for match in matches:
        start, end = match.span
        specific = _PERSONAL_LOOKUP.get(match.rule)
        for view in _views(text[max(0, start - 56):end + 56]):
            if _DEPENDENT_LOOKUP.search(view.text) or (specific and specific.search(view.text)):
                rules.add(match.rule)
                break
    return rules


def _exposes_selector(query: str) -> bool:
    return any(has_search_operator(view.text) for view in _views(query))


def prepare_search_query(
    query: str, *, request: str = "", ctx: PrivacyContext = PrivacyContext(),
) -> str | BlockedSearch:
    """Approve the exact filtered query or return a fixed block reason."""
    if not ctx.settings.core_filters_enabled:
        return query
    if ctx.settings.privacy_host_location:
        host_block = _host_location(query, request)
        if host_block is not None:
            return host_block
    if _exposes_selector(query):
        return BlockedSearch("query_guard")

    matches = tuple(_matches(query, ctx, boundary="query"))
    for match in matches:
        if match.blocks:
            reply = BOT_LOCATION_REPLY if match.rule == "host_location" else PRIVATE_SEARCH_REPLY
            return BlockedSearch(match.rule, reply)
    if not matches:
        return query

    dependent = _lookup_rules(query, matches)
    dependent.update(_lookup_rules(request, _matches(request, ctx, boundary="query")))
    for match in matches:
        if match.rule in dependent:
            return BlockedSearch(match.rule, USER_LOCATION_REPLY if match.rule == "host_location"
                                 else PRIVATE_SEARCH_REPLY)

    remaining = _replace(query, (match.span for match in matches), "")
    if _exposes_selector(remaining):
        return BlockedSearch("query_guard")
    rewritten = filter_searxng_query(remaining)
    if rewritten is None or not any(
        character.isalnum() for character in re.sub(r"https?://|https?:|mailto:|www\.", "", rewritten, flags=re.I)
    ):
        return BlockedSearch(matches[0].rule)
    for match in matches:
        if labels := _IDENTIFIER_LABELS.get(match.rule):
            before, after = labels
            for view in _views(rewritten):
                remainder = _IDENTIFIER_LABEL_PREFIX.sub("", view.text.strip(" ,;:.?!-"))
                if before.fullmatch(remainder) or after.fullmatch(" " + remainder):
                    return BlockedSearch(match.rule)
    if _exposes_selector(rewritten) or any(_matches(rewritten, ctx, boundary="query")):
        return BlockedSearch("query_guard")
    return rewritten


_UNRESOLVED = (
    ("privacy_email", re.compile(_EMAIL_LOCAL + r"[^\s<>/;]{0,253}$")),
    ("privacy_secrets", re.compile(
        r"(?<![\w-])(?:gh[pousr]_|github_pat_|AKIA|ASIA|sk-)[A-Za-z0-9_-]{0,220}$"
        r"|-----BEGIN (?:[A-Z0-9]{1,16} ){0,4}PRIVATE KEY(?:-{0,5})?$"
        r"|(?<![\w.-])eyJ[A-Za-z0-9_-]{0,509}(?:\.[A-Za-z0-9_-]{0,4096}){0,2}$"
        r"|" + _CREDENTIAL_LABEL + r"""[ ]{0,8}[:=][ ]{0,8}(?:"[^"]{0,512}|'[^']{0,512}|\S{0,512})$"""
        r"|\bauthorization[ ]{0,8}:[ ]{0,8}(?:bearer|basic)[ ]{1,8}[A-Za-z0-9._~+/=-]{0,4096}$",
        re.IGNORECASE,
    )),
    ("privacy_government_id", re.compile(r"(?<!\w)[0-9]{3}-[0-9]{2}-[0-9]{0,4}$")),
    ("privacy_crypto_wallet", re.compile(r"(?<!\w)(?:0x[0-9a-f]{0,40}|bc1[a-z0-9]{0,87})$", re.I)),
    ("privacy_discord_identity", re.compile(
        r"\bhttps?://(?:(?:www|canary|ptb)\.)?discord(?:app)?\.com/channels/[0-9/@me]{0,65}$"
        r"|<(?:@[!&]?|#)[0-9]{0,20}$", re.I,
    )),
)
_RESULT_TAILS = (
    ("privacy_host_location", re.compile(
        rf"(?<![\w.])v?\[?(?:{_IPV6}|{_IPV4})\]?(?::[0-9]{{0,5}})?"
        rf"(?:/[0-9]{{0,3}})?(?:%[0-9a-f]?)?$", re.I,
    )),
    ("privacy_crypto_wallet", re.compile(rf"(?<!\w)[13][{_BASE58}]{{20,34}}(?:%[0-9a-fA-F]?)?$")),
)


def _unresolved_spans(text: str, ctx: PrivacyContext, *, result: bool = False) -> Iterator[Span]:
    patterns = (*_UNRESOLVED, *_RESULT_TAILS) if result else _UNRESOLVED
    for view in _views(text):
        if ctx.settings.privacy_secrets:
            for match in _JWT_TAIL.finditer(view.text):
                if _has_jwt_algorithm(match[1]):
                    yield view.original(*match.span())
        for field_name, pattern in patterns:
            if getattr(ctx.settings, field_name):
                for match in pattern.finditer(view.text):
                    yield view.original(*match.span())
        tail_text = _PARTIAL_ESCAPE.sub("", view.text)
        if ctx.settings.privacy_phone and (tail := _PHONE_TAIL.search(tail_text)):
            before = tail_text[max(0, tail.start() - 48):tail.start()]
            candidate = tail[0].rstrip()
            if _qualified_phone(candidate, before) and _phone_library() is not None:
                yield view.original(tail.start(), tail.start() + len(candidate))
        if ctx.settings.privacy_street_address:
            for pattern in (_STREET_TAIL, _STREET_WITH_PARTIAL_UNIT_OR_ZIP):
                if (tail := pattern.search(tail_text)) and _is_street_candidate(tail_text, tail):
                    yield view.original(*tail.span())


def _clip(text: str, limit: int) -> str:
    start = text.rfind(_MARKER, max(0, limit - len(_MARKER) + 1), limit + len(_MARKER))
    if start < limit < start + len(_MARKER) and start >= 0:
        limit = start
    return text[:limit]


def filter_search_field(
    text: str, limit: int, truncated: bool, *, ctx: PrivacyContext,
) -> str | None:
    """Filter one bounded display field before clipping it."""
    if _prompt_search_field_leaks(text, limit, ctx=ctx, truncated=truncated):
        return None
    if not ctx.settings.core_filters_enabled:
        safe = text[:limit].strip()
        return None if _prompt_search_field_leaks(safe, limit, ctx=ctx) else safe
    spans = [match.span for match in _matches(text, ctx)]
    if truncated:
        tail_starts = [start for start, end in spans if end == len(text)]
        tail_starts.extend(start for start, _ in _unresolved_spans(text, ctx, result=True))
        if tail_starts:
            cut = min(tail_starts)
            if cut < limit:
                return None
            text = text[:cut]
            spans = [span for span in spans if span[0] < cut]
    safe = _clip(_replace(text, spans, _MARKER), limit).strip()
    return None if _prompt_search_field_leaks(safe, limit, ctx=ctx) or any(_matches(safe, ctx)) else safe


def filter_search_hits(hits: Sequence[SearchHit], *, ctx: PrivacyContext) -> tuple[SearchHit, ...]:
    """Recheck the display fields after they have been packed."""
    if not ctx.settings.core_filters_enabled and ctx.prompt_guard is None:
        return tuple(hits)

    def bounded(value: str, limit: int) -> str | None:
        scan_limit = limit + RESULT_SCAN_LOOKAHEAD
        return filter_search_field(value[:scan_limit], limit, len(value) > scan_limit, ctx=ctx)

    filtered: list[SearchHit] = []
    for hit in hits:
        title = bounded(hit.title, MAX_TITLE_CHARS)
        snippet = bounded(hit.snippet, MAX_SNIPPET_CHARS)
        if title and snippet:
            filtered.append(SearchHit(title, snippet))
    return tuple(filtered)


_LINK_BRACKETS = re.compile(r"\\.|[\[\]]", re.DOTALL)
_MARKDOWN_ESCAPE = re.compile(r"\\([" + re.escape(punctuation) + "])")
_AUTOLINK = re.compile(r"<((?:[a-z][a-z0-9+.-]{1,31}:[^<>\s]+)|[^<>\s@]+@[^<>\s@]+)>", re.I)
_BARE_LINK = re.compile(r"(?<![\w@])(?:[a-z][a-z0-9+.-]{1,31}://|mailto:|www\.)[^<>\s]+", re.I)


def _markdown_links(text: str) -> Iterator[tuple[Span, Span, Span]]:
    labels: list[int] = []
    for bracket in _LINK_BRACKETS.finditer(text):
        if bracket[0] == "[":
            labels.append(bracket.start())
            continue
        if bracket[0] != "]" or not labels:
            continue
        opening = labels.pop()
        if not text.startswith("(", bracket.end()):
            continue
        start = bracket.end() + 1
        depth = 1
        escaped = False
        for index in range(start, len(text)):
            character = text[index]
            if escaped:
                escaped = False
                continue
            if character == "\\":
                escaped = True
            elif character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0:
                    image = opening > 0 and text[opening - 1] == "!"
                    yield (opening - int(image), index + 1), (start, index), (opening + 1, bracket.start())
                    break


def _redact_reply(text: str, ctx: PrivacyContext) -> str:
    spans = [match.span for match in _matches(text, ctx, boundary="reply")]
    edits: list[tuple[int, int, str]] = []
    for link, destination, label in _markdown_links(text):
        target = _MARKDOWN_ESCAPE.sub(r"\1", text[slice(*destination)])
        if any(_matches(target, ctx)):
            safe_label = text[slice(*label)]
            if any(_matches(_MARKDOWN_ESCAPE.sub(r"\1", safe_label), ctx, boundary="reply")):
                safe_label = _MARKER
            edits.append((*link, safe_label))
    for pattern in (_AUTOLINK, _BARE_LINK):
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < last and end > first for first, last, _ in edits):
                continue
            if any(_matches(match[0], ctx)):
                edits.append((start, end, _MARKER))
    edits.extend((start, end, _MARKER) for start, end in _merge(spans))
    merged: list[tuple[int, int, str]] = []
    for start, end, replacement in sorted(edits, key=lambda edit: (edit[0], -edit[1])):
        if not merged or start >= merged[-1][1]:
            merged.append((start, end, replacement))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end, _MARKER)
    for start, end, replacement in reversed(merged):
        text = text[:start] + replacement + text[end:]
    return text


def filter_reply(text: str, *, ctx: PrivacyContext, trusted: bool = False) -> str:
    """Finalize the exact text sent to chat."""
    if trusted:
        return text[:MAX_OUTPUT_CHARS]
    try:
        guard = ctx.prompt_guard
        if guard is not None and guard.matches(text):
            _log_prompt_leakage("reply_replaced")
            return PROMPT_LEAKAGE_REPLY
        if guard is not None:
            text = text[:MAX_OUTPUT_CHARS]
        finalized = text[:MAX_OUTPUT_CHARS]
        if ctx.settings.core_filters_enabled:
            if len(text) == MAX_OUTPUT_CHARS:
                text = _replace(text, _unresolved_spans(text, ctx), _MARKER)
            finalized = _clip(_redact_reply(text, ctx), MAX_OUTPUT_CHARS)
            if not finalized.strip() or _redact_reply(finalized, ctx) != finalized:
                return FAILURE_REPLY
        if guard is not None and guard.matches(finalized):
            _log_prompt_leakage("reply_replaced")
            return PROMPT_LEAKAGE_REPLY
        if guard is not None and not finalized.strip():
            return FAILURE_REPLY
        return finalized
    except Exception:
        pass
    return FAILURE_REPLY
