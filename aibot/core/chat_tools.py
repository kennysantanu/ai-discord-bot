"""Chat tool registry, JSON-schema subset validation, and two-request turn orchestration."""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from itertools import islice
import json
import re
from secrets import token_hex
import time
from typing import Any
import unicodedata

from aibot.core.chat_privacy import (
    BlockedSearch,
    BOT_LOCATION_REPLY,
    PRIVATE_SEARCH_REPLY,
    PrivacyContext,
    USER_LOCATION_REPLY,
    block_prompt_leakage_query,
    drop_prompt_leaking_hits,
    filter_search_field,
    filter_search_hits,
    prepare_search_query,
)
from aibot.core.chat_prompt import estimate_tokens, remaining_result_bytes_for_context
from aibot.core.chat_provider import (
    AssistantToolCallsMessage,
    ChatMessage,
    ChatProviderError,
    DEFAULT_MAX_TOKENS,
    FullReply,
    FullTextTurn,
    MAX_OUTPUT_CHARS,
    MAX_TOOL_ARGUMENTS_BYTES,
    MAX_TOOL_WIRE_BYTES,
    ProviderMessage,
    TextTurn,
    ToolCall,
    ToolCallTurn,
    ToolResultMessage,
    serialize_provider_messages,
    serialize_tool_request_bytes,
    utf8_byte_length,
)
from aibot.core.chat_settings import (
    MAX_TOOL_TURN_TIMEOUT_S,
    MIN_TOOL_FIRST_ROUND_TIMEOUT_S,
    TOOL_ROUND_TWO_RESERVE_S,
    VALID_WEB_SEARCH_TIMEOUTS,
    derive_tool_first_round_timeout_s,
)
from aibot.core.config import Secret
from aibot.core.logging import get_logger
from aibot.core.searxng import (
    MAX_QUERY_CHARS,
    SearchHit,
    SearchTextFilter,
    SearxngClient,
    filter_searxng_query,
    pack_search_hits,
    serialize_search_hits,
)

logger = get_logger(__name__)

TOOL_MAX_CALLS = 1
WEB_SEARCH_TOOL_NAME = "web_search"
WEB_SEARCH_TOOL_LABEL = "Web search"
WEB_SEARCH_TOOL_DESCRIPTION = (
    "Search the public web for up-to-date facts or general reference information. "
    "Use short public search terms from the current user request without private context or secrets."
)
WEB_SEARCH_PARAMETERS: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Public search query terms.",
            "minLength": 1,
            "maxLength": MAX_QUERY_CHARS,
        }
    },
    "required": ["query"],
    "additionalProperties": False,
}

_RECOVERABLE_ROUND_ONE_ERRORS = frozenset(
    {
        "deadline",
        "transport_error",
        "upstream_status",
        "invalid_response",
        "response_too_large",
    }
)
_MINIMAL_RESULT_PROBE = serialize_search_hits((SearchHit(title="a", snippet="b"),))
_PRIVATE_SEARCH_NOTE = '{"results":[],"note":"search not run: private information"}'
_EMPTY_SEARCH_NOTE = '{"results":[],"note":"no usable search results"}'
_BLOCKED_ARGUMENTS = '{"query":"[redacted]"}'
_RETRY_WIRE_HEADROOM = len(b',"reasoning_effort":"none"')
_SEARCH_CALL_ID_BYTES = 8

SEARCH_SUBJECT_REPLY = "What would you like me to search for?"
SEARCH_ANSWER_REPLY = "The web search succeeded, but I couldn't provide an answer."
_SEARCH_TIMEOUT_REPLY = "The web search timed out."
_SEARCH_EMPTY_REPLY = "The web search returned no usable results."
_SEARCH_DISABLED_REPLY = "Web search is disabled."
_SEARCH_RATE_LIMIT_REPLY = "The web search was rate limited."
_SEARCH_FAILED_REPLY = "The web search failed."
_SEARCH_STATUS_BY_ERROR = {
    "unavailable": _SEARCH_DISABLED_REPLY,
    "deadline": _SEARCH_TIMEOUT_REPLY,
    "empty_results": _SEARCH_EMPTY_REPLY,
    "rate_limited": _SEARCH_RATE_LIMIT_REPLY,
}
SEARCH_STATUS_REPLIES = frozenset({
    SEARCH_SUBJECT_REPLY, SEARCH_ANSWER_REPLY, _SEARCH_FAILED_REPLY,
    PRIVATE_SEARCH_REPLY, BOT_LOCATION_REPLY, USER_LOCATION_REPLY,
    *_SEARCH_STATUS_BY_ERROR.values(),
})
# The text detector misses unquoted JSON keys, tool_input and other
# unrecognized payload keys, zero-width characters inside tag names,
# HTML-escaped markup, bare <invoke>name</invoke>, and functions.name({...}).
_TEXT_TOOL_CALL_MARKER = re.compile(
    r"(?<!\w)<\s*(?:"
    r"[^\s<>]{0,16}(?:"
    r"(?:tool_calls?|function_calls?)(?=\s*/?>|\s*=|\s+[a-z_:])"
    r"|(?:invoke|function|parameter)"
    r"(?=\s+(?:[a-z_:][\w:.-]*\s+)*[a-z_:][\w:.-]*\s*=[^<>]*>)"
    r")"
    r"|\|(?:tool_calls?(?:_begin)?|python_tag)\|>"
    r"|\|channel\|>\s*commentary\s+to=functions\.[a-z_]\w*"
    r")|\[tool_calls\]"
)
_BRACKETED_TOOL_CALL = re.compile(
    r"\[(?![^][]*\bfor\b)\s*[a-z_]\w*\(\s*"
    r"""(?:(?:[^]["']|"(?:[^"\\]++|\\.)*+"|'(?:[^'\\]++|\\.)*+')*?,\s*)?"""
    r"[a-z_]\w*\s*=(?!=)[^][]*\)\s*\]"
)
_JSON_CALL_WINDOW_CHARS = 8192
_JSON_CALL_ARGUMENT_KEYS = frozenset({"arguments", "parameters"})
_JSON_OBJECT_START = re.compile(r"""\{(?=\s*["'])""")
_JSON_CALL_TOKEN = re.compile(
    r"""(?P<quoted>"(?:[^"\\]++|\\.)*+"|'(?:[^'\\]++|\\.)*+')(?P<colon>\s*:)?"""
    r"""|[{}\[\],]|[^\s{}\[\],"']++|["']""",
    re.DOTALL,
)
_SEARCH_DENIAL = re.compile(
    r"(?:^\W*no\s+internet\s+access|\bI(?:"
    r"(?:(?:['’]m|\s+am)\s+(?:unable|not\s+able)\s+to"
    r"|\s+(?:can['’]t|cannot|can\s+not)"
    r"|\s+(?:don['’]t|do\s+not)\s+have\s+the\s+ability\s+to)\s+"
    r"(?:(?:currently|directly|actually)\s+)*(?:(?:search|browse)(?:[ \t]+the[ \t]+(?:internet|web))?"
    r"|access\s+the\s+(?:internet|web)|(?:access|provide)\s+real[-\s]+time\s+(?:information|data)"
    r"|do\s+a\s+web\s+search|look\s+(?:things\s+up\s+online|(?:that|it)\s+up)"
    r"|retrieve\s+live\s+information|get\s+live\s+data"
    r"|check\s+(?:the\s+web|(?:that\s+)?online))"
    r"|\s+have\s+no\s+way\s+to\s+(?:search|browse)(?:[ \t]+the[ \t]+(?:internet|web))?"
    r"|\s+(?:(?:don['’]t|do\s+not)\s+have|have\s+no)\s+"
    r"(?:internet\s+access|(?:real[-\s]+time\s+)?access\s+to\s+the\s+(?:internet|web)"
    r"|access\s+to\s+real[-\s]+time\s+(?:information|data)|real[-\s]+time\s+access)))\b"
    r"(?:[ \t]+in[ \t]+real[- \t]+time\b)?"
    r"(?:,?[ \t]+so[ \t]+I[ \t]+(?:can['’]t|cannot|can[ \t]+not)[ \t]+tell[ \t]+you\b)?",
    re.IGNORECASE,
)
_SEARCH_DENIAL_FILLER = re.compile(
    r"^\W*(?:(?:as\s+an\s+ai\s+language\s+model|as\s+a\s+language\s+model"
    r"|(?:i['’]m\s+)?sorry(?:\s+for\s+the\s+confusion)?"
    r"|i\s+apologize|i['’]m\s+afraid|but)\b\W*)+",
    re.IGNORECASE,
)
_SEARCH_DENIAL_CUTOFF_TEXT = re.compile(
    r"\b(?:(?:19|20)[0-9]{2}|(?:my\s+)?knowledge\s+cutoff|training\s+data|my\s+knowledge)\b",
    re.IGNORECASE,
)
_SEARCH_RESULT_ATTRIBUTION = re.compile(
    r"\b(?:results?|according\s+to|per\s+the\s+search)\b",
    re.IGNORECASE,
)

_DISCORD_AT_TOKEN = r"<@[!&]?\d+>|@(?:everyone|here)\b"
_DISCORD_TOKEN = re.compile(rf"{_DISCORD_AT_TOKEN}|<(?:#\d+|a?:\w+:\d+)>")
_SEARCH_MENTION = re.compile(rf"{_DISCORD_AT_TOKEN}|(?<!\w)@\w+")
_SPOILER = re.compile(r"\|\|[\s\S]*?\|\|")
_MASKED_TEXT = re.compile(
    r"^[ \t]*>>>(?=\s|$)(?P<block_quote>[\s\S]*)"
    r"|^[ \t]*>(?=[ \t]|$)(?P<line_quote>[^\n]*)"
    r"|```(?P<fenced_code>[\s\S]*?)(?:```|\Z)"
    r"|(?P<ticks>`{1,2})(?!`)(?P<inline_code>[^\n]*?)(?P=ticks)(?!`)"
    r"""|"(?:\\[^\n]|[^"\\\n])*"|“[^”\n]*”"""
    r"|(?<!\w)'(?:\\[^\n]|[^'\\\n]|'(?=\w))*'(?=\W|$)"
    r"|(?<!\w)‘[^\n]*?’(?=\W|$)",
    re.MULTILINE,
)
_EXPLICIT_SEARCH = re.compile(
    r"^(?P<leading_please>please\b[ \t]*,?[ \t]*)?"
    r"(?P<polite_question>(?:can|could|would|will)[ \t]+you[ \t]+(?:please[ \t]+)?)?"
    r"(?:(?:[/!]search\b(?:[ \t]*:)?|search[ \t]*:)(?=\s+[\w\0]|\s*\Z)"
    r"|search[ \t]+for[ \t]*:(?=\s*[\w\0]|\s*\Z)"
    r"|(?P<look_up>look[ \t]+up)\b"
    r"(?:[ \t]+for[ \t]+me\b[ \t]*[.!?]?(?=\s*\Z)"
    r"|(?:[ \t]+please\b,?)?+(?=\s+[\w\0\"'“‘]))"
    r"|(?:(?P<bare_search_for>search[ \t]+for)\b"
    r"|search[ \t]+the[ \t]+(?:web|internet)\b(?:[ \t]+please\b,?)?+(?:[ \t]+for\b)?+)"
    r"(?:[ \t]+please\b,?)?+(?=\s+[\w\0]))",
    re.IGNORECASE,
)
_NEGATED_SEARCH = re.compile(
    r"\b(?:(?:don['’]?t|doesn['’]?t|do\s+not)(?:\s+need\s+to)?"
    r"|isn['’]?t(?:\s+(?:a\s+)?need\s+to)?|never|no\s+need\s+to)\s+"
    r"(?:search|browse|look\s+(?:it\s+)?up)\b",
    re.IGNORECASE,
)
_QUESTION_WORD = re.compile(r"^(?:who|what|when|where|which|why|how)\b", re.IGNORECASE)
_SEARCH_SUBJECT_CONNECTOR = re.compile(
    r"^(?:for|from|at|to|into|and|or|when|while|if|because|so)\b", re.IGNORECASE,
)
_BARE_SEARCH_NON_SUBJECT = re.compile(
    r"^(?:"
    r"(?!(?-i:US|IT)\b)(?P<pronoun>me|myself|yourself|him|her|them|us|it)(?=\s|[.!?,:;]*(?:\s|$))"
    r"|a[ \t]+while\b(?=\s*(?:[.!?,:;]|$|(?:and|or|then|until|before|after)\b))"
    r")",
    re.IGNORECASE,
)
_FRESHNESS = re.compile(
    r"\b(?:(?:right\s+)?now|today|tonight|yesterday|last\s+night|this\s+(?:week|month|year)"
    r"|latest|current|currently|most\s+recent)\b",
    re.IGNORECASE,
)
_TRAILING_FRESHNESS = re.compile(rf"(?:\s+{_FRESHNESS.pattern})+$", re.IGNORECASE)
_SELF_REFERENCE = re.compile(
    r"\b(?:you|your|you['’]re|yours|we|us|our|me|my|i|i['’]m|i['’]ve"
    r"|said|asked|told|chat|conversation|thread|message|bot|assistant|ai"
    r"|here|server|guild|channel|role|modpack)\b",
    re.IGNORECASE,
)
_SEARCH_QUERY_PHRASE = re.compile(
    r"\b(?:weather in|weather for|forecast for"
    r"|score of|scores for|final score"
    r"|who won(?P<competition>(?: \w+(?:['’-]\w+)*){0,3}) (?:game|match|race|final|finale|championship|tournament|series"
    r"|fight|bout|election|primary|cup|league|derby|playoff|playoffs|grand prix)"
    r"|price of|stock price|release date"
    r"|(?:latest|current)(?P<version>(?: \w+){0,3}) (?:version|release)"
    r"|box office)\b",
    re.IGNORECASE,
)
_SMALL_TALK = re.compile(
    r"^(?:how are you|how['’]s it going|how is it going|what['’]s up|what is up|what['’]s new"
    r"|who['’]s online|who is online|is anyone around|is anyone here|what['’]s for dinner"
    r"|good morning|good afternoon|good evening|good night)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    "a an and are aren't as at be been being but by can can't could couldn't did didn't do does "
    "doesn't don't for from had hadn't has hasn't have haven't how if in is isn't it of on or please "
    "s should shouldn't some than that the then there these this those to was wasn't were weren't "
    "what when where which who why will with won't would wouldn't".split()
)
_CONTENT_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_GENERIC_QUERY_WORDS = frozenset(
    "version release update price cost score scores game match weather forecast date time thing stuff "
    "any good bad slow fast changed change fix fixed new latest current it that this they them those these".split()
)
_QUERY_PHRASE_STOPWORDS = _STOPWORDS | _GENERIC_QUERY_WORDS | {"so"}
_CURRENT_QUERY_STOPWORDS = _QUERY_PHRASE_STOPWORDS | frozenset(
    "guys lol lmao bro dude folks team everyone all thanks please pls".split()
)
_CURRENT_NAME_PREPOSITIONS = frozenset({"in", "at", "from", "near", "across", "around"})
_QUERY_PHRASE_CONTEXT_WORDS = 4
_POSSESSIVE_SUFFIX = re.compile(r"['’]s?\Z")
_CONTRACTION_SUFFIX = re.compile(r"'(?:d|ll|m|re|s|ve)$")
_LEADING_PLEASE = re.compile(r"^\s*please\b\s*[,]?\s*", re.IGNORECASE)


class SearchIntent(Enum):
    EXPLICIT = "explicit_search"
    CURRENT = "current_information"
    NONE = "none"


def strip_search_discord_tokens(text: str) -> str:
    return _DISCORD_TOKEN.sub(" ", text).strip()


def strip_search_spoilers(text: str) -> str:
    return _SPOILER.sub(" ", text)


def _mask_search_text(text: str) -> str:
    def mask(match: re.Match[str]) -> str:
        return re.sub(r"[^\r\n]", "\0", match[0])

    return _MASKED_TEXT.sub(mask, _SPOILER.sub(mask, text))


def _search_markup_content(match: re.Match[str]) -> str:
    if match.lastgroup is not None:
        return match[match.lastgroup]
    return match[0][1:-1]


def _has_search_subject(text: str, *, stopwords: frozenset[str] = _STOPWORDS) -> bool:
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", _FRESHNESS.sub(" ", text).casefold().replace("’", "'"))
    return any(_CONTRACTION_SUFFIX.sub("", word) not in stopwords for word in words)


def _specific_query_window(text: str, *, require_freshness: bool = False) -> str | None:
    stopwords = _CURRENT_QUERY_STOPWORDS if require_freshness else _QUERY_PHRASE_STOPWORDS
    for sentence in re.split(r"[!?]+|\.(?=[\s)\]}]|$)|[\r\n]+", text.replace("\0", " ")):
        sentence = " ".join(sentence.split())
        if require_freshness and not _FRESHNESS.search(sentence):
            continue
        for phrase in _SEARCH_QUERY_PHRASE.finditer(sentence):
            before = _FRESHNESS.sub(" ", sentence[:phrase.start()]).split()
            tail = sentence[phrase.end():]
            if require_freshness:
                tail = tail.partition(",")[0]
            words = tuple(islice(_CONTENT_WORD.finditer(tail), _QUERY_PHRASE_CONTEXT_WORDS))
            end = words[-1].end() if words else 0
            query_tail = tail[:end]
            after = _FRESHNESS.sub(" ", query_tail if require_freshness else tail).split()
            subject = phrase["competition"] or phrase["version"] or ""
            context = " ".join((
                *before[-_QUERY_PHRASE_CONTEXT_WORDS:], subject, *after[:_QUERY_PHRASE_CONTEXT_WORDS],
            ))
            if _has_search_subject(context, stopwords=stopwords):
                return phrase[0] + _TRAILING_FRESHNESS.sub("", query_tail)
    return None


def classify_search_request(
    text: str, *, character_name: str | None = None, speaker_names: Collection[str] = (),
) -> SearchIntent:
    """Classify the request after the bot's triggering mention has been removed."""
    has_mention = _SEARCH_MENTION.search(text) is not None
    text = strip_search_discord_tokens(text)
    visible = _mask_search_text(text)
    explicit = _EXPLICIT_SEARCH.match(visible)
    if explicit is not None:
        remainder = visible[explicit.end():]
        raw_remainder = text[explicit.end():]
        if explicit["look_up"]:
            first_line = re.split(r"[\r\n]", raw_remainder, maxsplit=1)[0]
            remainder = remainder[:len(first_line)]
            if raw_remainder.strip() and not remainder.strip():
                return SearchIntent.NONE
            raw_remainder = first_line
        subject = remainder.lstrip()
        raw_subject = strip_search_spoilers(raw_remainder).lstrip()
        polite = explicit["leading_please"] or explicit["polite_question"]
        if _SEARCH_SUBJECT_CONNECTOR.match(raw_subject):
            return SearchIntent.NONE
        if explicit["bare_search_for"] and (non_subject := _BARE_SEARCH_NON_SUBJECT.match(raw_subject)):
            if non_subject["pronoun"] and not _has_search_subject(raw_subject[non_subject.end():]):
                return SearchIntent.EXPLICIT
            return SearchIntent.NONE
        if subject and explicit["look_up"] and not polite:
            if not (
                subject[:1].isupper()
                or raw_subject.startswith(('"', "'", "“", "‘"))
                or _specific_query_window(subject) is not None
            ):
                return SearchIntent.NONE
        if not subject or _has_search_subject(subject):
            return SearchIntent.EXPLICIT
        if subject.startswith("\0"):
            markup = _MASKED_TEXT.search(raw_subject)
            if markup is not None and (
                not explicit["look_up"] or _has_search_subject(_search_markup_content(markup))
            ):
                return SearchIntent.EXPLICIT
        return SearchIntent.NONE
    question = " ".join(visible.replace("\0", " ").split())
    words = _CONTENT_WORD.findall(text)
    if (
        not has_mention
        and (_QUESTION_WORD.match(question) or question.endswith("?"))
        and {_POSSESSIVE_SUFFIX.sub("", word.casefold()) for word in words}.isdisjoint(
            _POSSESSIVE_SUFFIX.sub("", name.casefold()) for name in speaker_names
        )
        and (window := _specific_query_window(visible, require_freshness=True)) is not None
        and not _SMALL_TALK.match(question)
        and not _SELF_REFERENCE.search(question)
        and not _NEGATED_SEARCH.search(visible)
        and not (
            character_name
            and re.search(rf"(?<!\w){re.escape(character_name)}(?!\w)", question, re.IGNORECASE)
        )
    ):
        window_words = _CONTENT_WORD.findall(window)
        prepositions = {
            index for index, word in enumerate(window_words) if word.casefold() in _CURRENT_NAME_PREPOSITIONS
        }
        if window.casefold().startswith("price of "):
            prepositions.add(1)
        allowed_names = Counter(
            word for index, word in enumerate(window_words)
            if word[0].isupper() and (index - 1 in prepositions or index - 2 in prepositions)
        )
        capitalized_words = Counter(word for word in words[1:] if word[0].isupper())
        if not capitalized_words - allowed_names:
            return SearchIntent.CURRENT
    return SearchIntent.NONE


def derive_search_query(text: str, intent: SearchIntent) -> str:
    text = strip_search_discord_tokens(text)
    visible = _mask_search_text(text)
    if intent is SearchIntent.EXPLICIT:
        prefix = _EXPLICIT_SEARCH.match(visible)
        if prefix is not None:
            text = text[prefix.end():]
            if prefix["bare_search_for"] and _BARE_SEARCH_NON_SUBJECT.match(strip_search_spoilers(text).lstrip()):
                return ""
        visible = _MASKED_TEXT.sub(_search_markup_content, strip_search_spoilers(text)).lstrip()
    elif intent is SearchIntent.CURRENT:
        visible = _specific_query_window(visible, require_freshness=True) or ""
    else:
        visible = re.sub(r"\0+", " ", visible)
    visible = re.sub(r"[^\S\r\n]+", " ", visible)
    text = re.split(r"[\r\n]", visible, maxsplit=1)[0]
    text = _LEADING_PLEASE.sub("", text).strip().rstrip(" \t.,!?;:")
    query = text[:MAX_QUERY_CHARS].rstrip()
    return query if _has_search_subject(text) and any(char.isalnum() for char in query) else ""


def _search_call(query: str, call_id: str) -> ToolCall:
    return ToolCall(
        call_id, WEB_SEARCH_TOOL_NAME,
        json.dumps({"query": query}, ensure_ascii=False, separators=(",", ":")),
    )


def _append_tool_result(
    messages: Sequence[ProviderMessage], call: ToolCall, result: str,
) -> tuple[ProviderMessage, ...]:
    return (
        *messages,
        AssistantToolCallsMessage(tool_calls=(call,)),
        ToolResultMessage(tool_call_id=call.id, content=result),
    )


def measure_search_continuation_wire_bytes(
    model: str, messages: Sequence[ProviderMessage], query: str,
) -> int:
    """Measure the smallest search continuation, including a possible retry."""
    call = _search_call(query, bytes(_SEARCH_CALL_ID_BYTES).hex())
    probe = _append_tool_result(messages, call, _MINIMAL_RESULT_PROBE)
    return len(serialize_tool_request_bytes(model, probe, max_tool_calls=TOOL_MAX_CALLS)) + _RETRY_WIRE_HEADROOM


def _is_search_denial(reply: str) -> bool:
    reply = _SEARCH_DENIAL_FILLER.sub("", reply, count=1)
    denial = _SEARCH_DENIAL.search(reply)
    if denial is None:
        return False
    prefix = _SEARCH_DENIAL_CUTOFF_TEXT.sub(" ", reply[:denial.start()]).rstrip()
    prefix_words = _CONTENT_WORD.findall(prefix)
    if prefix_words:
        return not (
            len(prefix_words) >= 5
            or (len(prefix_words) == 4 and prefix.endswith("."))
            or any(char.isdigit() for char in prefix)
        )
    remainder = _SEARCH_DENIAL_CUTOFF_TEXT.sub(" ", reply[denial.end():])
    return not (
        any(char.isdigit() for char in remainder)
        and (
            _SEARCH_RESULT_ATTRIBUTION.search(remainder)
            or len(_CONTENT_WORD.findall(remainder)) >= 4
        )
    )


@dataclass(frozen=True, slots=True)
class ToolInvocationContext:
    """Per-invocation deadlines and bounds passed to a tool handler."""

    search_budget_s: float
    turn_remaining_s: float
    max_results: int
    requests_per_minute: int
    search_text_filter: SearchTextFilter | None = None
    require_filtered_query: bool = False


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured outcome of one tool invocation."""

    ok: bool
    hits: tuple[SearchHit, ...] = ()
    error_category: str | None = None


ToolHandler = Callable[[Mapping[str, Any], ToolInvocationContext], Awaitable[ToolResult]]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Registered chat tool metadata, JSON schema, and optional runtime handler."""

    name: str
    label: str
    description: str
    parameters: Mapping[str, Any]
    handler: ToolHandler | None = None

    def to_provider_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass(frozen=True, slots=True)
class ToolTurnOutcome:
    """Result of executing the bounded two-request chat tool loop."""

    reply: str | None
    suppressed: bool = False
    failed: bool = False
    failure_category: str | None = None
    round_one_duration_s: float | None = None
    round_two_duration_s: float | None = None
    trusted_reply: bool = False


WEB_SEARCH_METADATA_SPEC = ToolSpec(
    name=WEB_SEARCH_TOOL_NAME,
    label=WEB_SEARCH_TOOL_LABEL,
    description=WEB_SEARCH_TOOL_DESCRIPTION,
    parameters=WEB_SEARCH_PARAMETERS,
    handler=None,
)

REGISTERED_TOOL_SPECS: tuple[ToolSpec, ...] = (WEB_SEARCH_METADATA_SPEC,)


def registered_tool_specs() -> tuple[ToolSpec, ...]:
    """Return the ordered catalog of registered chat tools for UI and validation."""
    return REGISTERED_TOOL_SPECS


def registered_tool_names() -> tuple[str, ...]:
    """Return the registered tool names in display order."""
    return tuple(spec.name for spec in REGISTERED_TOOL_SPECS)


def build_runtime_tool_registry(
    search_client: SearxngClient | None,
) -> dict[str, ToolSpec]:
    """Build the runtime map of currently available tool specs with bound handlers."""
    registry: dict[str, ToolSpec] = {}
    if search_client is not None and search_client.available:

        async def _web_search_handler(
            args: Mapping[str, Any],
            ctx: ToolInvocationContext,
        ) -> ToolResult:
            outcome = await search_client.search(
                str(args["query"]),
                max_results=ctx.max_results,
                requests_per_minute=ctx.requests_per_minute,
                search_budget_s=ctx.search_budget_s,
                turn_remaining_s=ctx.turn_remaining_s,
                text_filter=ctx.search_text_filter,
                require_filtered_query=ctx.require_filtered_query,
            )
            if outcome.ok:
                return ToolResult(ok=True, hits=outcome.hits)
            return ToolResult(
                ok=False,
                error_category=outcome.error_category or "dns_connect_failed",
            )

        registry[WEB_SEARCH_TOOL_NAME] = ToolSpec(
            name=WEB_SEARCH_TOOL_NAME,
            label=WEB_SEARCH_TOOL_LABEL,
            description=WEB_SEARCH_TOOL_DESCRIPTION,
            parameters=WEB_SEARCH_PARAMETERS,
            handler=_web_search_handler,
        )
    return registry


def measure_tool_schema_bytes(specs: Sequence[ToolSpec]) -> int:
    """Measure exact UTF-8 byte length of compact serialized tool definitions."""
    serialized = json.dumps(
        [spec.to_provider_tool() for spec in specs],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return utf8_byte_length(serialized)


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _no_duplicate_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError("duplicate key")
        obj[key] = value
    return obj


def _has_control_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            return True
        if ch in ("\u2028", "\u2029"):
            return True
        if unicodedata.category(ch) in ("Cc", "Cf"):
            return True
    return False


def validate_tool_arguments(
    raw_arguments: str,
    schema: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate ``raw_arguments`` against the supported JSON-schema subset.

    Supports ``type: "object"``, ``properties`` with string/minLength/maxLength rules,
    ``required``, and ``additionalProperties: False``. Rejects duplicate JSON keys,
    control characters, blank required strings, and oversized inputs.
    """
    if not isinstance(raw_arguments, str):
        return None, "bad_args"
    try:
        if utf8_byte_length(raw_arguments) > MAX_TOOL_ARGUMENTS_BYTES:
            return None, "bad_args"
    except UnicodeEncodeError:
        return None, "bad_args"

    try:
        parsed = json.loads(raw_arguments, object_pairs_hook=_no_duplicate_pairs_hook)
    except (_DuplicateKeyError, ValueError, RecursionError):
        return None, "bad_args"

    if not isinstance(parsed, dict):
        return None, "bad_args"

    if schema.get("type") != "object":
        return None, "bad_args"

    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return None, "bad_args"

    required = schema.get("required", ())
    if not isinstance(required, (list, tuple)):
        return None, "bad_args"

    additional_allowed = schema.get("additionalProperties", True)
    if additional_allowed is False:
        for key in parsed:
            if key not in properties:
                return None, "bad_args"

    for req_key in required:
        if req_key not in parsed:
            return None, "bad_args"

    validated: dict[str, Any] = {}
    for key, value in parsed.items():
        prop_schema = properties.get(key)
        if not isinstance(prop_schema, Mapping):
            if additional_allowed is False:
                return None, "bad_args"
            validated[key] = value
            continue
        prop_type = prop_schema.get("type")
        if prop_type == "string":
            if not isinstance(value, str):
                return None, "bad_args"
            if _has_control_chars(value):
                return None, "bad_args"
            min_len = prop_schema.get("minLength")
            max_len = prop_schema.get("maxLength")
            stripped = value.strip()
            if isinstance(min_len, int) and len(stripped) < min_len:
                return None, "bad_args"
            if isinstance(max_len, int) and len(value) > max_len:
                return None, "bad_args"
            validated[key] = value
        else:
            return None, "bad_args"

    return validated, None


def _log_tool_activity(
    *,
    tool_name: str,
    duration_ms: float,
    result_count: int,
    category: str,
) -> None:
    logger.info(
        "chat tool activity",
        extra={
            "tool_name": tool_name,
            "duration_ms": round(duration_ms, 2),
            "result_count": result_count,
            "category": category,
        },
    )


def has_valid_tool_timeout_budget(tool_turn_timeout_s: int, web_search_timeout_s: int) -> bool:
    """Check the configured bounds and the 8-second first-round minimum."""
    return (
        web_search_timeout_s in VALID_WEB_SEARCH_TIMEOUTS
        and tool_turn_timeout_s <= MAX_TOOL_TURN_TIMEOUT_S
        and derive_tool_first_round_timeout_s(tool_turn_timeout_s, web_search_timeout_s)
        >= MIN_TOOL_FIRST_ROUND_TIMEOUT_S
    )


def is_text_tool_call(text: str) -> bool:
    matching_text = unicodedata.normalize("NFKC", text)
    marker_text = matching_text.replace("▁", "_").lower()
    if _TEXT_TOOL_CALL_MARKER.search(marker_text):
        return True
    if _BRACKETED_TOOL_CALL.fullmatch(marker_text.strip()) or any(
        _BRACKETED_TOOL_CALL.fullmatch(line.strip()) for line in marker_text.splitlines()
    ):
        return True
    for opening in _JSON_OBJECT_START.finditer(matching_text):
        window = matching_text[opening.end():opening.end() + _JSON_CALL_WINDOW_CHARS]
        if "name" not in window and "\\" not in window:
            continue
        keys = set()
        closers = ["}"]
        previous = "{"
        for match in _JSON_CALL_TOKEN.finditer(window):
            token = match[0]
            if token in ("{", "["):
                closers.append("}" if token == "{" else "]")
            elif token in ("}", "]"):
                if token != closers.pop() or not closers:
                    break
            elif token in ('"', "'"):
                break
            elif len(closers) == 1 and previous in ("{", ",") and match["colon"]:
                quoted = match["quoted"]
                key = quoted[1:-1]
                if "\\" in key:
                    try:
                        key = ast.literal_eval(quoted) if quoted.startswith("'") else json.loads(quoted)
                    except (SyntaxError, ValueError):
                        break
                keys.add(key)
                if "name" in keys and not _JSON_CALL_ARGUMENT_KEYS.isdisjoint(keys):
                    return True
            previous = token
    return False


def _log_provider_round(*, round_num: int, duration_ms: float, outcome: str) -> None:
    logger.debug(
        "chat tool provider round",
        extra={
            "round": round_num,
            "duration_ms": round(duration_ms, 2),
            "outcome": outcome,
        },
    )


async def run_tool_turn(
    *,
    provider: Any,
    base_url: str,
    model: str,
    api_key: Secret | None,
    session_id: str | None,
    messages: tuple[ChatMessage, ChatMessage],
    advertised_specs: Sequence[ToolSpec],
    context_tokens: int,
    tool_turn_timeout_s: int,
    web_search_timeout_s: int,
    tool_output_bytes: int,
    web_search_max_results: int,
    web_search_requests_per_minute: int,
    is_fresh: Callable[[], bool],
    clock: Callable[[], float] = time.monotonic,
    request_text: str = "",
    privacy: PrivacyContext = PrivacyContext(),
    search_query: str | None = None,
) -> ToolTurnOutcome:
    """Run a preselected search or the optional provider tool round, then synthesize."""
    projection = {"full_text": True} if privacy.prompt_guard is not None else {}
    core_filters_enabled = privacy.settings.core_filters_enabled
    search_filters_enabled = core_filters_enabled or privacy.prompt_guard is not None
    derived_first_round = derive_tool_first_round_timeout_s(
        tool_turn_timeout_s, web_search_timeout_s
    )
    if not has_valid_tool_timeout_budget(tool_turn_timeout_s, web_search_timeout_s):
        if not is_fresh():
            return ToolTurnOutcome(reply=None, suppressed=True)
        legacy_start = clock()
        try:
            legacy_reply = await provider.complete(
                base_url,
                model,
                api_key,
                list(messages),
                session_id=session_id,
                **projection,
            )
        except asyncio.CancelledError:
            raise
        except ChatProviderError as exc:
            legacy_duration = clock() - legacy_start
            _log_provider_round(round_num=1, duration_ms=legacy_duration * 1000.0, outcome=exc.category)
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category=exc.category,
                round_one_duration_s=legacy_duration,
            )
        except Exception:
            legacy_duration = clock() - legacy_start
            _log_provider_round(round_num=1, duration_ms=legacy_duration * 1000.0, outcome="transport_error")
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="transport_error",
                round_one_duration_s=legacy_duration,
            )
        legacy_duration = clock() - legacy_start
        legacy_text = legacy_reply.text if isinstance(legacy_reply, FullReply) else legacy_reply
        if not isinstance(legacy_text, str) or not legacy_text.strip():
            _log_provider_round(round_num=1, duration_ms=legacy_duration * 1000.0, outcome="empty_text")
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="invalid_response",
                round_one_duration_s=legacy_duration,
            )
        _log_provider_round(round_num=1, duration_ms=legacy_duration * 1000.0, outcome="legacy_fallback")
        return ToolTurnOutcome(
            reply=legacy_text if isinstance(legacy_reply, FullReply) else legacy_text[:MAX_OUTPUT_CHARS],
            round_one_duration_s=legacy_duration,
        )

    provider_tools = [spec.to_provider_tool() for spec in advertised_specs]
    specs_by_name = {spec.name: spec for spec in advertised_specs}
    search_spec = specs_by_name.get(WEB_SEARCH_TOOL_NAME)
    preselected = search_query is not None and search_spec is not None and search_spec.handler is not None
    first_round_cap = float(derived_first_round)

    turn_start = clock()
    turn_deadline = turn_start + float(tool_turn_timeout_s)
    round_one_duration: float | None = None
    round_two_duration: float | None = None

    async def _run_round_two(
        round_two_messages: Sequence[ProviderMessage],
    ) -> ToolTurnOutcome:
        nonlocal round_two_duration
        if not is_fresh():
            return ToolTurnOutcome(
                reply=None,
                suppressed=True,
                round_one_duration_s=round_one_duration,
            )
        remaining_s = turn_deadline - clock()
        if remaining_s <= 0:
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="deadline",
                round_one_duration_s=round_one_duration,
            )
        r2_start = clock()
        try:
            turn2 = await provider.complete_turn(
                base_url,
                model,
                api_key,
                round_two_messages,
                tools=None,
                timeout=remaining_s,
                session_id=session_id,
                max_tokens=DEFAULT_MAX_TOKENS,
                max_tool_calls=TOOL_MAX_CALLS,
                **projection,
            )
        except asyncio.CancelledError:
            raise
        except ChatProviderError as exc:
            round_two_duration = clock() - r2_start
            _log_provider_round(round_num=2, duration_ms=round_two_duration * 1000.0, outcome=exc.category)
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category=exc.category,
                round_one_duration_s=round_one_duration,
                round_two_duration_s=round_two_duration,
            )
        except Exception:
            round_two_duration = clock() - r2_start
            _log_provider_round(round_num=2, duration_ms=round_two_duration * 1000.0, outcome="transport_error")
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="transport_error",
                round_one_duration_s=round_one_duration,
                round_two_duration_s=round_two_duration,
            )

        round_two_duration = clock() - r2_start
        if isinstance(turn2, ToolCallTurn) or (
            isinstance(turn2, TextTurn)
            and (
                turn2.had_tool_calls
                or turn2.malformed_tool_calls
                or turn2.finish_reason == "tool_calls"
                or is_text_tool_call(turn2.text)
            )
        ):
            _log_provider_round(round_num=2, duration_ms=round_two_duration * 1000.0, outcome="unexpected_tool_calls")
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="invalid_response",
                round_one_duration_s=round_one_duration,
                round_two_duration_s=round_two_duration,
            )

        if not isinstance(turn2, TextTurn) or not turn2.text.strip():
            _log_provider_round(round_num=2, duration_ms=round_two_duration * 1000.0, outcome="empty_text")
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="invalid_response",
                round_one_duration_s=round_one_duration,
                round_two_duration_s=round_two_duration,
            )

        _log_provider_round(round_num=2, duration_ms=round_two_duration * 1000.0, outcome="ok")
        return ToolTurnOutcome(
            reply=turn2.text if isinstance(turn2, FullTextTurn) else turn2.text[:MAX_OUTPUT_CHARS],
            round_one_duration_s=round_one_duration,
            round_two_duration_s=round_two_duration,
        )

    if preselected:
        call = _search_call(search_query, token_hex(_SEARCH_CALL_ID_BYTES))
    else:
        # Round one: check freshness before dispatch.
        if not is_fresh():
            return ToolTurnOutcome(reply=None, suppressed=True)

        r1_remaining = turn_deadline - clock()
        if r1_remaining <= 0:
            return ToolTurnOutcome(reply=None, failed=True, failure_category="deadline")
        r1_timeout = min(first_round_cap, r1_remaining)

        r1_start = clock()
        try:
            turn1 = await provider.complete_turn(
                base_url,
                model,
                api_key,
                messages,
                tools=provider_tools,
                timeout=r1_timeout,
                session_id=session_id,
                max_tokens=DEFAULT_MAX_TOKENS,
                max_tool_calls=TOOL_MAX_CALLS,
                **projection,
            )
        except asyncio.CancelledError:
            raise
        except ChatProviderError as exc:
            round_one_duration = clock() - r1_start
            _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome=exc.category)
            if exc.category in _RECOVERABLE_ROUND_ONE_ERRORS and (turn_deadline - clock()) > 0:
                return await _run_round_two(messages)
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category=exc.category,
                round_one_duration_s=round_one_duration,
            )
        except Exception:
            round_one_duration = clock() - r1_start
            _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="transport_error")
            if (turn_deadline - clock()) > 0:
                return await _run_round_two(messages)
            return ToolTurnOutcome(
                reply=None,
                failed=True,
                failure_category="transport_error",
                round_one_duration_s=round_one_duration,
            )

        round_one_duration = clock() - r1_start

        if isinstance(turn1, TextTurn):
            malformed = turn1.malformed_tool_calls or is_text_tool_call(turn1.text)
            if not malformed and turn1.text.strip():
                _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="direct_text")
                return ToolTurnOutcome(
                    reply=turn1.text if isinstance(turn1, FullTextTurn) else turn1.text[:MAX_OUTPUT_CHARS],
                    round_one_duration_s=round_one_duration,
                )
            _log_provider_round(
                round_num=1,
                duration_ms=round_one_duration * 1000.0,
                outcome="malformed_calls" if malformed else "recover_text",
            )
            return await _run_round_two(messages)

        if not isinstance(turn1, ToolCallTurn) or len(turn1.tool_calls) != TOOL_MAX_CALLS:
            _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="malformed_calls")
            return await _run_round_two(messages)

        _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="tool_call")

        call = turn1.tool_calls[0]
    spec = specs_by_name.get(call.name)
    if spec is None or spec.handler is None:
        _log_tool_activity(
            tool_name="unknown",
            duration_ms=0.0,
            result_count=0,
            category="unknown_tool",
        )
        return await _run_round_two(messages)

    def _continuation_wire(continuation: Sequence[ProviderMessage]) -> int:
        return len(serialize_tool_request_bytes(
            model, continuation, tools=None,
            max_tokens=DEFAULT_MAX_TOKENS,
            max_tool_calls=TOOL_MAX_CALLS,
        ))

    wire_limit = MAX_TOOL_WIRE_BYTES - (_RETRY_WIRE_HEADROOM if preselected else 0)
    base_tokens = estimate_tokens(messages)

    def _result_budget(continuation: Sequence[ProviderMessage]) -> int:
        assistant, _ = serialize_provider_messages(continuation[2:], max_tool_calls=TOOL_MAX_CALLS)
        metadata_bytes = utf8_byte_length(json.dumps(assistant, ensure_ascii=False, separators=(",", ":")))
        context_bytes = remaining_result_bytes_for_context(
            context_tokens=context_tokens,
            base_messages_tokens=base_tokens,
            actual_call_metadata_bytes=metadata_bytes,
        )
        return min(context_bytes, tool_output_bytes)

    async def _continue_with_note(replay: ToolCall, note: str) -> ToolTurnOutcome | None:
        continuation = _append_tool_result(messages, replay, note)
        try:
            if (utf8_byte_length(note) > _result_budget(continuation)
                    or _continuation_wire(continuation) > wire_limit):
                return None
        except ChatProviderError:
            return None
        return await _run_round_two(continuation)

    def _search_status(reply: str) -> ToolTurnOutcome:
        if not is_fresh():
            return ToolTurnOutcome(reply=None, suppressed=True)
        return ToolTurnOutcome(reply=reply, trusted_reply=True)

    async def _continue_blocked(block: BlockedSearch) -> ToolTurnOutcome:
        _log_tool_activity(
            tool_name=spec.name, duration_ms=0.0, result_count=0, category=block.reason,
        )
        if preselected:
            return _search_status(block.reply)
        replay = replace(call, arguments=_BLOCKED_ARGUMENTS)
        outcome = await _continue_with_note(replay, _PRIVATE_SEARCH_NOTE)
        if outcome is None:
            return ToolTurnOutcome(reply=block.reply, trusted_reply=True, round_one_duration_s=round_one_duration)
        if outcome.suppressed or not outcome.failed:
            return outcome
        return replace(outcome, reply=block.reply, failed=False, trusted_reply=True)

    validated_args, arg_error = validate_tool_arguments(call.arguments, spec.parameters)
    if arg_error is not None or validated_args is None:
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="bad_args",
        )
        if preselected:
            return _search_status(_SEARCH_FAILED_REPLY)
        return await _run_round_two(messages)

    if call.name == WEB_SEARCH_TOOL_NAME:
        raw_query = validated_args["query"]
        query = strip_search_discord_tokens(strip_search_spoilers(raw_query))
        approved = query or None
        if core_filters_enabled:
            try:
                filtered = filter_searxng_query(query)
                approved = (
                    prepare_search_query(filtered, request=request_text, ctx=privacy)
                    if filtered is not None else None
                )
            except Exception:
                approved = BlockedSearch("query_guard")
        if approved is None:
            _log_tool_activity(tool_name=spec.name, duration_ms=0.0, result_count=0, category="bad_args")
            if preselected:
                return _search_status(_SEARCH_FAILED_REPLY)
            return await _run_round_two(messages)
        if isinstance(approved, BlockedSearch):
            return await _continue_blocked(approved)
        validated_args["query"] = approved
        if approved != raw_query:
            call = replace(call, arguments=json.dumps(validated_args, ensure_ascii=False, separators=(",", ":")))

    if call.name == WEB_SEARCH_TOOL_NAME and privacy.prompt_guard is not None:
        dispatch_query = validated_args["query"]
        if not core_filters_enabled:
            dispatch_query = filter_searxng_query(dispatch_query, strip_google_alias=False)
        if dispatch_query is not None:
            block = block_prompt_leakage_query(dispatch_query, ctx=privacy)
            if block is not None:
                return await _continue_blocked(block)

    # Reserve enough space for a continuation before spending a search slot.
    probe = _append_tool_result(messages, call, _MINIMAL_RESULT_PROBE)
    try:
        effective_max_result_bytes = _result_budget(probe)
        minimal_wire_bytes = _continuation_wire(probe)
    except ChatProviderError:
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="bad_args",
        )
        if preselected:
            return _search_status(_SEARCH_FAILED_REPLY)
        return await _run_round_two(messages)

    if (
        effective_max_result_bytes < utf8_byte_length(_MINIMAL_RESULT_PROBE)
        or minimal_wire_bytes > wire_limit
    ):
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="continuation_budget",
        )
        if preselected:
            return _search_status(_SEARCH_FAILED_REPLY)
        return await _run_round_two(messages)

    # Freshness check immediately before invoking handler.
    if not is_fresh():
        return ToolTurnOutcome(
            reply=None,
            suppressed=True,
            round_one_duration_s=round_one_duration,
        )

    now = clock()
    search_deadline = min(
        now + float(web_search_timeout_s),
        turn_deadline - float(TOOL_ROUND_TWO_RESERVE_S),
    )
    search_budget_s = search_deadline - now
    turn_remaining_s = turn_deadline - now
    if search_budget_s <= 0 or turn_remaining_s <= 0:
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="deadline",
        )
        if preselected:
            return _search_status(_SEARCH_TIMEOUT_REPLY)
        return await _run_round_two(messages)

    handler_start = clock()
    try:
        invocation = ToolInvocationContext(
            search_budget_s=search_budget_s,
            turn_remaining_s=turn_remaining_s,
            max_results=web_search_max_results,
            requests_per_minute=web_search_requests_per_minute,
            search_text_filter=(
                partial(filter_search_field, ctx=privacy)
                if call.name == WEB_SEARCH_TOOL_NAME and search_filters_enabled else None
            ),
            require_filtered_query=call.name == WEB_SEARCH_TOOL_NAME and core_filters_enabled,
        )
        async with asyncio.timeout(search_budget_s if preselected else None):
            tool_result = await spec.handler(validated_args, invocation)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        tool_result = ToolResult(ok=False, error_category="deadline" if preselected else "handler_error")
    except Exception:
        tool_result = ToolResult(ok=False, error_category="handler_error")

    handler_duration_ms = (clock() - handler_start) * 1000.0
    _log_tool_activity(
        tool_name=spec.name,
        duration_ms=handler_duration_ms,
        result_count=len(tool_result.hits) if tool_result.ok else 0,
        category="ok" if tool_result.ok else (tool_result.error_category or "handler_error"),
    )

    if tool_result.error_category == "query_not_filtered" and core_filters_enabled:
        return await _continue_blocked(BlockedSearch("query_guard"))
    hits = tool_result.hits
    if call.name == WEB_SEARCH_TOOL_NAME and privacy.prompt_guard is not None and hits:
        hits = drop_prompt_leaking_hits(hits, ctx=privacy)
    if not hits and (tool_result.ok or tool_result.error_category == "empty_results"):
        if preselected:
            return _search_status(_SEARCH_EMPTY_REPLY)
        if search_filters_enabled:
            outcome = await _continue_with_note(call, _EMPTY_SEARCH_NOTE)
            if outcome is not None:
                return outcome
        return await _run_round_two(messages)
    if not tool_result.ok:
        if preselected:
            status = _SEARCH_STATUS_BY_ERROR.get(tool_result.error_category, _SEARCH_FAILED_REPLY)
            return _search_status(status)
        return await _run_round_two(messages)

    def _measure_result_wire(result: str) -> int:
        return _continuation_wire(_append_tool_result(messages, call, result))

    try:
        packed = pack_search_hits(
            hits,
            max_result_bytes=effective_max_result_bytes,
            wire_limit=wire_limit,
            wire_bytes_fn=_measure_result_wire,
            filter_hits=partial(filter_search_hits, ctx=privacy) if search_filters_enabled else None,
        )
    except (ChatProviderError, ValueError):
        packed = None
    if packed is None:
        if preselected:
            return _search_status(_SEARCH_EMPTY_REPLY)
        return await _run_round_two(messages)

    result_json_str, _ = packed
    outcome = await _run_round_two(_append_tool_result(messages, call, result_json_str))
    if preselected and not outcome.suppressed:
        if outcome.failed or not outcome.reply or _is_search_denial(outcome.reply):
            return replace(outcome, reply=SEARCH_ANSWER_REPLY, failed=False, trusted_reply=True)
    return outcome
