"""Chat tool registry, JSON-schema subset validation, and two-request turn orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import json
import time
from typing import Any
import unicodedata

from aibot.core.chat_privacy import (
    BlockedSearch,
    PrivacyContext,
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
    MIN_TOOL_FIRST_ROUND_TIMEOUT_S,
    TOOL_ROUND_TWO_RESERVE_S,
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
    """Return whether the turn/search timeout pair meets the 8-second first-round minimum."""
    return (
        derive_tool_first_round_timeout_s(tool_turn_timeout_s, web_search_timeout_s)
        >= MIN_TOOL_FIRST_ROUND_TIMEOUT_S
    )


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
) -> ToolTurnOutcome:
    """Run the bounded two-request tool-calling loop with freshness checks and plain-text recovery."""
    projection = {"full_text": True} if privacy.prompt_guard is not None else {}
    core_filters_enabled = privacy.settings.core_filters_enabled
    search_filters_enabled = core_filters_enabled or privacy.prompt_guard is not None
    derived_first_round = derive_tool_first_round_timeout_s(
        tool_turn_timeout_s, web_search_timeout_s
    )
    if derived_first_round < MIN_TOOL_FIRST_ROUND_TIMEOUT_S:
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
        if turn1.text.strip():
            _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="direct_text")
            return ToolTurnOutcome(
                reply=turn1.text if isinstance(turn1, FullTextTurn) else turn1.text[:MAX_OUTPUT_CHARS],
                round_one_duration_s=round_one_duration,
            )
        _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="recover_text")
        return await _run_round_two(messages)

    if not isinstance(turn1, ToolCallTurn) or len(turn1.tool_calls) != TOOL_MAX_CALLS:
        _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="malformed_calls")
        return await _run_round_two(messages)

    _log_provider_round(round_num=1, duration_ms=round_one_duration * 1000.0, outcome="tool_call")

    call: ToolCall = turn1.tool_calls[0]
    spec = specs_by_name.get(call.name)
    if spec is None or spec.handler is None:
        _log_tool_activity(
            tool_name="unknown",
            duration_ms=0.0,
            result_count=0,
            category="unknown_tool",
        )
        return await _run_round_two(messages)

    validated_args, arg_error = validate_tool_arguments(call.arguments, spec.parameters)
    if arg_error is not None or validated_args is None:
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="bad_args",
        )
        return await _run_round_two(messages)

    def _continuation(replay: ToolCall, result: str) -> tuple[ProviderMessage, ...]:
        return (
            *messages,
            AssistantToolCallsMessage(tool_calls=(replay,)),
            ToolResultMessage(tool_call_id=replay.id, content=result),
        )

    def _continuation_wire(continuation: Sequence[ProviderMessage]) -> int:
        return len(serialize_tool_request_bytes(
            model, continuation, tools=None, max_tokens=DEFAULT_MAX_TOKENS,
            max_tool_calls=TOOL_MAX_CALLS,
        ))

    def _result_budget(continuation: Sequence[ProviderMessage]) -> int:
        assistant, _ = serialize_provider_messages(continuation[2:], max_tool_calls=TOOL_MAX_CALLS)
        metadata_bytes = utf8_byte_length(json.dumps(assistant, ensure_ascii=False, separators=(",", ":")))
        context_bytes = remaining_result_bytes_for_context(
            context_tokens=context_tokens,
            base_messages_tokens=estimate_tokens(messages),
            actual_call_metadata_bytes=metadata_bytes,
        )
        return min(context_bytes, tool_output_bytes)

    async def _continue_with_note(replay: ToolCall, note: str) -> ToolTurnOutcome | None:
        continuation = _continuation(replay, note)
        try:
            if (utf8_byte_length(note) > _result_budget(continuation)
                    or _continuation_wire(continuation) > MAX_TOOL_WIRE_BYTES):
                return None
        except ChatProviderError:
            return None
        return await _run_round_two(continuation)

    async def _continue_blocked(block: BlockedSearch) -> ToolTurnOutcome:
        _log_tool_activity(
            tool_name=spec.name, duration_ms=0.0, result_count=0, category=block.reason,
        )
        outcome = await _continue_with_note(replace(call, arguments=_BLOCKED_ARGUMENTS), _PRIVATE_SEARCH_NOTE)
        if outcome is None:
            return ToolTurnOutcome(reply=block.reply, trusted_reply=True, round_one_duration_s=round_one_duration)
        if outcome.suppressed or not outcome.failed:
            return outcome
        return replace(outcome, reply=block.reply, failed=False, trusted_reply=True)

    if call.name == WEB_SEARCH_TOOL_NAME and core_filters_enabled:
        raw_query = validated_args["query"]
        try:
            filtered = filter_searxng_query(raw_query)
            approved = (
                prepare_search_query(filtered, request=request_text, ctx=privacy)
                if filtered is not None else None
            )
        except Exception:
            approved = BlockedSearch("query_guard")
        if approved is None:
            _log_tool_activity(tool_name=spec.name, duration_ms=0.0, result_count=0, category="bad_args")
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
    probe = _continuation(call, _MINIMAL_RESULT_PROBE)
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
        return await _run_round_two(messages)

    if (
        effective_max_result_bytes < utf8_byte_length(_MINIMAL_RESULT_PROBE)
        or minimal_wire_bytes > MAX_TOOL_WIRE_BYTES
    ):
        _log_tool_activity(
            tool_name=spec.name,
            duration_ms=0.0,
            result_count=0,
            category="continuation_budget",
        )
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
        return await _run_round_two(messages)

    handler_start = clock()
    try:
        tool_result = await spec.handler(
            validated_args,
            ToolInvocationContext(
                search_budget_s=search_budget_s,
                turn_remaining_s=turn_remaining_s,
                max_results=web_search_max_results,
                requests_per_minute=web_search_requests_per_minute,
                search_text_filter=(
                    partial(filter_search_field, ctx=privacy)
                    if call.name == WEB_SEARCH_TOOL_NAME and search_filters_enabled else None
                ),
                require_filtered_query=call.name == WEB_SEARCH_TOOL_NAME and core_filters_enabled,
            ),
        )
    except asyncio.CancelledError:
        raise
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
        if search_filters_enabled:
            outcome = await _continue_with_note(call, _EMPTY_SEARCH_NOTE)
            if outcome is not None:
                return outcome
        return await _run_round_two(messages)
    if not tool_result.ok:
        return await _run_round_two(messages)

    def _measure_result_wire(result: str) -> int:
        return _continuation_wire(_continuation(call, result))

    try:
        packed = pack_search_hits(
            hits,
            max_result_bytes=effective_max_result_bytes,
            wire_limit=MAX_TOOL_WIRE_BYTES,
            wire_bytes_fn=_measure_result_wire,
            filter_hits=partial(filter_search_hits, ctx=privacy) if search_filters_enabled else None,
        )
    except (ChatProviderError, ValueError):
        packed = None
    if packed is None:
        return await _run_round_two(messages)

    result_json_str, _ = packed
    return await _run_round_two(_continuation(call, result_json_str))
