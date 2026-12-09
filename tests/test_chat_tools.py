"""Tests for aibot.core.chat_tools orchestration, validation, freshness, fallback, and E2E round trip."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.abc import AbstractResolver

from aibot.core.chat_privacy import (
    BOT_LOCATION_REPLY,
    PRIVATE_SEARCH_REPLY,
    PROMPT_LEAKAGE_REPLY,
    PrivacyContext,
    PromptLeakageGuard,
    filter_reply,
    prepare_search_query,
)
from aibot.core.chat_prompt import (
    ResolvedProfile,
    assemble_tool_prompt,
)
from aibot.core.chat_provider import (
    AssistantToolCallsMessage,
    ChatMessage,
    ChatProvider,
    ChatProviderError,
    FullReply,
    FullTextTurn,
    MAX_OUTPUT_CHARS,
    TextTurn,
    ToolCall,
    ToolCallTurn,
    ToolResultMessage,
)
from aibot.core.chat_tools import (
    ToolInvocationContext,
    ToolResult,
    ToolSpec,
    WEB_SEARCH_PARAMETERS,
    WEB_SEARCH_TOOL_NAME,
    build_runtime_tool_registry,
    measure_tool_schema_bytes,
    run_tool_turn,
    validate_tool_arguments,
)
from aibot.core.config import Config, Secret
from aibot.core.searxng import SearchHit, SearxngClient, SearxngError
from tests.test_chat_privacy import OFF


class _LoopbackResolver(AbstractResolver):
    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> list[dict]:
        return [
            {
                "hostname": host,
                "host": "127.0.0.1",
                "port": port,
                "family": socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
        ]

    async def close(self) -> None:
        pass


def _base_messages() -> tuple[ChatMessage, ChatMessage]:
    return (
        ChatMessage(role="system", content="System instruction."),
        ChatMessage(role="user", content="What is the latest CPython release?"),
    )


def _web_search_spec(handler) -> ToolSpec:
    return ToolSpec(
        name=WEB_SEARCH_TOOL_NAME,
        label="Web search",
        description="Search the public web.",
        parameters=WEB_SEARCH_PARAMETERS,
        handler=handler,
    )


class TestToolArgumentValidation(unittest.TestCase):
    def test_valid_and_invalid_json_schema_subset_cases(self) -> None:
        ok, err = validate_tool_arguments('{"query": "cpython 3.13"}', WEB_SEARCH_PARAMETERS)
        self.assertIsNone(err)
        self.assertEqual(ok, {"query": "cpython 3.13"})

        bad_cases = (
            "not json",
            "[]",
            "123",
            "{}",
            '{"query": ""}',
            '{"query": "   "}',
            '{"query": 123}',
            '{"query": null}',
            '{"query": "ok", "extra": "nope"}',
            '{"query": "first", "query": "second"}',
            '{"query": "' + ("a" * 257) + '"}',
            '{"query": "bad\\nquery"}',
            '{"query": "bad\\u0000query"}',
            '{"query": "' + ("x" * 5000) + '"}',
        )
        for raw in bad_cases:
            with self.subTest(raw=raw[:40]):
                parsed, err_cat = validate_tool_arguments(raw, WEB_SEARCH_PARAMETERS)
                self.assertIsNone(parsed)
                self.assertEqual(err_cat, "bad_args")


class TestChatToolsLoop(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_leakage_blocks_the_dispatch_query_without_replaying_it(self):
        marker = "0123456789abcdef" * 2
        query = f"{marker[:16]} !wp {marker[16:]}"
        call = ToolCall("lookup", "web_search", json.dumps({"query": query}))
        for settings in (replace(OFF, privacy_prompt_leakage=True), OFF):
            with self.subTest(guard=settings.privacy_prompt_leakage):
                privacy = PrivacyContext(settings, prompt_leakage=PromptLeakageGuard.from_sections(marker, ()))
                provider = SimpleNamespace(complete_turn=AsyncMock(side_effect=[
                    ToolCallTurn((call,)), TextTurn("A safe reply.", "stop"),
                ]))
                handler = AsyncMock(return_value=ToolResult(True, (SearchHit("Title", "Excerpt"),)))
                outcome = await run_tool_turn(
                    provider=provider, base_url="https://reply.example/v1", model="fixture",
                    api_key=None, session_id=None, messages=_base_messages(),
                    advertised_specs=(_web_search_spec(handler),), context_tokens=4096,
                    tool_turn_timeout_s=30, web_search_timeout_s=4, tool_output_bytes=2048,
                    web_search_max_results=4, web_search_requests_per_minute=12,
                    is_fresh=lambda: True, privacy=privacy,
                )
                replay, result = provider.complete_turn.call_args.args[3][2:]
                if settings.privacy_prompt_leakage:
                    handler.assert_not_awaited()
                    self.assertEqual(replay.tool_calls[0].arguments, '{"query":"[redacted]"}')
                    self.assertEqual(json.loads(result.content), {
                        "results": [], "note": "search not run: private information",
                    })
                else:
                    handler.assert_awaited_once()
                    self.assertEqual(handler.call_args.args[0], {"query": query})
                    self.assertEqual(replay.tool_calls[0].arguments, call.arguments)
                self.assertEqual(outcome.reply, "A safe reply.")

    async def test_prompt_leakage_projection_survives_direct_tool_and_legacy_returns(self):
        marker = "0123456789abcdef" * 2
        full = "x" * 1990 + " " + marker
        privacy = PrivacyContext(prompt_leakage=PromptLeakageGuard.from_sections(marker, ()))
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                provider = SimpleNamespace(
                    complete=AsyncMock(return_value=FullReply(full)),
                    complete_turn=AsyncMock(return_value=FullTextTurn(full, "stop")),
                )
                handler = AsyncMock()
                outcome = await run_tool_turn(
                    provider=provider, base_url="https://reply.example/v1", model="fixture",
                    api_key=None, session_id=None, messages=_base_messages(),
                    advertised_specs=(_web_search_spec(handler),), context_tokens=4096,
                    tool_turn_timeout_s=10 if legacy else 30, web_search_timeout_s=4,
                    tool_output_bytes=2048, web_search_max_results=4,
                    web_search_requests_per_minute=12, is_fresh=lambda: True, privacy=privacy,
                )
                used = provider.complete if legacy else provider.complete_turn
                used.assert_awaited_once()
                self.assertIs(used.call_args.kwargs["full_text"], True)
                handler.assert_not_awaited()
                self.assertEqual(outcome.reply, full)
                self.assertEqual(filter_reply(outcome.reply, ctx=privacy), PROMPT_LEAKAGE_REPLY)

    async def test_round_one_direct_length_answer_preserves_text_and_single_request(self) -> None:
        long_text = "A" * 1800
        calls: list[dict] = []

        class _Provider:
            async def complete_turn(self, *args, **kwargs):
                calls.append({"args": args, "kwargs": kwargs})
                return TextTurn(text=long_text, finish_reason="length")

        handler = AsyncMock()
        outcome = await run_tool_turn(
            provider=_Provider(),
            base_url="https://provider.example/v1",
            model="test-model",
            api_key=None,
            session_id="aibot-sess",
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(handler),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
        )
        self.assertFalse(outcome.suppressed)
        self.assertFalse(outcome.failed)
        self.assertEqual(outcome.reply, long_text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["kwargs"]["max_tokens"], 512)
        self.assertAlmostEqual(calls[0]["kwargs"]["timeout"], 20.0, delta=0.5)
        handler.assert_not_awaited()

    async def test_finish_reason_matrix_and_zero_handlers_on_malformed_or_overlimit(self) -> None:
        cases = (
            ("stop_text", TextTurn(text="direct stop", finish_reason="stop"), "direct stop", 1),
            ("stop_with_calls_text", TextTurn(text="ignoring calls", finish_reason="stop", had_tool_calls=True), "ignoring calls", 1),
            ("stop_with_calls_blank", TextTurn(text="", finish_reason="stop", had_tool_calls=True), "recovered", 2),
            ("length_partial_call_blank", TextTurn(text="", finish_reason="length", had_tool_calls=True), "recovered", 2),
            ("malformed_tool_calls_text", TextTurn(text="fallback prose", finish_reason="tool_calls", malformed_tool_calls=True), "fallback prose", 1),
            ("malformed_tool_calls_blank", TextTurn(text="", finish_reason="tool_calls", malformed_tool_calls=True), "recovered", 2),
            ("other_finish_text", TextTurn(text="filtered text", finish_reason="content_filter"), "filtered text", 1),
            ("missing_finish_blank", TextTurn(text="", finish_reason=None), "recovered", 2),
            ("two_call_batch", ToolCallTurn(tool_calls=(ToolCall("c1", "web_search", '{"query":"a"}'), ToolCall("c2", "web_search", '{"query":"b"}'))), "recovered", 2),
        )
        for label, r1_turn, expected_reply, expected_reqs in cases:
            with self.subTest(label=label):
                req_count = 0
                outer = self

                class _Provider:
                    async def complete_turn(self, *args, **kwargs):
                        nonlocal req_count
                        req_count += 1
                        if req_count == 1:
                            return r1_turn
                        outer.assertIsNone(kwargs["tools"])
                        return TextTurn(text="recovered", finish_reason="stop")

                handler = AsyncMock()
                outcome = await run_tool_turn(
                    provider=_Provider(),
                    base_url="https://provider.example/v1",
                    model="m",
                    api_key=None,
                    session_id=None,
                    messages=_base_messages(),
                    advertised_specs=(_web_search_spec(handler),),
                    context_tokens=4096,
                    tool_turn_timeout_s=30,
                    web_search_timeout_s=4,
                    tool_output_bytes=2048,
                    web_search_max_results=4,
                    web_search_requests_per_minute=12,
                    is_fresh=lambda: True,
                )
                self.assertEqual(outcome.reply, expected_reply)
                self.assertEqual(req_count, expected_reqs)
                handler.assert_not_awaited()

    async def test_unknown_tool_and_bad_args_skip_handler_and_recover_plain_text(self) -> None:
        for call in (
            ToolCall("c1", "not_a_tool", '{"query":"hi"}'),
            ToolCall("c2", "web_search", '{"query":"hi","query":"dup"}'),
            ToolCall("c3", "web_search", '{"query":"   "}'),
        ):
            with self.subTest(call=call):
                rounds: list[dict] = []

                class _Provider:
                    async def complete_turn(self, *args, **kwargs):
                        rounds.append({"messages": args[3], "tools": kwargs["tools"]})
                        if len(rounds) == 1:
                            return ToolCallTurn(tool_calls=(call,))
                        return TextTurn(text="plain answer", finish_reason="stop")

                handler = AsyncMock()
                outcome = await run_tool_turn(
                    provider=_Provider(),
                    base_url="https://provider.example/v1",
                    model="m",
                    api_key=None,
                    session_id=None,
                    messages=_base_messages(),
                    advertised_specs=(_web_search_spec(handler),),
                    context_tokens=4096,
                    tool_turn_timeout_s=30,
                    web_search_timeout_s=4,
                    tool_output_bytes=2048,
                    web_search_max_results=4,
                    web_search_requests_per_minute=12,
                    is_fresh=lambda: True,
                )
                self.assertEqual(outcome.reply, "plain answer")
                self.assertEqual(len(rounds), 2)
                self.assertIsNone(rounds[1]["tools"])
                self.assertEqual(len(rounds[1]["messages"]), 2)
                handler.assert_not_awaited()

    async def test_freshness_failure_inside_handler_suppresses_round_two_for_success_and_failure(self) -> None:
        for handler_ok in (True, False):
            with self.subTest(handler_ok=handler_ok):
                fresh = [True]
                provider_calls = 0

                class _Provider:
                    async def complete_turn(self, *args, **kwargs):
                        nonlocal provider_calls
                        provider_calls += 1
                        return ToolCallTurn(
                            tool_calls=(ToolCall("call-1", "web_search", '{"query":"python"}'),)
                        )

                async def _mutating_handler(_args, _ctx):
                    fresh[0] = False
                    if handler_ok:
                        return ToolResult(ok=True, hits=(SearchHit("Title", "Snippet"),))
                    return ToolResult(ok=False, error_category="empty_results")

                outcome = await run_tool_turn(
                    provider=_Provider(),
                    base_url="https://provider.example/v1",
                    model="m",
                    api_key=None,
                    session_id=None,
                    messages=_base_messages(),
                    advertised_specs=(_web_search_spec(_mutating_handler),),
                    context_tokens=4096,
                    tool_turn_timeout_s=30,
                    web_search_timeout_s=4,
                    tool_output_bytes=2048,
                    web_search_max_results=4,
                    web_search_requests_per_minute=12,
                    is_fresh=lambda: fresh[0],
                )
                self.assertTrue(outcome.suppressed)
                self.assertIsNone(outcome.reply)
                self.assertEqual(provider_calls, 1)

    async def test_freshness_false_before_round_one_and_before_handler(self) -> None:
        # 1. Initial is_fresh=False suppresses immediately with zero provider requests and zero search calls.
        r1_provider_calls = 0

        class _NeverCalledProvider:
            async def complete_turn(self, *args, **kwargs):
                nonlocal r1_provider_calls
                r1_provider_calls += 1
                return TextTurn(text="should never run", finish_reason="stop")

        handler_before_r1 = AsyncMock()
        outcome_r1 = await run_tool_turn(
            provider=_NeverCalledProvider(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(handler_before_r1),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: False,
        )
        self.assertTrue(outcome_r1.suppressed)
        self.assertIsNone(outcome_r1.reply)
        self.assertFalse(outcome_r1.failed)
        self.assertEqual(r1_provider_calls, 0)
        handler_before_r1.assert_not_awaited()

        # 2. Fresh before round one, becomes stale before handler dispatch:
        # zero search calls and zero round-two requests occur.
        fresh = [True]
        provider_calls = 0

        class _StaleAfterR1Provider:
            async def complete_turn(self, *args, **kwargs):
                nonlocal provider_calls
                provider_calls += 1
                fresh[0] = False
                return ToolCallTurn(
                    tool_calls=(ToolCall("call-1", "web_search", '{"query":"python"}'),)
                )

        handler_before_dispatch = AsyncMock(
            return_value=ToolResult(ok=True, hits=(SearchHit("T", "S"),))
        )
        outcome_pre_handler = await run_tool_turn(
            provider=_StaleAfterR1Provider(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(handler_before_dispatch),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: fresh[0],
        )
        self.assertTrue(outcome_pre_handler.suppressed)
        self.assertIsNone(outcome_pre_handler.reply)
        self.assertFalse(outcome_pre_handler.failed)
        self.assertEqual(provider_calls, 1)
        handler_before_dispatch.assert_not_awaited()

    async def test_deadline_arithmetic_with_fake_clock_and_six_second_reserve(self) -> None:
        # Case A: web_search_timeout_s (4s) is tighter than (turn_deadline - 6s - elapsed = 19s).
        now = [1000.0]
        timeouts: list[float] = []
        seen_ctx: list[ToolInvocationContext] = []

        class _ClockProviderA:
            async def complete_turn(self, *args, **kwargs):
                timeouts.append(kwargs["timeout"])
                if len(timeouts) == 1:
                    now[0] += 5.0
                    return ToolCallTurn(
                        tool_calls=(ToolCall("c1", "web_search", '{"query":"python"}'),)
                    )
                now[0] += 1.0
                return TextTurn(text="grounded A", finish_reason="stop")

        async def _handler_a(_args, ctx: ToolInvocationContext):
            seen_ctx.append(ctx)
            now[0] += 1.5
            return ToolResult(ok=True, hits=(SearchHit("Title", "Snippet text"),))

        out_a = await run_tool_turn(
            provider=_ClockProviderA(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(_handler_a),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
            clock=lambda: now[0],
        )
        self.assertEqual(out_a.reply, "grounded A")
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], 20.0, places=6)
        self.assertEqual(len(seen_ctx), 1)
        self.assertAlmostEqual(seen_ctx[0].search_budget_s, 4.0, places=6)
        self.assertAlmostEqual(seen_ctx[0].turn_remaining_s, 25.0, places=6)
        # Turn started at 1000 (deadline 1030); R1 took 5.0s, search took 1.5s -> 23.5s left for R2.
        self.assertAlmostEqual(timeouts[1], 23.5, places=6)

        # Case B: turn_deadline - 6s - elapsed (2.5s) is tighter than web_search_timeout_s (4s).
        # Removing the 6-second reserve would pass 4.0s instead of 2.5s and fail this assertion.
        now_b = [2000.0]
        timeouts_b: list[float] = []
        seen_ctx_b: list[ToolInvocationContext] = []

        class _ClockProviderB:
            async def complete_turn(self, *args, **kwargs):
                timeouts_b.append(kwargs["timeout"])
                if len(timeouts_b) == 1:
                    now_b[0] += 21.5
                    return ToolCallTurn(
                        tool_calls=(ToolCall("c1", "web_search", '{"query":"python"}'),)
                    )
                now_b[0] += 1.0
                return TextTurn(text="grounded B", finish_reason="stop")

        async def _handler_b(_args, ctx: ToolInvocationContext):
            seen_ctx_b.append(ctx)
            now_b[0] += 2.0
            return ToolResult(ok=True, hits=(SearchHit("Title", "Snippet text"),))

        out_b = await run_tool_turn(
            provider=_ClockProviderB(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(_handler_b),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
            clock=lambda: now_b[0],
        )
        self.assertEqual(out_b.reply, "grounded B")
        self.assertEqual(len(timeouts_b), 2)
        self.assertAlmostEqual(timeouts_b[0], 20.0, places=6)
        self.assertEqual(len(seen_ctx_b), 1)
        # 30 - 6 - 21.5 = 2.5 < 4.0
        self.assertAlmostEqual(seen_ctx_b[0].search_budget_s, 2.5, places=6)
        self.assertAlmostEqual(seen_ctx_b[0].turn_remaining_s, 8.5, places=6)
        # Turn deadline 2030 - (2000 + 21.5 + 2.0) = 6.5s left for R2.
        self.assertAlmostEqual(timeouts_b[1], 6.5, places=6)

        # Case C: elapsed > turn_deadline - 6s leaves nonpositive search budget;
        # handler is skipped and round two recovery gets the full remaining time.
        now_c = [3000.0]
        timeouts_c: list[float] = []

        class _ClockProviderC:
            async def complete_turn(self, *args, **kwargs):
                timeouts_c.append(kwargs["timeout"])
                if len(timeouts_c) == 1:
                    now_c[0] += 24.5
                    return ToolCallTurn(
                        tool_calls=(ToolCall("c1", "web_search", '{"query":"python"}'),)
                    )
                return TextTurn(text="recovered C", finish_reason="stop")

        handler_c = AsyncMock()
        out_c = await run_tool_turn(
            provider=_ClockProviderC(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(handler_c),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
            clock=lambda: now_c[0],
        )
        self.assertEqual(out_c.reply, "recovered C")
        handler_c.assert_not_awaited()
        self.assertEqual(len(timeouts_c), 2)
        self.assertAlmostEqual(timeouts_c[1], 5.5, places=6)

    async def test_invalid_timeout_pair_below_minimum_falls_back_to_legacy_complete(self) -> None:
        complete_mock = AsyncMock(return_value="legacy fallback reply")
        complete_turn_mock = AsyncMock()

        class _LegacyFallbackProvider:
            complete = complete_mock
            complete_turn = complete_turn_mock

        handler = AsyncMock()
        outcome = await run_tool_turn(
            provider=_LegacyFallbackProvider(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id="aibot-sess",
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(handler),),
            context_tokens=4096,
            tool_turn_timeout_s=17,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
        )
        self.assertFalse(outcome.failed)
        self.assertFalse(outcome.suppressed)
        self.assertEqual(outcome.reply, "legacy fallback reply")
        complete_mock.assert_awaited_once()
        complete_turn_mock.assert_not_awaited()
        handler.assert_not_awaited()

    async def test_round_one_recoverable_vs_fatal_errors_and_round_two_unexpected_calls(self) -> None:
        # Recoverable round-one timeout triggers plain-text recovery within remaining turn budget.
        calls = 0

        class _RecoverProvider:
            async def complete_turn(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise ChatProviderError("deadline")
                return TextTurn(text="recovered ok", finish_reason="stop")

        outcome = await run_tool_turn(
            provider=_RecoverProvider(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(AsyncMock()),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
        )
        self.assertEqual(outcome.reply, "recovered ok")
        self.assertEqual(calls, 2)

        # Fatal round-one errors (capacity, destination_rejected, transport_closed) skip recovery.
        for fatal_cat in ("capacity", "transport_closed", "destination_rejected", "local_credentials_rejected"):
            with self.subTest(fatal_cat=fatal_cat):
                fatal_calls = 0

                class _FatalProvider:
                    async def complete_turn(self, *args, **kwargs):
                        nonlocal fatal_calls
                        fatal_calls += 1
                        raise ChatProviderError(fatal_cat)

                res = await run_tool_turn(
                    provider=_FatalProvider(),
                    base_url="https://provider.example/v1",
                    model="m",
                    api_key=None,
                    session_id=None,
                    messages=_base_messages(),
                    advertised_specs=(_web_search_spec(AsyncMock()),),
                    context_tokens=4096,
                    tool_turn_timeout_s=30,
                    web_search_timeout_s=4,
                    tool_output_bytes=2048,
                    web_search_max_results=4,
                    web_search_requests_per_minute=12,
                    is_fresh=lambda: True,
                )
                self.assertTrue(res.failed)
                self.assertEqual(res.failure_category, fatal_cat)
                self.assertEqual(fatal_calls, 1)

        # Round two returning unexpected tool calls fails with no third request.
        r2_calls = 0

        class _UnexpectedCallR2Provider:
            async def complete_turn(self, *args, **kwargs):
                nonlocal r2_calls
                r2_calls += 1
                if r2_calls == 1:
                    return ToolCallTurn(
                        tool_calls=(ToolCall("call-1", "web_search", '{"query":"q"}'),)
                    )
                return ToolCallTurn(
                    tool_calls=(ToolCall("call-2", "web_search", '{"query":"q2"}'),)
                )

        async def _ok_handler(_args, _ctx):
            return ToolResult(ok=True, hits=(SearchHit("Title", "Snippet text"),))

        res_r2 = await run_tool_turn(
            provider=_UnexpectedCallR2Provider(),
            base_url="https://provider.example/v1",
            model="m",
            api_key=None,
            session_id=None,
            messages=_base_messages(),
            advertised_specs=(_web_search_spec(_ok_handler),),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=12,
            is_fresh=lambda: True,
        )
        self.assertTrue(res_r2.failed)
        self.assertEqual(res_r2.failure_category, "invalid_response")
        self.assertEqual(r2_calls, 2)

    async def test_cancellation_propagates_cleanly(self) -> None:
        entered = asyncio.Event()

        class _SlowProvider:
            async def complete_turn(self, *args, **kwargs):
                entered.set()
                await asyncio.sleep(10)
                return TextTurn(text="never")

        task = asyncio.create_task(
            run_tool_turn(
                provider=_SlowProvider(),
                base_url="https://provider.example/v1",
                model="m",
                api_key=None,
                session_id=None,
                messages=_base_messages(),
                advertised_specs=(_web_search_spec(AsyncMock()),),
                context_tokens=4096,
                tool_turn_timeout_s=30,
                web_search_timeout_s=4,
                tool_output_bytes=2048,
                web_search_max_results=4,
                web_search_requests_per_minute=12,
                is_fresh=lambda: True,
            )
        )
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_fake_provider_to_fake_searxng_to_fake_provider_e2e_with_canary_redaction(self) -> None:
        canary = "CANARY_PUBLIC_QUERY_9941"
        provider_reqs: list[dict] = []
        searx_reqs: list[dict] = []

        async def provider_endpoint(request: web.Request) -> web.Response:
            raw = await request.read()
            payload = json.loads(raw.decode("utf-8"))
            provider_reqs.append({"headers": dict(request.headers), "payload": payload})
            if len(provider_reqs) == 1:
                return web.json_response(
                    {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_abc123",
                                            "type": "function",
                                            "function": {
                                                "name": "web_search",
                                                "arguments": json.dumps({"query": canary}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ]
                    }
                )
            return web.json_response(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "CPython 3.13 is the latest release.",
                            },
                        }
                    ]
                }
            )

        async def searx_endpoint(request: web.Request) -> web.Response:
            searx_reqs.append({"query": dict(request.query)})
            return web.json_response(
                {
                    "results": [
                        {
                            "title": "CANARY_TITLE Python Downloads",
                            "content": "CANARY_SNIPPET Python 3.13.2 is the latest stable release.",
                            "url": "https://python.example/downloads",
                        }
                    ]
                }
            )

        prov_app = web.Application()
        prov_app.router.add_post("/v1/chat/completions", provider_endpoint)
        searx_app = web.Application()
        searx_app.router.add_get("/search", searx_endpoint)

        prov_runner = web.AppRunner(prov_app, access_log=None, shutdown_timeout=0.05)
        searx_runner = web.AppRunner(searx_app, access_log=None, shutdown_timeout=0.05)
        await prov_runner.setup()
        await searx_runner.setup()
        try:
            prov_site = web.TCPSite(prov_runner, "127.0.0.1", 0)
            searx_site = web.TCPSite(searx_runner, "127.0.0.1", 0)
            try:
                await prov_site.start()
                await searx_site.start()
            except PermissionError:
                self.skipTest("sandbox forbids loopback server sockets")

            prov_port = prov_site._server.sockets[0].getsockname()[1]
            searx_port = searx_site._server.sockets[0].getsockname()[1]
            prov_origin = f"http://provider.test:{prov_port}"
            searx_origin = f"http://searxng.test:{searx_port}"

            cfg = Config(
                env="test",
                db_path=None,  # type: ignore[arg-type]
                guild_id=7,
                discord_token=None,
                log_level="INFO",
                chat_local_origin=prov_origin,
                chat_local_ip="127.0.0.1",
                searxng_origin=searx_origin,
            )
            provider = ChatProvider(cfg, resolver=_LoopbackResolver())
            searx_client = SearxngClient(
                searx_origin,
                resolver=_LoopbackResolver(),
                allow_test_loopback=True,
            )
            try:
                registry = build_runtime_tool_registry(searx_client)
                specs = (registry[WEB_SEARCH_TOOL_NAME],)
                assembled = assemble_tool_prompt(
                    profile=ResolvedProfile(is_builtin=True),
                    user_text="What is the latest CPython release?",
                    context_tokens=4096,
                    context_messages=0,
                    tool_output_bytes=2048,
                    schema_bytes=measure_tool_schema_bytes(specs),
                )
                with self.assertLogs(None, level="DEBUG") as logs:
                    outcome = await run_tool_turn(
                        provider=provider,
                        base_url=prov_origin + "/v1",
                        model="test-model",
                        api_key=None,
                        session_id="aibot-e2e",
                        messages=assembled.messages,
                        advertised_specs=specs,
                        context_tokens=4096,
                        tool_turn_timeout_s=30,
                        web_search_timeout_s=4,
                        tool_output_bytes=2048,
                        web_search_max_results=4,
                        web_search_requests_per_minute=12,
                        is_fresh=lambda: True,
                    )

                self.assertEqual(outcome.reply, "CPython 3.13 is the latest release.")
                self.assertEqual(len(provider_reqs), 2)
                self.assertEqual(len(searx_reqs), 1)
                self.assertEqual(searx_reqs[0]["query"]["q"], canary)

                # Verify round-two payload shape exactly.
                r2_payload = provider_reqs[1]["payload"]
                self.assertNotIn("tools", r2_payload)
                self.assertNotIn("tool_choice", r2_payload)
                self.assertEqual(r2_payload["max_tokens"], 512)
                self.assertEqual(r2_payload["messages"][2]["role"], "assistant")
                self.assertIsNone(r2_payload["messages"][2]["content"])
                self.assertEqual(r2_payload["messages"][2]["tool_calls"][0]["id"], "call_abc123")
                self.assertEqual(r2_payload["messages"][3]["role"], "tool")
                self.assertEqual(r2_payload["messages"][3]["tool_call_id"], "call_abc123")
                tool_content = json.loads(r2_payload["messages"][3]["content"])
                self.assertEqual(
                    tool_content,
                    {
                        "results": [
                            {
                                "title": "CANARY_TITLE Python Downloads",
                                "snippet": "CANARY_SNIPPET Python 3.13.2 is the latest stable release.",
                            }
                        ]
                    },
                )

                # Logs across the root logger at DEBUG (including chat_tools, searxng,
                # chat_provider, and aiohttp) must never contain the canary query, title,
                # snippet, or URL.
                log_dump = repr([r.__dict__ for r in logs.records]) + "\n" + "\n".join(logs.output)
                self.assertNotIn(canary, log_dump)
                self.assertNotIn("CANARY_TITLE", log_dump)
                self.assertNotIn("CANARY_SNIPPET", log_dump)
                self.assertNotIn("python.example", log_dump)
                self.assertTrue(
                    any(
                        getattr(r, "tool_name", None) == "web_search"
                        and getattr(r, "result_count", None) == 1
                        and getattr(r, "category", None) == "ok"
                        for r in logs.records
                    )
                )
                # Confirm DEBUG provider-round logs were actually captured too.
                self.assertTrue(
                    any(
                        r.name == "aibot.core.chat_tools"
                        and r.levelname == "DEBUG"
                        and getattr(r, "round", None) == 1
                        for r in logs.records
                    )
                )
                self.assertTrue(
                    any(
                        r.name == "aibot.core.chat_tools"
                        and r.levelname == "DEBUG"
                        and getattr(r, "round", None) == 2
                        for r in logs.records
                    )
                )
            finally:
                await searx_client.close()
                await provider.close()
        finally:
            await searx_runner.cleanup()
            await prov_runner.cleanup()


class TestPrivateSearchDispatch(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = SearxngClient("http://search.test:8080")
        self.endpoint = AsyncMock(return_value=(SearchHit("Title", "Snippet"),))
        patched = patch.object(self.client, "_execute_request", self.endpoint)
        patched.start()
        self.addCleanup(patched.stop)
        self.addAsyncCleanup(self.client.close)
        self.messages = (
            ChatMessage("system", "Notes include password=PersonaFixture42"),
            ChatMessage("user", "Earlier password=HistoryFixture42. Now password=CurrentFixture42"),
        )

    async def turn(
        self, query, *, request="public research", second=None, freshness=lambda: True,
        privacy=PrivacyContext(),
    ):
        call = ToolCall("protected-call", "web_search", json.dumps({"query": query}))
        self.complete = AsyncMock(side_effect=[
            ToolCallTurn(tool_calls=(call,)), second or TextTurn(text="reply", finish_reason="stop"),
        ])
        return await run_tool_turn(
            provider=SimpleNamespace(complete_turn=self.complete),
            base_url="https://upstream.example/v1",
            model="fixture",
            api_key=None,
            session_id="session",
            messages=self.messages,
            advertised_specs=tuple(build_runtime_tool_registry(self.client).values()),
            context_tokens=4096,
            tool_turn_timeout_s=30,
            web_search_timeout_s=4,
            tool_output_bytes=2048,
            web_search_max_results=4,
            web_search_requests_per_minute=1,
            is_fresh=freshness,
            request_text=request,
            privacy=privacy,
        )

    def continuation(self):
        self.assertEqual(self.complete.await_count, 2)
        args, kwargs = self.complete.call_args
        self.assertIsNone(kwargs["tools"])
        self.assertEqual(args[3][:2], self.messages)
        replay, result = args[3][2:]
        self.assertEqual(replay.tool_calls[0].id, "protected-call")
        self.assertEqual(result.tool_call_id, "protected-call")
        return json.loads(replay.tool_calls[0].arguments), json.loads(result.content)

    async def test_blocked_queries_skip_dispatch_and_rate_slot_and_keep_context(self):
        fixture = "password=GeneratedFixture42"
        outcome = await self.turn("public !g " + fixture, request=self.messages[1].content)
        self.assertEqual(outcome.reply, "reply")
        self.endpoint.assert_not_awaited()
        self.assertEqual(list(self.client._start_timestamps), [])
        args, result = self.continuation()
        self.assertEqual(args, {"query": "[redacted]"})
        self.assertEqual(result, {"results": [], "note": "search not run: private information"})

    async def test_phone_split_by_selector_is_blocked_without_charging_rate_limit(self):
        with patch("aibot.core.chat_tools.prepare_search_query", wraps=prepare_search_query) as guard:
            outcome = await self.turn("+1 415 !g 555 0100")
        self.assertEqual(guard.call_args.args, ("+1 415 555 0100",))
        self.endpoint.assert_not_awaited()
        self.assertEqual(list(self.client._start_timestamps), [])
        args, result = self.continuation()
        self.assertEqual(args, {"query": "[redacted]"})
        self.assertEqual(result, {"results": [], "note": "search not run: private information"})
        self.assertEqual(outcome.reply, "reply")

    async def test_rewrite_with_only_a_privacy_label_left_skips_search(self):
        for query in ("my address is 12 Oak Lane", "this is my address 12 Oak Lane", "my number is 415 555 0100"):
            with self.subTest(query=query):
                await self.turn(query)
                self.endpoint.assert_not_awaited()
                self.assertEqual(list(self.client._start_timestamps), [])
                self.assertEqual(
                    self.continuation(),
                    ({"query": "[redacted]"}, {"results": [], "note": "search not run: private information"}),
                )

    async def test_guard_exception_and_failed_round_two_return_fixed_copy(self):
        with patch("aibot.core.chat_tools.prepare_search_query", side_effect=RuntimeError("private")):
            outcome = await self.turn("public", second=ChatProviderError("deadline"))
        self.assertTrue(outcome.trusted_reply)
        self.assertEqual(outcome.reply, PRIVATE_SEARCH_REPLY)
        self.continuation()
        self.endpoint.assert_not_awaited()
        self.assertEqual(list(self.client._start_timestamps), [])

        outcome = await self.turn(
            "server information", request="Where is the bot hosted?",
            second=ChatProviderError("deadline"),
        )
        self.assertEqual(outcome.reply, BOT_LOCATION_REPLY)
        self.assertTrue(outcome.trusted_reply)
        self.endpoint.assert_not_awaited()

    async def test_bracketed_ipv4_and_configured_host_never_dispatch(self):
        for query, privacy in (
            ("whois [52.10.20.30]", PrivacyContext()),
            ("status of [52.10.20.30]", PrivacyContext(host_ips=frozenset({"52.10.20.30"}))),
        ):
            with self.subTest(query=query):
                self.endpoint.reset_mock()
                self.client._start_timestamps.clear()
                await self.turn(query, privacy=privacy)
                self.endpoint.assert_not_awaited()
                self.assertEqual(list(self.client._start_timestamps), [])
                self.assertEqual(
                    self.continuation(),
                    ({"query": "[redacted]"}, {"results": [], "note": "search not run: private information"}),
                )

    async def test_non_privacy_query_rejections_use_bad_arguments_recovery(self):
        for query in ("public\x00query", "public\u200bquery", "!g :fr <10"):
            with self.subTest(query=query):
                with self.assertLogs("aibot.core.chat_tools") as logs:
                    outcome = await self.turn(query)
                self.assertIn("bad_args", [getattr(record, "category", None) for record in logs.records])
                self.assertEqual(outcome.reply, "reply")
                self.assertEqual(self.complete.await_count, 2)
                self.assertEqual(self.complete.call_args.args[3], self.messages)
                self.endpoint.assert_not_awaited()
                self.assertEqual(list(self.client._start_timestamps), [])

    async def test_255_and_256_reach_guard_but_257_recovers_before_guard(self):
        for size in (255, 256, 257):
            with self.subTest(size=size):
                query = "x" * size
                self.endpoint.reset_mock()
                self.client._start_timestamps.clear()
                with patch("aibot.core.chat_tools.prepare_search_query", wraps=prepare_search_query) as guard:
                    outcome = await self.turn(query)
                self.assertEqual(outcome.reply, "reply")
                if size <= 256:
                    self.assertEqual(guard.call_args.args, (query,))
                    self.endpoint.assert_awaited_once()
                    self.assertEqual(self.continuation()[0], {"query": query})
                else:
                    guard.assert_not_called()
                    self.endpoint.assert_not_awaited()
                    self.assertEqual(self.complete.call_args.args[3], self.messages)

    async def test_incidental_rewrite_and_empty_results_note(self):
        self.endpoint.side_effect = SearxngError("empty_results")
        outcome = await self.turn(
            "public alice@private.invalid :en notes",
            second=ChatProviderError("deadline"),
        )
        self.assertTrue(outcome.failed)
        self.assertEqual(self.endpoint.call_args.args, ("public notes",))
        args, result = self.continuation()
        self.assertEqual(args, {"query": "public notes"})
        self.assertEqual(result, {"results": [], "note": "no usable search results"})



if __name__ == "__main__":
    unittest.main()
