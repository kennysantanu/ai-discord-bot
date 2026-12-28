"""End-to-end lifecycle tests for the Chat feature extension on a real AIBot."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

try:
    import discord

    from aibot.bot.client import AIBot
    from aibot.bot.reconcile import ReconcileResult, reconcile_once
    from aibot.core.chat_provider import FullTextTurn
    from aibot.core.chat_settings import (
        ChannelToolChange,
        ChatProfilesUpdate,
        ChatSettingsUpdate,
        ChatToolsUpdate,
        update_chat_profiles,
        update_chat_settings,
        update_chat_tools,
    )
    from aibot.core.chat_tools import WEB_SEARCH_TOOL_NAME
    from aibot.core.config import Config
    from aibot.core.db import connect, transaction
    from aibot.core.migrate import migrate
    from aibot.core.registry import MANIFESTS, list_features, seed_features, toggle
    from aibot.core.searxng import SearchHit, SearxngSearchOutcome

    HAS_CHAT_DEPS = True
except ModuleNotFoundError:
    HAS_CHAT_DEPS = False


def _make_message(
    content: str = "<@99> hello",
    *,
    user: int = 1,
    channel: int = 10,
    parent: int | None = None,
    guild: int | None = 7,
    display_name: str = "Alex",
) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        guild=SimpleNamespace(id=guild, me=SimpleNamespace(id=99)) if guild is not None else None,
        channel=SimpleNamespace(
            id=channel,
            parent_id=parent,
            typing=AsyncMock(),
            fetch_message=AsyncMock(),
            send=AsyncMock(),
            permissions_for=lambda _me: SimpleNamespace(read_message_history=True),
        ),
        author=SimpleNamespace(id=user, bot=False, display_name=display_name),
        webhook_id=None,
        type=discord.MessageType.default,
        flags=SimpleNamespace(value=0),
        is_system=lambda: False,
        reference=None,
        attachments=[],
        reply=AsyncMock(),
        add_reaction=AsyncMock(),
        remove_reaction=AsyncMock(),
    )


def _native_reply(msg: SimpleNamespace, *, target_author_id: int = 99) -> SimpleNamespace:
    msg.type = discord.MessageType.reply
    msg.reference = SimpleNamespace(
        channel_id=msg.channel.id,
        message_id=77,
        resolved=SimpleNamespace(author=SimpleNamespace(id=target_author_id)),
        cached_message=None,
    )
    return msg


@unittest.skipUnless(HAS_CHAT_DEPS, "chat feature dependencies are not installed")
class TestChatFeatureLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "chat_feature.db"
        self.config = Config(
            env="test",
            db_path=self.db_path,
            guild_id=7,
            discord_token=None,
            log_level="WARNING",
        )
        self.conn = connect(self.db_path)
        migrate(self.conn)
        seed_features(self.conn, MANIFESTS)
        with transaction(self.conn):
            self.conn.execute("UPDATE chat_settings SET context_messages = 0 WHERE id = 1")
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', 'now', 'test')"
            )

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    async def _make_bot(
        self,
        *,
        enable_message_content: bool = True,
        searxng_origin: str | None = None,
    ) -> AIBot:
        cfg = Config(
            env="test",
            db_path=self.db_path,
            guild_id=7,
            discord_token=None,
            log_level="WARNING",
            searxng_origin=searxng_origin,
        )
        bot = AIBot(cfg, self.conn, enable_message_content=enable_message_content)
        await bot._async_setup_hook()
        bot._connection.user = SimpleNamespace(id=99)
        bot.tree.sync = AsyncMock(return_value=[])
        return bot

    def _chat_state(self):
        return {s.key: s for s in list_features(self.conn)}["chat"]

    def _enable_generated_replies(self, *, fallback: str = "zzz") -> None:
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=rev,
                enabled=True,
                fallback_reply=fallback,
                base_url="https://provider.example/v1",
                model="fixture-model",
            ),
            key_file=None,
            actor="test",
        )

    def _dispatch_message(self, bot: AIBot, msg: SimpleNamespace) -> list[asyncio.Task[object]]:
        before = set(asyncio.all_tasks())
        bot.dispatch("message", msg)
        return [task for task in asyncio.all_tasks() - before]

    async def _dispatch_and_wait(self, bot: AIBot, msg: SimpleNamespace) -> None:
        tasks = self._dispatch_message(bot, msg)
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)

    def _assert_silent(self, msg: SimpleNamespace) -> None:
        msg.reply.assert_not_awaited()
        msg.channel.send.assert_not_awaited()
        msg.add_reaction.assert_not_awaited()
        msg.channel.typing.assert_not_awaited()

    async def test_startup_toggles_restart_and_zero_command_syncs(self) -> None:
        bot = await self._make_bot()
        bot.chat_provider.complete = AsyncMock(return_value="model reply")
        bot.searxng_client.search = AsyncMock(return_value=[])
        try:
            # Initial reconcile with all features seeded off: 0 listeners, 0 syncs.
            initial = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(initial, ReconcileResult(applied=(), failed=()))
            self.assertEqual(len(bot.extra_events.get("on_message", [])), 0)
            self.assertNotIn("modules.chat.cog", bot.extensions)
            bot.tree.sync.assert_not_awaited()

            off_msg = _make_message("<@99> while off", user=1)
            await self._dispatch_and_wait(bot, off_msg)
            self._assert_silent(off_msg)
            bot.chat_provider.complete.assert_not_awaited()
            bot.searxng_client.search.assert_not_awaited()

            # Off -> On (including no-op repeat toggle and repeated reconcile).
            rev1 = toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            self.assertEqual(rev1, 1)
            self.assertEqual(toggle(self.conn, "chat", True, bot.capabilities, actor="admin"), 1)
            res_on = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(res_on, ReconcileResult(applied=("chat",), failed=()))
            self.assertEqual(len(bot.extra_events.get("on_message", [])), 1)
            self.assertIn("modules.chat.cog", bot.extensions)
            self.assertEqual(self._chat_state().status, "applied")
            bot.tree.sync.assert_not_awaited()

            repeat_on = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(repeat_on, ReconcileResult(applied=(), failed=()))
            self.assertEqual(len(bot.extra_events.get("on_message", [])), 1)

            # Enabled with generated replies off -> one zzz fallback, zero upstream calls.
            fallback_msg = _make_message("<@99> fallback check", user=1)
            await self._dispatch_and_wait(bot, fallback_msg)
            fallback_msg.reply.assert_awaited_once()
            self.assertEqual(fallback_msg.reply.call_args.args, ("zzz",))
            bot.chat_provider.complete.assert_not_awaited()

            # Enabled with generated replies on -> one model reply (separate allowed thread avoids 3s channel cooldown).
            self._enable_generated_replies()
            gen_msg = _make_message("<@99> generated check", user=2, channel=11, parent=10)
            await self._dispatch_and_wait(bot, gen_msg)
            gen_msg.reply.assert_awaited_once()
            self.assertEqual(gen_msg.reply.call_args.args, ("model reply",))
            self.assertEqual(bot.chat_provider.complete.await_count, 1)

            # On -> Off (including no-op toggle and repeated reconcile).
            rev2 = toggle(self.conn, "chat", False, bot.capabilities, actor="admin")
            self.assertEqual(rev2, 2)
            self.assertEqual(toggle(self.conn, "chat", False, bot.capabilities, actor="admin"), 2)
            res_off = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(res_off, ReconcileResult(applied=("chat",), failed=()))
            self.assertEqual(len(bot.extra_events.get("on_message", [])), 0)
            self.assertNotIn("modules.chat.cog", bot.extensions)
            self.assertEqual(self._chat_state().status, "disabled")
            bot.tree.sync.assert_not_awaited()

            repeat_off = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(repeat_off, ReconcileResult(applied=(), failed=()))

            silent_after_off = _make_message("<@99> silent after off", user=3)
            await self._dispatch_and_wait(bot, silent_after_off)
            self._assert_silent(silent_after_off)
            self.assertEqual(bot.chat_provider.complete.await_count, 1)
            bot.searxng_client.search.assert_not_awaited()

            # Off -> On again: listener count returns to 1, fresh cooldown allows same user immediately.
            rev3 = toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            self.assertEqual(rev3, 3)
            res_reload = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(res_reload, ReconcileResult(applied=("chat",), failed=()))
            self.assertEqual(len(bot.extra_events.get("on_message", [])), 1)
            bot.tree.sync.assert_not_awaited()

            reloaded_msg = _make_message("<@99> after reload", user=2)
            await self._dispatch_and_wait(bot, reloaded_msg)
            reloaded_msg.reply.assert_awaited_once()
            self.assertEqual(reloaded_msg.reply.call_args.args, ("model reply",))
            self.assertEqual(bot.chat_provider.complete.await_count, 2)
        finally:
            await bot.close()

        # Shutdown left the enabled feature row intact; a fresh AIBot loads Chat on startup reconcile.
        state_after_close = self._chat_state()
        self.assertTrue(state_after_close.desired)
        self.assertEqual(state_after_close.status, "applied")
        self.assertEqual(state_after_close.revision, 3)

        restarted = await self._make_bot()
        restarted.chat_provider.complete = AsyncMock(return_value="restarted reply")
        try:
            res_restart = await reconcile_once(
                restarted, self.conn, restarted.manifests, restarted.capabilities
            )
            self.assertEqual(res_restart, ReconcileResult(applied=("chat",), failed=()))
            self.assertEqual(len(restarted.extra_events.get("on_message", [])), 1)
            restarted.tree.sync.assert_not_awaited()

            restart_msg = _make_message("<@99> after restart", user=4)
            await self._dispatch_and_wait(restarted, restart_msg)
            restart_msg.reply.assert_awaited_once()
            self.assertEqual(restart_msg.reply.call_args.args, ("restarted reply",))
        finally:
            await restarted.close()

    async def test_degraded_intent_and_client_reuse_across_toggles(self) -> None:
        # Part A: degraded mode (no Message Content) still answers literal mentions and ignores reply-only.
        self._enable_generated_replies()
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev,
                default_character_id=None,
                context_tokens=4096,
                context_messages=10,
            ),
            actor="test",
        )

        degraded = await self._make_bot(enable_message_content=False)
        degraded.chat_provider.complete = AsyncMock(return_value="degraded reply")
        try:
            toggle(self.conn, "chat", True, degraded.capabilities, actor="admin")
            res = await reconcile_once(degraded, self.conn, degraded.manifests, degraded.capabilities)
            self.assertEqual(res, ReconcileResult(applied=("chat",), failed=()))

            reply_only = _native_reply(_make_message("", user=1))
            reply_only.attachments = ["file.png"]
            await self._dispatch_and_wait(degraded, reply_only)
            self._assert_silent(reply_only)
            degraded.chat_provider.complete.assert_not_awaited()

            history_called = False

            def _unexpected_history(**_kwargs):
                nonlocal history_called
                history_called = True
                raise AssertionError("history must not be called in degraded mode")

            mention = _make_message("<@99> direct mention in degraded mode", user=2)
            mention.channel.history = _unexpected_history
            with self.assertLogs("aibot.bot.chat", level="WARNING"):
                await self._dispatch_and_wait(degraded, mention)
            self.assertFalse(history_called)
            mention.reply.assert_awaited_once()
            self.assertEqual(mention.reply.call_args.args, ("degraded reply",))
        finally:
            await degraded.close()

        # Part B: provider and search clients are reused across toggles and closed once on shutdown.
        rev_tools = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev_tools,
                default_character_id=None,
                context_tokens=4096,
                context_messages=0,
            ),
            actor="test",
        )
        rev_tools = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_tools(
            self.conn,
            ChatToolsUpdate(
                expected_revision=rev_tools,
                tools_enabled=True,
                tool_turn_timeout_s=30,
                web_search_timeout_s=4,
                tool_output_bytes=2048,
                web_search_max_results=4,
                web_search_requests_per_minute=12,
                channel_tools=(
                    ChannelToolChange(
                        guild_id="7",
                        channel_id="10",
                        tool_name=WEB_SEARCH_TOOL_NAME,
                        enabled=True,
                    ),
                ),
            ),
            registered_tools=(WEB_SEARCH_TOOL_NAME,),
            actor="test",
            require_catalog_for_enable=False,
        )

        bot = await self._make_bot(searxng_origin="http://searxng.test:8080")
        provider_obj = bot.chat_provider
        search_obj = bot.searxng_client
        real_provider_close = provider_obj.close
        real_search_close = search_obj.close
        provider_close_count = 0
        search_close_count = 0

        async def _count_provider_close() -> None:
            nonlocal provider_close_count
            provider_close_count += 1
            await real_provider_close()

        async def _count_search_close() -> None:
            nonlocal search_close_count
            search_close_count += 1
            await real_search_close()

        provider_obj.close = _count_provider_close  # type: ignore[method-assign]
        search_obj.close = _count_search_close  # type: ignore[method-assign]
        provider_obj.complete_turn = AsyncMock(
            return_value=FullTextTurn(text="search backed answer", finish_reason="stop")
        )
        search_obj.search = AsyncMock(
            return_value=SearxngSearchOutcome(
                ok=True,
                hits=(SearchHit(title="Python Releases", snippet="Python 3.11 is released."),),
            )
        )

        try:
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            cog1 = bot.get_cog("ChatCog")
            assert cog1 is not None
            self.assertIs(cog1.mention_chat.provider, provider_obj)
            self.assertIs(cog1.mention_chat.search_client, search_obj)

            m1 = _make_message("<@99> search for Python releases", user=1)
            await self._dispatch_and_wait(bot, m1)
            m1.reply.assert_awaited_once()
            self.assertEqual(m1.reply.call_args.args, ("search backed answer",))
            self.assertEqual(search_obj.search.await_count, 1)
            self.assertEqual(provider_obj.complete_turn.await_count, 1)

            # Toggle off then on: clients stay open and reused.
            toggle(self.conn, "chat", False, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(provider_close_count, 0)
            self.assertEqual(search_close_count, 0)

            toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            cog2 = bot.get_cog("ChatCog")
            assert cog2 is not None
            self.assertIsNot(cog2, cog1)
            self.assertIs(cog2.mention_chat.provider, provider_obj)
            self.assertIs(cog2.mention_chat.search_client, search_obj)
            self.assertEqual(provider_close_count, 0)
            self.assertEqual(search_close_count, 0)

            m2 = _make_message("<@99> search for Python releases", user=1)
            await self._dispatch_and_wait(bot, m2)
            m2.reply.assert_awaited_once()
            self.assertEqual(m2.reply.call_args.args, ("search backed answer",))
            self.assertEqual(search_obj.search.await_count, 2)
            self.assertEqual(provider_obj.complete_turn.await_count, 2)
        finally:
            await bot.close()

        self.assertEqual(provider_close_count, 1)
        self.assertEqual(search_close_count, 1)

    async def test_queued_callback_and_held_provider_cancelled_on_disable(self) -> None:
        self._enable_generated_replies()
        bot = await self._make_bot()
        try:
            # Part A: callback already queued via dispatch before unload never enters MentionChat.
            toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            cog = bot.get_cog("ChatCog")
            assert cog is not None
            handle_spy = AsyncMock(wraps=cog.mention_chat.handle)
            cog.mention_chat.handle = handle_spy  # type: ignore[method-assign]

            queued_msg = _make_message("<@99> queued before unload", user=1)
            queued_tasks = self._dispatch_message(bot, queued_msg)
            self.assertTrue(queued_tasks)

            # Unload before yielding to the queued callback.
            toggle(self.conn, "chat", False, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            await asyncio.wait_for(asyncio.gather(*queued_tasks), timeout=2.0)

            handle_spy.assert_not_awaited()
            self._assert_silent(queued_msg)

            # Part B: held provider turn with typing active stays pending until reconcile,
            # then cancels cleanly with typing cleanup and zero reply attempts.
            toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)

            typing_started = asyncio.Event()
            typing_cleaned = asyncio.Event()
            provider_entered = asyncio.Event()
            release_provider = asyncio.Event()
            provider_cancelled = False

            async def _fake_refresh_typing(_channel, _started_at) -> None:
                typing_started.set()
                try:
                    await asyncio.Future()
                finally:
                    typing_cleaned.set()

            async def _held_complete(*_args, **_kwargs) -> str:
                nonlocal provider_cancelled
                await typing_started.wait()
                provider_entered.set()
                try:
                    await release_provider.wait()
                    return "should never be sent"
                except asyncio.CancelledError:
                    provider_cancelled = True
                    raise

            bot.chat_provider.complete = _held_complete  # type: ignore[method-assign]

            held_msg = _make_message("<@99> hold this turn", user=2)
            with patch("aibot.bot.chat._refresh_typing", side_effect=_fake_refresh_typing):
                held_tasks = self._dispatch_message(bot, held_msg)
                await asyncio.wait_for(provider_entered.wait(), timeout=2.0)

                # Disable request stays pending until reconcile runs.
                disable_rev = toggle(self.conn, "chat", False, bot.capabilities, actor="admin")
                pending_state = self._chat_state()
                self.assertEqual(pending_state.revision, disable_rev)
                self.assertFalse(pending_state.desired)
                self.assertEqual(pending_state.status, "pending")
                self.assertFalse(provider_cancelled)

                # Reconcile unloads Chat, cancelling the held turn and cleaning up typing.
                res_off = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
                self.assertEqual(res_off, ReconcileResult(applied=("chat",), failed=()))
                self.assertTrue(provider_cancelled)
                self.assertTrue(typing_cleaned.is_set())
                self.assertEqual(
                    [t for t in asyncio.all_tasks() if t.get_name() == "chat-typing"],
                    [],
                )
                disabled_state = self._chat_state()
                self.assertEqual(disabled_state.status, "disabled")
                self.assertEqual(disabled_state.applied_revision, disable_rev)

                release_provider.set()
                await asyncio.wait_for(asyncio.gather(*held_tasks), timeout=2.0)

            held_msg.reply.assert_not_awaited()
            held_msg.channel.send.assert_not_awaited()

            # Fresh mention after disabled revision applies stays silent.
            fresh_msg = _make_message("<@99> after disable", user=3)
            await self._dispatch_and_wait(bot, fresh_msg)
            self._assert_silent(fresh_msg)
        finally:
            await bot.close()

    async def test_held_discord_reply_cancels_locally_without_fallback_or_duplicate(self) -> None:
        bot = await self._make_bot()
        try:
            toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
            await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)

            send_submitted = asyncio.Event()
            finish_wire_send = asyncio.Event()
            wire_delivered = asyncio.Event()
            reply_cancelled = False
            wire_tasks: list[asyncio.Task[None]] = []
            submitted_payloads: list[str] = []

            async def _fake_wire_delivery() -> None:
                await finish_wire_send.wait()
                wire_delivered.set()

            async def _held_reply(content: str, **_kwargs) -> None:
                nonlocal reply_cancelled
                submitted_payloads.append(content)
                wire_tasks.append(asyncio.create_task(_fake_wire_delivery()))
                send_submitted.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    reply_cancelled = True
                    raise

            msg = _make_message("<@99> held reply", user=1)
            msg.reply = AsyncMock(side_effect=_held_reply)

            dispatched = self._dispatch_message(bot, msg)
            await asyncio.wait_for(send_submitted.wait(), timeout=2.0)

            toggle(self.conn, "chat", False, bot.capabilities, actor="admin")
            res_off = await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)
            self.assertEqual(res_off, ReconcileResult(applied=("chat",), failed=()))
            await asyncio.wait_for(asyncio.gather(*dispatched), timeout=2.0)

            # Local send coroutine was cancelled and awaited; no fallback send or duplicate reply.
            self.assertTrue(reply_cancelled)
            self.assertEqual(msg.reply.await_count, 1)
            msg.channel.send.assert_not_awaited()
            self.assertEqual(submitted_payloads, ["zzz"])

            # Fresh message after unload stays silent.
            fresh = _make_message("<@99> fresh after held reply", user=2)
            await self._dispatch_and_wait(bot, fresh)
            self._assert_silent(fresh)

            # The already-submitted wire request completes independently after unload.
            self.assertFalse(wire_delivered.is_set())
            finish_wire_send.set()
            await asyncio.wait_for(asyncio.gather(*wire_tasks), timeout=2.0)
            self.assertTrue(wire_delivered.is_set())
            self.assertEqual(submitted_payloads, ["zzz"])
        finally:
            await bot.close()

    async def test_shutdown_with_held_turn_unloads_chat_before_closing_clients(self) -> None:
        self._enable_generated_replies()
        bot = await self._make_bot(searxng_origin="http://searxng.test:8080")

        toggle(self.conn, "chat", True, bot.capabilities, actor="admin")
        await reconcile_once(bot, self.conn, bot.manifests, bot.capabilities)

        events: list[str] = []
        typing_started = asyncio.Event()
        provider_entered = asyncio.Event()

        async def _fake_refresh_typing(_channel, _started_at) -> None:
            typing_started.set()
            try:
                await asyncio.Future()
            finally:
                events.append("typing_unwound")

        async def _held_complete(*_args, **_kwargs) -> str:
            await typing_started.wait()
            provider_entered.set()
            try:
                await asyncio.Future()
            finally:
                events.append("provider_unwound")

        real_searxng_close = bot.searxng_client.close
        real_provider_close = bot.chat_provider.close

        async def _tracked_searxng_close() -> None:
            events.append("searxng_closed")
            await real_searxng_close()

        async def _tracked_provider_close() -> None:
            events.append("provider_closed")
            await real_provider_close()

        bot.chat_provider.complete = _held_complete  # type: ignore[method-assign]
        bot.searxng_client.close = _tracked_searxng_close  # type: ignore[method-assign]
        bot.chat_provider.close = _tracked_provider_close  # type: ignore[method-assign]

        msg = _make_message("<@99> shutdown during turn", user=1)
        with patch("aibot.bot.chat._refresh_typing", side_effect=_fake_refresh_typing):
            dispatched = self._dispatch_message(bot, msg)
            await asyncio.wait_for(provider_entered.wait(), timeout=2.0)

            await bot.close()
            await asyncio.wait_for(asyncio.gather(*dispatched), timeout=2.0)

        # Turn and typing cleanup finished before either shared client closed.
        self.assertIn("provider_unwound", events)
        self.assertIn("typing_unwound", events)
        self.assertIn("searxng_closed", events)
        self.assertIn("provider_closed", events)
        first_client_close = min(events.index("searxng_closed"), events.index("provider_closed"))
        self.assertLess(events.index("provider_unwound"), first_client_close)
        self.assertLess(events.index("typing_unwound"), first_client_close)

        # Cog is removed, no reply (including generic failure reply) was attempted, and DB row stays enabled.
        self.assertNotIn("modules.chat.cog", bot.extensions)
        self.assertIsNone(bot.get_cog("ChatCog"))
        self.assertEqual([t for t in asyncio.all_tasks() if t.get_name() == "chat-typing"], [])
        msg.reply.assert_not_awaited()
        msg.channel.send.assert_not_awaited()

        state = self._chat_state()
        self.assertTrue(state.desired)
        self.assertEqual(state.status, "applied")


if __name__ == "__main__":
    unittest.main()
