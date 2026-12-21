"""Tests for aibot.bot.runner startup, per-attempt cleanup, and 4014 degraded fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import discord

    from aibot.bot import runner as runner_mod
    from aibot.bot.chat import MentionChat
    from aibot.bot.client import AIBot
    from aibot.core.chat_prompt import CONTEXT_UNAVAILABLE_INSTRUCTION
    from aibot.core.chat_settings import (
        ChatKeyFileError,
        ChatProfilesUpdate,
        ChatSettingsUpdate,
        KeyAction,
        load_runtime_chat_settings,
        update_chat_profiles,
        update_chat_settings,
    )
    from aibot.core.registry import BASE_INTENTS, REQUIRED_INTENTS, Capabilities

    HAS_BOT_DEPS = True
except ModuleNotFoundError:
    HAS_BOT_DEPS = False

from aibot.core.config import Config, Secret, load_config
from aibot.core.db import connect, transaction
from aibot.core.migrate import migrate


class _FakeConnectionClosed(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"WebSocket closed with {code}")
        self.code = code


_FakeConnectionClosed.__name__ = "ConnectionClosed"


class _FakeRunnerBot:
    """Fake AIBot for exercising run_bot attempt lifecycles without Discord sockets."""

    def __init__(
        self,
        config: Config,
        conn,
        manifests,
        *,
        enable_message_content: bool = True,
        enable_members: bool = False,
        members_intent_status: str | None = None,
        on_start=None,
        extra_privileged: tuple[str, ...] = (),
        provider=None,
    ) -> None:
        self.config = config
        self.conn = conn
        self.manifests = tuple(manifests)
        self.enable_message_content = enable_message_content
        self.enable_members = enable_members
        self.members_intent_status = (
            members_intent_status
            if members_intent_status is not None
            else ("enabled" if enable_members else "off")
        )
        self.intents = SimpleNamespace(
            guilds=True,
            guild_messages=True,
            guild_reactions=True,
            emojis_and_stickers=True,
            dm_messages=False,
            message_content=bool(enable_message_content),
            members=bool(enable_members) or ("members" in extra_privileged),
            presences="presences" in extra_privileged,
        )
        active_intents = set(BASE_INTENTS)
        if enable_message_content:
            active_intents.add("message_content")
        if enable_members:
            active_intents.add("members")
        self.capabilities = Capabilities(
            has_llm=False,
            intents=frozenset(active_intents),
            available_extensions=frozenset(),
        )
        self.message_content_enabled = bool(enable_message_content)
        self.setup_complete = asyncio.Event()
        self.loaded_extensions: set[str] = set()
        self.extensions: dict[str, object] = {}
        self.unloaded_extensions: list[str] = []
        self.closed = False
        self.close_count = 0
        self.start_tokens: list[str] = []
        self._on_start = on_start
        self.user = SimpleNamespace(id=99)
        self.provider = provider or SimpleNamespace(complete=mock.AsyncMock(return_value="degraded ok"))
        self.mention_chat = MentionChat(
            config,
            conn,
            self.provider,
            message_content_enabled=self.message_content_enabled,
        )

    def is_closed(self) -> bool:
        return self.closed

    async def unload_extension(self, name: str) -> None:
        self.unloaded_extensions.append(name)
        self.loaded_extensions.discard(name)
        self.extensions.pop(name, None)

    async def close(self) -> None:
        self.close_count += 1
        self.closed = True

    async def on_message(self, message) -> None:
        if self.user is not None:
            await self.mention_chat.handle(message, self.user.id)

    async def start(self, token: str) -> None:
        self.start_tokens.append(token)
        if self._on_start is not None:
            await self._on_start(self)


@unittest.skipUnless(HAS_BOT_DEPS, "discord.py is not installed")
class TestRunnerDegradedFallback(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = Config(
            env="test",
            db_path=Path(self._tmp.name) / "runner.db",
            guild_id=7,
            discord_token=Secret("fixture-token"),
            log_level="WARNING",
        )
        self.conn = connect(self.config.db_path)
        migrate(self.conn)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                "VALUES ('7', '10', 'now', 'test')"
            )

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    async def test_privileged_intents_rejection_cleans_up_and_connects_once_degraded(self) -> None:
        update_chat_settings(
            self.conn,
            ChatSettingsUpdate(
                expected_revision=0,
                enabled=True,
                fallback_reply="zzz",
                base_url="https://provider.example/v1",
                model="test-model",
            ),
            key_file=None,
            actor="test",
        )
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=1,
                default_character_id=None,
                context_tokens=4096,
                context_messages=10,
            ),
            actor="test",
        )

        created: list[_FakeRunnerBot] = []
        loop_events: list[tuple[str, int, str]] = []
        attempt1_heartbeat_started = asyncio.Event()
        attempt2_heartbeat_started = asyncio.Event()
        history_called = False

        async def _fake_reconcile_loop(bot, _conn, _manifests, caps, *, interval=2.0, stop=None):
            _ = interval
            idx = created.index(bot) + 1
            loop_events.append(("reconcile_start", idx, ",".join(sorted(caps.intents))))
            try:
                assert stop is not None
                await stop.wait()
            finally:
                loop_events.append(("reconcile_end", idx, ",".join(sorted(caps.intents))))

        async def _fake_heartbeat_loop(_conn, bot, *, interval=30.0, stop=None):
            _ = interval
            idx = created.index(bot) + 1
            loop_events.append(("heartbeat_start", idx, str(bot.message_content_enabled)))
            if idx == 1:
                attempt1_heartbeat_started.set()
            elif idx == 2:
                attempt2_heartbeat_started.set()
            try:
                assert stop is not None
                await stop.wait()
            finally:
                loop_events.append(("heartbeat_end", idx, str(bot.message_content_enabled)))

        async def _on_start(bot: _FakeRunnerBot) -> None:
            if bot.enable_message_content:
                # Simulate setup_hook completing and loading an extension before Identify fails.
                bot.loaded_extensions.add("modules.deadlock.cog")
                bot.extensions["modules.deadlock.cog"] = object()
                bot.setup_complete.set()
                await asyncio.wait_for(attempt1_heartbeat_started.wait(), timeout=2.0)
                raise discord.PrivilegedIntentsRequired(None)

            # Attempt 2 must only begin after attempt 1 was fully cleaned up.
            first = created[0]
            self.assertTrue(first.closed)
            self.assertEqual(first.unloaded_extensions, ["modules.deadlock.cog"])
            self.assertIn(("heartbeat_end", 1, "True"), loop_events)

            bot.setup_complete.set()
            await asyncio.wait_for(attempt2_heartbeat_started.wait(), timeout=2.0)

            # Direct mention works in degraded mode with no history call and context unavailable.
            def _unexpected_history(**_kwargs):
                nonlocal history_called
                history_called = True
                raise AssertionError("history must not be called in degraded mode")

            guild = SimpleNamespace(id=7, me=SimpleNamespace(id=99))
            channel = SimpleNamespace(
                id=10,
                parent_id=None,
                permissions_for=lambda _me: SimpleNamespace(read_message_history=True),
                history=_unexpected_history,
                send=mock.AsyncMock(),
            )
            mention_msg = SimpleNamespace(
                content="<@99> hello degraded",
                guild=guild,
                channel=channel,
                author=SimpleNamespace(id=1, bot=False, display_name="Alex"),
                webhook_id=None,
                reply=mock.AsyncMock(),
            )
            with self.assertLogs("aibot.bot.chat", level="WARNING") as chat_logs:
                await bot.on_message(mention_msg)
            self.assertEqual(
                [(r.category, r.reason) for r in chat_logs.records],
                [("channel_context_unavailable", "message_content_denied")],
            )
            self.assertFalse(history_called)
            bot.provider.complete.assert_awaited_once()
            sent_messages = bot.provider.complete.call_args.args[-1]
            self.assertEqual([m.role for m in sent_messages], ["system", "user"])
            self.assertIn(CONTEXT_UNAVAILABLE_INSTRUCTION, sent_messages[0].content)
            self.assertNotIn("Recent channel transcript:", sent_messages[0].content)
            self.assertEqual(sent_messages[1].content, "Alex: hello degraded")
            mention_msg.reply.assert_awaited_once()

        def _make_bot(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_on_start,
            )
            created.append(bot)
            return bot

        with (
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_bot),
            mock.patch.object(runner_mod, "reconcile_loop", side_effect=_fake_reconcile_loop),
            mock.patch.object(runner_mod, "heartbeat_loop", side_effect=_fake_heartbeat_loop),
            self.assertLogs("aibot.bot.runner", level="WARNING") as runner_logs,
        ):
            rc = await runner_mod.run_bot(self.config, self.conn)

        self.assertEqual(rc, 0)
        self.assertEqual(len(created), 2)
        self.assertTrue(created[0].enable_message_content)
        self.assertFalse(created[1].enable_message_content)
        self.assertEqual(created[0].capabilities.intents, REQUIRED_INTENTS)
        self.assertEqual(created[1].capabilities.intents, BASE_INTENTS)
        self.assertNotIn("message_content", created[1].capabilities.intents)
        self.assertTrue(created[0].closed)
        self.assertTrue(created[1].closed)
        self.assertIn(("heartbeat_end", 2, "False"), loop_events)
        self.assertEqual(
            [(r.category, r.reason) for r in runner_logs.records],
            [("channel_context_unavailable", "message_content_denied")],
        )

    async def test_gateway_4014_connection_closed_triggers_single_fallback(self) -> None:
        created: list[_FakeRunnerBot] = []

        async def _on_start(bot: _FakeRunnerBot) -> None:
            if bot.enable_message_content:
                raise _FakeConnectionClosed(4014)

        def _make_bot(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_on_start,
            )
            created.append(bot)
            return bot

        with (
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_bot),
            self.assertLogs("aibot.bot.runner", level="WARNING") as logs,
        ):
            rc = await runner_mod.run_bot(self.config, self.conn)

        self.assertEqual(rc, 0)
        self.assertEqual([b.enable_message_content for b in created], [True, False])
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].reason, "message_content_denied")

    async def test_member_intent_option_uses_three_attempt_fallback_preferring_message_content(
        self,
    ) -> None:
        created: list[_FakeRunnerBot] = []
        member_cfg = Config(
            env="test",
            db_path=self.config.db_path,
            guild_id=7,
            discord_token=Secret("fixture-token"),
            log_level="WARNING",
            reaction_roles_member_intent=True,
        )

        async def _always_reject(_bot: _FakeRunnerBot) -> None:
            raise discord.PrivilegedIntentsRequired(None)

        def _make_bot(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_always_reject,
            )
            created.append(bot)
            return bot

        with (
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_bot),
            self.assertLogs("aibot.bot.runner", level="WARNING") as logs,
        ):
            with self.assertRaises(discord.PrivilegedIntentsRequired):
                await runner_mod.run_bot(member_cfg, self.conn)

        self.assertEqual(
            [
                (b.enable_message_content, b.enable_members, b.members_intent_status)
                for b in created
            ],
            [
                (True, True, "enabled"),
                (True, False, "dropped"),
                (False, False, "dropped"),
            ],
        )
        self.assertTrue(all(b.closed for b in created))
        self.assertEqual(
            [r.reason for r in logs.records],
            ["members_intent_denied", "message_content_denied"],
        )

        # Succeeding on attempt 2 preserves Message Content while marking Members dropped.
        created.clear()

        async def _reject_only_members(bot: _FakeRunnerBot) -> None:
            if bot.enable_members:
                raise discord.PrivilegedIntentsRequired(None)

        def _make_mc_succeed(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_reject_only_members,
            )
            created.append(bot)
            return bot

        with (
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_mc_succeed),
            self.assertLogs("aibot.bot.runner", level="WARNING"),
        ):
            rc = await runner_mod.run_bot(member_cfg, self.conn)
        self.assertEqual(rc, 0)
        self.assertEqual(
            [
                (b.enable_message_content, b.enable_members, b.members_intent_status)
                for b in created
            ],
            [
                (True, True, "enabled"),
                (True, False, "dropped"),
            ],
        )

    async def test_does_not_loop_past_two_attempts_if_second_attempt_fails(self) -> None:
        created: list[_FakeRunnerBot] = []

        async def _always_reject(_bot: _FakeRunnerBot) -> None:
            raise discord.PrivilegedIntentsRequired(None)

        def _make_bot(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_always_reject,
            )
            created.append(bot)
            return bot

        with (
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_bot),
            self.assertLogs("aibot.bot.runner", level="WARNING"),
        ):
            with self.assertRaises(discord.PrivilegedIntentsRequired):
                await runner_mod.run_bot(self.config, self.conn)

        self.assertEqual(len(created), 2)
        self.assertTrue(all(b.closed for b in created))

    async def test_does_not_fallback_when_other_privileged_intents_requested_or_non_4014_error(
        self,
    ) -> None:
        # Case 1: unexpected members privileged intent requested when option is off -> no fallback.
        created: list[_FakeRunnerBot] = []

        async def _reject(_bot: _FakeRunnerBot) -> None:
            raise discord.PrivilegedIntentsRequired(None)

        def _make_with_members(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_reject,
                extra_privileged=("members",),
            )
            created.append(bot)
            return bot

        with mock.patch.object(runner_mod, "AIBot", side_effect=_make_with_members):
            with self.assertRaises(discord.PrivilegedIntentsRequired):
                await runner_mod.run_bot(self.config, self.conn)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)

        # Case 2: non-4014 startup failure -> no fallback.
        created.clear()

        async def _boom(_bot: _FakeRunnerBot) -> None:
            raise RuntimeError("other startup error")

        def _make_boom(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_boom,
            )
            created.append(bot)
            return bot

        with mock.patch.object(runner_mod, "AIBot", side_effect=_make_boom):
            with self.assertRaisesRegex(RuntimeError, "other startup error"):
                await runner_mod.run_bot(self.config, self.conn)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)

    async def test_shutdown_signal_during_first_attempt_skips_fallback_attempt(self) -> None:
        created: list[_FakeRunnerBot] = []
        signal_handlers: dict[int, object] = {}

        class _FakeLoopWrapper:
            def __init__(self, inner) -> None:
                self._inner = inner

            def add_signal_handler(self, sig, callback) -> None:
                signal_handlers[sig] = callback

            def remove_signal_handler(self, sig) -> None:
                signal_handlers.pop(sig, None)

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        async def _on_start(bot: _FakeRunnerBot) -> None:
            # Simulate SIGTERM arriving right before 4014 failure unwinds.
            cb = next(iter(signal_handlers.values()))
            cb()
            raise discord.PrivilegedIntentsRequired(None)

        def _make_bot(
            config,
            conn,
            manifests,
            *,
            enable_message_content=True,
            enable_members=False,
            members_intent_status=None,
        ):
            bot = _FakeRunnerBot(
                config,
                conn,
                manifests,
                enable_message_content=enable_message_content,
                enable_members=enable_members,
                members_intent_status=members_intent_status,
                on_start=_on_start,
            )
            created.append(bot)
            return bot

        real_loop = asyncio.get_running_loop()
        with (
            mock.patch.object(asyncio, "get_running_loop", return_value=_FakeLoopWrapper(real_loop)),
            mock.patch.object(runner_mod, "AIBot", side_effect=_make_bot),
            self.assertLogs("aibot.bot.runner", level="WARNING"),
        ):
            rc = await runner_mod.run_bot(self.config, self.conn)

        self.assertEqual(rc, 0)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)
        self.assertEqual(signal_handlers, {})

    async def test_real_aibot_degraded_constructor_clears_intent_and_capabilities(self) -> None:
        normal = AIBot(self.config, self.conn, manifests=(), enable_message_content=True)
        degraded = AIBot(self.config, self.conn, manifests=(), enable_message_content=False)
        try:
            self.assertTrue(normal.intents.message_content)
            self.assertTrue(normal.intents.guild_messages)
            self.assertTrue(normal.intents.guild_reactions)
            self.assertTrue(normal.intents.emojis_and_stickers)
            self.assertFalse(normal.intents.dm_messages)
            self.assertFalse(normal._connection._chunk_guilds)
            self.assertIsNone(normal._connection.max_messages)
            self.assertIsNone(normal._connection._messages)
            self.assertEqual(normal.capabilities.intents, REQUIRED_INTENTS)
            self.assertTrue(normal.mention_chat.message_content_enabled)

            self.assertFalse(degraded.intents.message_content)
            self.assertTrue(degraded.intents.guild_messages)
            self.assertTrue(degraded.intents.guild_reactions)
            self.assertTrue(degraded.intents.emojis_and_stickers)
            self.assertFalse(degraded.intents.dm_messages)
            self.assertFalse(degraded._connection._chunk_guilds)
            self.assertIsNone(degraded._connection.max_messages)
            self.assertIsNone(degraded._connection._messages)
            self.assertEqual(degraded.capabilities.intents, BASE_INTENTS)
            self.assertFalse(degraded.mention_chat.message_content_enabled)
        finally:
            await normal.close()
            await degraded.close()

    async def test_bot_startup_does_not_create_default_chat_key(self) -> None:
        from cryptography.fernet import Fernet

        bot_dir = Path(self._tmp.name) / "bot-only"
        db_path = bot_dir / "bot.db"
        cfg = load_config(
            {
                "AIBOT_ENV": "test",
                "AIBOT_DB_PATH": str(db_path),
                "AIBOT_GUILD_ID": "7",
                "DISCORD_TOKEN": "fixture-token",
                "AIBOT_LOG_LEVEL": "WARNING",
            },
            require_bot=True,
        )
        default_key = bot_dir / "chat.key"
        self.assertEqual(cfg.chat_key_file, default_key)
        self.assertTrue(cfg.chat_key_file_is_default)

        conn = connect(db_path)
        try:
            migrate(conn)

            async def _immediate_exit(_bot: _FakeRunnerBot) -> None:
                return

            with mock.patch.object(
                runner_mod,
                "AIBot",
                side_effect=lambda c, cn, m, *, enable_message_content=True, enable_members=False, members_intent_status=None: _FakeRunnerBot(
                    c,
                    cn,
                    m,
                    enable_message_content=enable_message_content,
                    enable_members=enable_members,
                    members_intent_status=members_intent_status,
                    on_start=_immediate_exit,
                ),
            ):
                rc = await runner_mod.run_bot(cfg, conn)
            self.assertEqual(rc, 0)
            self.assertFalse(default_key.exists())

            real_bot = AIBot(cfg, conn, manifests=())
            try:
                self.assertFalse(default_key.exists())
            finally:
                await real_bot.close()

            # Without stored ciphertext, bot runtime chat settings load cleanly without a key file.
            runtime = load_runtime_chat_settings(conn, key_file=cfg.chat_key_file)
            self.assertFalse(runtime.enabled)
            self.assertIsNone(runtime.api_key)
            self.assertFalse(default_key.exists())

            # With stored ciphertext and no default key file, bot fails closed without creating one.
            temp_key = bot_dir / "temp-encrypt.key"
            temp_key.write_bytes(Fernet.generate_key())
            update_chat_settings(
                conn,
                ChatSettingsUpdate(
                    expected_revision=0,
                    enabled=True,
                    fallback_reply="zzz",
                    base_url="https://provider.example/v1",
                    model="test-model",
                    key_action=KeyAction.REPLACE,
                    api_key="stored-secret",
                ),
                key_file=temp_key,
                actor="test",
            )
            temp_key.unlink()
            self.assertFalse(default_key.exists())
            with self.assertLogs("aibot.core.chat_settings", level="WARNING"):
                with self.assertRaises(ChatKeyFileError) as cm:
                    load_runtime_chat_settings(conn, key_file=cfg.chat_key_file)
            self.assertEqual(cm.exception.category, "key_file_missing")
            self.assertFalse(default_key.exists())
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
