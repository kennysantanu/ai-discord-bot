"""Mention behavior using disposable SQLite and fake Discord messages only."""

import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

try:
    from aibot.bot.chat import FAILURE_REPLY, MentionChat, MentionCooldowns
    from aibot.bot.client import AIBot
    from aibot.core.chat_provider import ChatMessage, ChatProviderError, SYSTEM_INSTRUCTION

    HAS_CHAT_DEPS = True
except ModuleNotFoundError:
    HAS_CHAT_DEPS = False
from aibot.core.character_cards import import_character_card
from aibot.core.chat_prompt import aggregate_content_bytes, estimate_tokens
from aibot.core.chat_provider import ChatProvider, MAX_MESSAGE_BYTES
from aibot.core.chat_settings import (
    ChannelOverrideChange,
    ChatProfilesUpdate,
    HAS_CRYPTOGRAPHY,
    ChatSettingsUpdate,
    KeyAction,
    update_chat_profiles,
    update_chat_settings,
)
from aibot.core.config import Config
from aibot.core.db import connect, transaction
from aibot.core.migrate import migrate


def message(content="<@99> hello", *, user=1, channel=10, parent=None, guild=7, bot=False, display_name=None):
    author = SimpleNamespace(id=user, bot=bot)
    if display_name is not None:
        author.display_name = display_name
    return SimpleNamespace(
        content=content, guild=SimpleNamespace(id=guild) if guild else None,
        channel=SimpleNamespace(id=channel, parent_id=parent),
        author=author, webhook_id=None,
        attachments=["IGNORED_ATTACHMENT"], reference="IGNORED_HISTORY",
        reply=AsyncMock(),
    )


@unittest.skipUnless(HAS_CHAT_DEPS, "chat listener dependencies are not installed")
class TestMentionChat(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config("test", Path(self.tmp.name) / "test.db", 7, None, "WARNING")
        self.conn = connect(self.config.db_path)
        migrate(self.conn)
        self.conn.execute("INSERT INTO channel_allowlist VALUES ('7', '10', 'now', 'test')")
        self.provider = SimpleNamespace(complete=AsyncMock(return_value="model reply"))
        self.now = 100.0
        self.cooldowns = MentionCooldowns(clock=lambda: self.now)
        self.chat = MentionChat(self.config, self.conn, self.provider, cooldowns=self.cooldowns)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def enable(self, *, fallback="zzz"):
        return update_chat_settings(self.conn, ChatSettingsUpdate(
            expected_revision=self.conn.execute("SELECT revision FROM chat_settings").fetchone()[0],
            enabled=True, fallback_reply=fallback, base_url="https://provider.example/v1", model="test",
        ), key_file=None, actor="test")

    def assert_reply(self, msg, content):
        msg.reply.assert_awaited_once()
        args, kwargs = msg.reply.call_args
        self.assertEqual(args, (content,))
        self.assertFalse(kwargs["mention_author"])
        self.assertEqual(kwargs["allowed_mentions"].to_dict(), {"parse": []})

    async def test_off_bare_mention_no_secret_no_upstream_and_no_pings(self):
        self.conn.execute("UPDATE chat_settings SET fallback_reply='@everyone <@1>'")
        msg = message("<@!99>")
        await self.chat.handle(msg, 99)
        self.assert_reply(msg, "@everyone <@1>")
        self.provider.complete.assert_not_awaited()

    async def test_gate_guild_human_literal_mentions_channel_and_thread(self):
        for msg in [message(guild=None), message(guild=8), message(bot=True),
                    message(channel=11), message("hello"), message("<@&99> hello"),
                    message("<@999> hello"), message("")]:
            msg.mentions = [SimpleNamespace(id=99)]  # Reply ping alone is insufficient.
            await self.chat.handle(msg, 99)
            msg.reply.assert_not_awaited()
        webhook = message()
        webhook.webhook_id = 42
        await self.chat.handle(webhook, 99)
        webhook.reply.assert_not_awaited()
        thread = message(channel=11, parent=10)
        await self.chat.handle(thread, 99)
        self.assert_reply(thread, "zzz")
        self.provider.complete.assert_not_awaited()

    async def test_enabled_current_text_only_and_reply_limit(self):
        self.enable()
        self.provider.complete.return_value = "@everyone " + "x" * 2200
        msg = message("<@99> current <@!99> text")
        await self.chat.handle(msg, 99)
        self.provider.complete.assert_awaited_once_with(
            "https://provider.example/v1",
            "test",
            None,
            [
                ChatMessage("system", SYSTEM_INSTRUCTION),
                ChatMessage("user", "current  text"),
            ],
        )
        self.assert_reply(msg, ("@everyone " + "x" * 2200)[:2000])

    async def test_enabled_bare_mention_silent_and_input_bound(self):
        self.enable()
        bare = message("<@99>  ")
        await self.chat.handle(bare, 99)
        bare.reply.assert_not_awaited()
        self.provider.complete.assert_not_awaited()
        for char, count in (("a", 4000), ("a", 5000), ("😀", 4000), ("😀", 4005)):
            with self.subTest(char=char, count=count):
                self.provider.complete.reset_mock()
                self.now += 10
                msg = message("<@99> " + char * count)
                await self.chat.handle(msg, 99)
                self.assertEqual(self.provider.complete.await_count, 1)
                self.assertEqual(
                    self.provider.complete.call_args.args[-1],
                    [
                        ChatMessage("system", SYSTEM_INSTRUCTION),
                        ChatMessage("user", char * 4000),
                    ],
                )

    async def test_error_generic_bounded_and_no_mentions(self):
        self.enable()
        self.provider.complete.side_effect = RuntimeError("PRIVATE_PROVIDER_BODY sk-test")
        msg = message()
        with self.assertLogs("aibot.bot.chat", level="WARNING") as logs:
            await self.chat.handle(msg, 99)
        self.assertNotIn("PRIVATE_PROVIDER_BODY", "".join(logs.output))
        self.assertNotIn("sk-test", "".join(logs.output))
        self.assert_reply(msg, FAILURE_REPLY)

    async def test_provider_diagnostics_keep_fixed_category_and_generic_reply(self):
        self.enable()
        for category, expected in (("destination_rejected", "destination_rejected"),
                                   ("deadline", "deadline"),
                                   ("upstream_status", "upstream_status"),
                                   ("local_credentials_rejected", "local_credentials_rejected"),
                                   ("invalid_request", "invalid_request"),
                                   ("PRIVATE_DIAGNOSTIC", "transport_error")):
            with self.subTest(category=category):
                self.now += 10
                self.provider.complete.side_effect = ChatProviderError(category)
                msg = message("<@99> PRIVATE_PROMPT")
                with self.assertLogs("aibot.bot.chat", level="WARNING") as logs:
                    await self.chat.handle(msg, 99)
                self.assert_reply(msg, FAILURE_REPLY)
                self.assertEqual([record.category for record in logs.records], [expected])
                for record in logs.records:
                    self.assertIsNone(record.exc_info)
                self.assertNotIn("PRIVATE_", repr([record.__dict__ for record in logs.records]))

    async def test_revision_change_including_fallback_suppresses_inflight(self):
        self.enable()
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(*_):
            entered.set()
            await release.wait()
            return "obsolete"
        self.provider.complete.side_effect = delayed
        msg = message()
        task = asyncio.create_task(self.chat.handle(msg, 99))
        await entered.wait()
        self.enable(fallback="new fallback")
        release.set()
        await task
        msg.reply.assert_not_awaited()

    async def test_channel_change_suppresses_inflight_and_error_reply(self):
        self.enable()
        async def removed(*_):
            self.conn.execute("DELETE FROM channel_allowlist")
            raise RuntimeError("private")
        self.provider.complete.side_effect = removed
        msg = message(channel=11, parent=10)
        await self.chat.handle(msg, 99)
        msg.reply.assert_not_awaited()

    async def test_settings_changed_between_reads_never_sends_new_request(self):
        from aibot.core.chat_settings import load_runtime_chat_settings
        self.enable()
        for disabled in (False, True):
            self.now += 10
            def changed(conn, *, key_file):
                conn.execute("UPDATE chat_settings SET revision=revision+1, enabled=?", (not disabled,))
                return load_runtime_chat_settings(conn, key_file=key_file)
            msg = message()
            with patch("aibot.bot.chat.load_runtime_chat_settings", side_effect=changed):
                await self.chat.handle(msg, 99)
            self.provider.complete.assert_not_awaited()
            msg.reply.assert_not_awaited()

    async def test_cooldowns_and_capacity_drop_silently_in_both_modes(self):
        for enabled in (False, True):
            if enabled:
                self.enable()
            self.provider.complete.reset_mock()
            self.chat.cooldowns = MentionCooldowns(clock=lambda: self.now, capacity=4)
            first = message()
            await self.chat.handle(first, 99)
            self.assert_reply(first, "model reply" if enabled else "zzz")
            same_user = message(channel=11, parent=10)
            same_channel = message(user=2)
            for dropped in (same_user, same_channel):
                await self.chat.handle(dropped, 99)
                dropped.reply.assert_not_awaited()
            self.now += 3
            second = message(user=2)
            await self.chat.handle(second, 99)
            self.assert_reply(second, "model reply" if enabled else "zzz")
            capacity = message(user=3, channel=11, parent=10)
            await self.chat.handle(capacity, 99)
            capacity.reply.assert_not_awaited()
            self.assertEqual(self.provider.complete.await_count, 2 if enabled else 0)
            self.now += 10
            recovered = message(user=1)
            await self.chat.handle(recovered, 99)
            self.assert_reply(recovered, "model reply" if enabled else "zzz")

    async def test_off_output_defensive_limit_and_fresh_settings(self):
        self.conn.execute("UPDATE chat_settings SET fallback_reply=?", ("x" * 2200,))
        msg = message()
        await self.chat.handle(msg, 99)
        self.assert_reply(msg, "x" * 2000)
        self.now += 10
        self.conn.execute("UPDATE chat_settings SET fallback_reply='fresh', revision=revision+1")
        fresh = message()
        await self.chat.handle(fresh, 99)
        self.assert_reply(fresh, "fresh")

    @unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is not installed")
    async def test_unreadable_key_and_tampered_origin_fail_closed(self):
        from cryptography.fernet import Fernet
        path = Path(self.tmp.name) / "key"
        path.write_bytes(Fernet.generate_key())
        self.config = replace(self.config, chat_key_file=path)
        self.chat.config = self.config
        update_chat_settings(self.conn, ChatSettingsUpdate(
            0, True, "zzz", "https://provider.example/v1", "test", KeyAction.REPLACE, "fixture-key",
        ), key_file=path, actor="test")
        self.conn.execute("UPDATE chat_settings SET base_url='https://different.example/v1'")
        msg = message()
        await self.chat.handle(msg, 99)
        self.assert_reply(msg, FAILURE_REPLY)
        self.provider.complete.assert_not_awaited()
        self.now += 10
        self.conn.execute("UPDATE chat_settings SET enabled=0, revision=revision+1")
        path.unlink()
        off = message()
        await self.chat.handle(off, 99)
        self.assert_reply(off, "zzz")

    async def test_aibot_permanent_listener_intents_and_cleanup(self):
        bot = AIBot(self.config, self.conn, manifests=())
        try:
            self.assertTrue(bot.intents.guild_messages)
            self.assertFalse(bot.intents.message_content)
            self.assertFalse(bot.intents.dm_messages)
            self.assertEqual(bot.allowed_mentions.to_dict(), {"parse": []})
            bot._connection.user = SimpleNamespace(id=99)
            msg = message("<@99>")
            await bot.on_message(msg)
            self.assert_reply(msg, "zzz")
        finally:
            await bot.close()

    def _import_card(self, name: str, **data_overrides):
        import json

        data = {
            "name": name,
            "description": f"Description for {name} talking to {{{{user}}}}.",
            "personality": f"Personality of {name}.",
            "scenario": f"Scenario for {name}.",
            "first_mes": "Hello.",
            "mes_example": "<START>\n{{user}}: Hi\n{{char}}: Greetings.",
            "system_prompt": f"Guidance for {name}.",
            "post_history_instructions": f"Reply as {name}.",
        }
        data.update(data_overrides)
        payload = json.dumps(
            {"spec": "chara_card_v2", "spec_version": "2.0", "data": data},
            ensure_ascii=False,
        ).encode("utf-8")
        return import_character_card(self.conn, payload, actor="test").card_id

    async def test_profile_selection_global_channel_override_builtin_and_thread_inheritance(self):
        self.enable()
        card_a = self._import_card("Alpha Guide")
        card_b = self._import_card("Beta Scribe")

        # Global default = card_a, channel 10 inherits.
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(expected_revision=rev, default_character_id=card_a, context_tokens=4096),
            actor="test",
        )
        msg_global = message("<@99> hello there", display_name="  Ali\nce\u2028  ")
        await self.chat.handle(msg_global, 99)
        sent = self.provider.complete.call_args.args[-1]
        self.assertEqual(len(sent), 2)
        self.assertIn("Assistant: Alpha Guide", sent[0].content)
        self.assertIn("Description for Alpha Guide talking to Alice.", sent[0].content)
        self.assertEqual(sent[1], ChatMessage("user", "hello there"))
        self.assert_reply(msg_global, "model reply")

        # Thread under channel 10 inherits global card_a while channel 10 has no override.
        self.now += 10
        self.provider.complete.reset_mock()
        thread_global = message("<@99> thread hi", channel=11, parent=10, display_name="Bob")
        await self.chat.handle(thread_global, 99)
        self.assertIn("Assistant: Alpha Guide", self.provider.complete.call_args.args[-1][0].content)

        # Denied channel 99 is still ignored even when global default card is set.
        self.now += 10
        self.provider.complete.reset_mock()
        denied = message("<@99> denied", channel=99)
        await self.chat.handle(denied, 99)
        self.provider.complete.assert_not_awaited()
        denied.reply.assert_not_awaited()

        # Channel 10 override -> card_b; both channel 10 and thread 11 use card_b.
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev,
                default_character_id=card_a,
                context_tokens=4096,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="10", inherit=False, character_id=card_b),
                ),
            ),
            actor="test",
        )
        for target in (message("<@99> ch override"), message("<@99> thread override", channel=11, parent=10)):
            self.now += 10
            self.provider.complete.reset_mock()
            await self.chat.handle(target, 99)
            sys_prompt = self.provider.complete.call_args.args[-1][0].content
            self.assertIn("Assistant: Beta Scribe", sys_prompt)
            self.assertNotIn("Alpha Guide", sys_prompt)

        # Channel 10 override -> explicit Built-in assistant over global card_a.
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(
                expected_revision=rev,
                default_character_id=card_a,
                context_tokens=4096,
                channel_overrides=(
                    ChannelOverrideChange(guild_id="7", channel_id="10", inherit=False, character_id=None),
                ),
            ),
            actor="test",
        )
        for target in (message("<@99> builtin ch"), message("<@99> builtin thread", channel=11, parent=10)):
            self.now += 10
            self.provider.complete.reset_mock()
            await self.chat.handle(target, 99)
            sent = self.provider.complete.call_args.args[-1]
            self.assertEqual(sent[0], ChatMessage("system", SYSTEM_INSTRUCTION))
            self.assertNotIn("Alpha Guide", sent[0].content)

    async def test_missing_and_corrupt_card_fall_back_to_builtin_and_log_profile_unavailable(self):
        self.enable()
        card_id = self._import_card("Secret Persona", description="SECRET_CARD_CONTENT")
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(expected_revision=rev, default_character_id=card_id, context_tokens=4096),
            actor="test",
        )

        # Case 1: Corrupt definition_json on stored card row.
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE character_cards SET definition_json = '{broken' WHERE id = ?",
                (card_id,),
            )
        msg1 = message("<@99> hello")
        with self.assertLogs("aibot.bot.chat", level="WARNING") as logs1:
            await self.chat.handle(msg1, 99)
        self.assertEqual([r.category for r in logs1.records], ["profile_unavailable"])
        self.assertNotIn("SECRET_CARD_CONTENT", "".join(logs1.output))
        sent1 = self.provider.complete.call_args.args[-1]
        self.assertEqual(sent1, [ChatMessage("system", SYSTEM_INSTRUCTION), ChatMessage("user", "hello")])
        self.assert_reply(msg1, "model reply")

        # Case 2: Missing card row (simulate dangling FK reference from external write).
        self.now += 10
        self.provider.complete.reset_mock()
        self.conn.execute("PRAGMA foreign_keys=OFF")
        try:
            with transaction(self.conn):
                self.conn.execute("UPDATE chat_settings SET default_character_id = 99999 WHERE id = 1")
        finally:
            self.conn.execute("PRAGMA foreign_keys=ON")
        msg2 = message("<@99> hello again")
        with self.assertLogs("aibot.bot.chat", level="WARNING") as logs2:
            await self.chat.handle(msg2, 99)
        self.assertEqual([r.category for r in logs2.records], ["profile_unavailable"])
        sent2 = self.provider.complete.call_args.args[-1]
        self.assertEqual(sent2, [ChatMessage("system", SYSTEM_INSTRUCTION), ChatMessage("user", "hello again")])
        self.assert_reply(msg2, "model reply")

    async def test_selection_change_during_inference_from_separate_connection_suppresses_reply(self):
        self.enable()
        card_a = self._import_card("First Card")
        card_b = self._import_card("Second Card")
        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
        update_chat_profiles(
            self.conn,
            ChatProfilesUpdate(expected_revision=rev, default_character_id=card_a, context_tokens=4096),
            actor="test",
        )

        panel_conn = connect(self.config.db_path)
        try:
            for change_kind in ("global_default", "channel_override"):
                with self.subTest(change_kind=change_kind):
                    self.now += 10
                    entered, release = asyncio.Event(), asyncio.Event()

                    async def delayed(*_):
                        entered.set()
                        await release.wait()
                        return "stale reply"

                    self.provider.complete.side_effect = delayed
                    msg = message("<@99> question")
                    task = asyncio.create_task(self.chat.handle(msg, 99))
                    await entered.wait()

                    cur_rev = panel_conn.execute(
                        "SELECT revision FROM chat_settings WHERE id = 1"
                    ).fetchone()[0]
                    if change_kind == "global_default":
                        update_chat_profiles(
                            panel_conn,
                            ChatProfilesUpdate(
                                expected_revision=cur_rev,
                                default_character_id=card_b,
                                context_tokens=4096,
                            ),
                            actor="panel",
                        )
                    else:
                        update_chat_profiles(
                            panel_conn,
                            ChatProfilesUpdate(
                                expected_revision=cur_rev,
                                default_character_id=card_b,
                                context_tokens=4096,
                                channel_overrides=(
                                    ChannelOverrideChange(
                                        guild_id="7",
                                        channel_id="10",
                                        inherit=False,
                                        character_id=None,
                                    ),
                                ),
                            ),
                            actor="panel",
                        )

                    release.set()
                    await task
                    msg.reply.assert_not_awaited()
        finally:
            panel_conn.close()

    async def test_large_card_over_24_kib_with_fake_upstream_at_min_default_max_context(self):
        import json

        self.enable()
        huge_card = self._import_card(
            "Colossus",
            system_prompt="G" * 10000,
            description="D" * 10000,
            personality="P" * 10000,
            scenario="S" * 10000,
            post_history_instructions="R" * 8000,
            mes_example="<START>\n{{user}}: Ping\n{{char}}: " + ("E" * 4000),
        )
        calls = []

        class _FakeResponse:
            status = 200
            headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            @property
            def content(self):
                return self

            async def iter_chunked(self, _):
                yield json.dumps({"choices": [{"message": {"content": "bounded ok"}}]}).encode()

        def fake_post(_session, url, **kwargs):
            calls.append((url, kwargs))
            return _FakeResponse()

        provider = ChatProvider(self.config)
        chat = MentionChat(self.config, self.conn, provider, cooldowns=self.cooldowns)
        try:
            with patch("aibot.core.chat_provider.aiohttp.ClientSession.post", fake_post):
                for ctx in (2048, 4096, 32768):
                    with self.subTest(context_tokens=ctx):
                        self.now += 10
                        calls.clear()
                        rev = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()[0]
                        update_chat_profiles(
                            self.conn,
                            ChatProfilesUpdate(
                                expected_revision=rev,
                                default_character_id=huge_card,
                                context_tokens=ctx,
                            ),
                            actor="test",
                        )
                        msg = message("<@99> Tell me about the archive.")
                        await chat.handle(msg, 99)
                        self.assertEqual(len(calls), 1)
                        payload_msgs = calls[0][1]["json"]["messages"]
                        self.assertEqual(len(payload_msgs), 2)
                        self.assertEqual([m["role"] for m in payload_msgs], ["system", "user"])
                        self.assertEqual([set(m.keys()) for m in payload_msgs], [{"role", "content"}, {"role", "content"}])
                        typed = [ChatMessage(m["role"], m["content"]) for m in payload_msgs]
                        self.assertLessEqual(aggregate_content_bytes(typed), MAX_MESSAGE_BYTES)
                        self.assertLessEqual(estimate_tokens(typed), ctx - 1024)
                        self.assert_reply(msg, "bounded ok")
        finally:
            await provider.close()


if __name__ == "__main__":
    unittest.main()
