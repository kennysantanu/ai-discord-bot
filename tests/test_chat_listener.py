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
from aibot.core.chat_settings import (
    HAS_CRYPTOGRAPHY, ChatSettingsUpdate, KeyAction, update_chat_settings,
)
from aibot.core.config import Config
from aibot.core.db import connect
from aibot.core.migrate import migrate


def message(content="<@99> hello", *, user=1, channel=10, parent=None, guild=7, bot=False):
    return SimpleNamespace(
        content=content, guild=SimpleNamespace(id=guild) if guild else None,
        channel=SimpleNamespace(id=channel, parent_id=parent),
        author=SimpleNamespace(id=user, bot=bot), webhook_id=None,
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


if __name__ == "__main__":
    unittest.main()
