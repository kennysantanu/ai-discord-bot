"""Tests for single-guild interaction guard in aibot.bot.client."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest

from aibot.bot.client import AIBot, check_guild_interaction
from aibot.core.config import Config
from aibot.core.db import transaction
from aibot.core.logging import configure_logging
from aibot.core.migrate import migrate


class _FakeResponse:
    def __init__(self, *, done: bool = False, fail: bool = False) -> None:
        self._done = done
        self._fail = fail
        self.calls: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return self._done

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.calls.append((content, ephemeral))
        if self._fail:
            raise RuntimeError("response send failed")
        self._done = True


class _FakeFollowup:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        self.calls.append((content, ephemeral))


_UNSET = object()


def _make_interaction(
    guild_id: int | None,
    *,
    guild: object = _UNSET,
    response_done: bool = False,
    response_fail: bool = False,
    payload_secret: str = "SUPER_SECRET_USER_PAYLOAD",
) -> SimpleNamespace:
    resolved_guild = (
        (None if guild_id is None else SimpleNamespace(id=guild_id))
        if guild is _UNSET
        else guild
    )
    return SimpleNamespace(
        guild=resolved_guild,
        guild_id=guild_id,
        data={"options": [{"name": "player", "value": payload_secret}]},
        response=_FakeResponse(done=response_done, fail=response_fail),
        followup=_FakeFollowup(),
    )


class TestGuildGuard(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        root = logging.getLogger()
        self._orig_handlers = list(root.handlers)
        self._orig_level = root.level
        self._log_buf = io.StringIO()
        configure_logging("WARNING", stream=self._log_buf)

    def tearDown(self) -> None:
        root = logging.getLogger()
        root.handlers.clear()
        for handler in self._orig_handlers:
            root.addHandler(handler)
        root.setLevel(self._orig_level)

    async def test_dm_rejected_with_ephemeral_reply_and_no_payload_logged(self) -> None:
        buf = self._log_buf
        interaction = _make_interaction(None, payload_secret="dm-secret-payload")

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertFalse(allowed)
        self.assertEqual(len(interaction.response.calls), 1)
        message, ephemeral = interaction.response.calls[0]
        self.assertTrue(ephemeral)
        self.assertTrue(message)

        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["reason"], "dm")
        self.assertIsNone(record["guild_id"])
        self.assertNotIn("dm-secret-payload", lines[0])

    async def test_foreign_guild_rejected_with_ephemeral_reply_and_no_payload_logged(
        self,
    ) -> None:
        buf = self._log_buf
        interaction = _make_interaction(999999, payload_secret="foreign-secret-payload")

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertFalse(allowed)
        self.assertEqual(len(interaction.response.calls), 1)
        message, ephemeral = interaction.response.calls[0]
        self.assertTrue(ephemeral)
        self.assertTrue(message)

        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["reason"], "foreign_guild")
        self.assertEqual(record["guild_id"], 999999)
        self.assertNotIn("foreign-secret-payload", lines[0])

    async def test_configured_guild_allowed_without_reply(self) -> None:
        buf = self._log_buf
        interaction = _make_interaction(123456)

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertTrue(allowed)
        self.assertEqual(interaction.response.calls, [])
        self.assertEqual(interaction.followup.calls, [])
        self.assertEqual(buf.getvalue(), "")

    async def test_rejection_uses_followup_when_response_already_done(self) -> None:
        interaction = _make_interaction(999999, response_done=True)

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertFalse(allowed)
        self.assertEqual(interaction.response.calls, [])
        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertTrue(interaction.followup.calls[0][1])

    async def test_rejection_returns_false_even_if_reply_raises(self) -> None:
        interaction = _make_interaction(None, response_fail=True)

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertFalse(allowed)
        self.assertEqual(len(interaction.response.calls), 1)

    async def test_aibot_interaction_check_enforces_config_guild(self) -> None:
        conn = sqlite3.connect(":memory:", isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            migrate(conn)
            with transaction(conn):
                conn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('424242', '555000', '2026-12-06T00:00:00+00:00', 'panel')"
                )

            bot = object.__new__(AIBot)
            bot.config = Config(
                env="test",
                db_path=Path(":memory:"),
                guild_id=424242,
                discord_token=None,
                log_level="INFO",
            )
            bot.conn = conn

            dm_interaction = _make_interaction(None)
            foreign_interaction = _make_interaction(111111)
            ok_interaction = _make_interaction(424242)
            ok_interaction.channel_id = 555000
            ok_interaction.channel = SimpleNamespace(id=555000)

            self.assertFalse(await bot.interaction_check(dm_interaction))
            self.assertFalse(await bot.interaction_check(foreign_interaction))
            self.assertTrue(await bot.interaction_check(ok_interaction))
            self.assertEqual(len(dm_interaction.response.calls), 1)
            self.assertEqual(len(foreign_interaction.response.calls), 1)
            self.assertEqual(ok_interaction.response.calls, [])
        finally:
            conn.close()

    async def test_uncached_guild_with_matching_guild_id_allowed(self) -> None:
        interaction = _make_interaction(123456, guild=None)

        allowed = await check_guild_interaction(interaction, allowed_guild_id=123456)

        self.assertTrue(allowed)
        self.assertEqual(interaction.response.calls, [])
        self.assertEqual(interaction.followup.calls, [])
        self.assertEqual(self._log_buf.getvalue(), "")

    async def test_guild_object_ignored_when_guild_id_missing_or_foreign(self) -> None:
        dm_like = _make_interaction(None, guild=SimpleNamespace(id=123456))
        foreign = _make_interaction(999999, guild=SimpleNamespace(id=123456))

        self.assertFalse(await check_guild_interaction(dm_like, allowed_guild_id=123456))
        self.assertFalse(await check_guild_interaction(foreign, allowed_guild_id=123456))
        self.assertEqual(len(dm_like.response.calls), 1)
        self.assertEqual(len(foreign.response.calls), 1)

    async def test_reaction_roles_enable_passes_with_real_bot_and_panel_capabilities(self) -> None:
        try:
            import discord  # noqa: F401
            from aibot.panel.app import panel_capabilities
        except ModuleNotFoundError:
            self.skipTest("bot or panel dependencies are not installed")

        from aibot.core.registry import (
            BASE_INTENTS,
            MANIFESTS,
            REQUIRED_INTENTS,
            seed_features,
            validate_toggle,
        )

        conn = sqlite3.connect(":memory:", isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            migrate(conn)
            seed_features(conn, MANIFESTS)

            panel_caps = panel_capabilities(MANIFESTS)
            self.assertEqual(panel_caps.intents, REQUIRED_INTENTS)
            self.assertTrue(BASE_INTENTS.issubset(panel_caps.intents))
            validate_toggle(conn, "reaction_roles", True, panel_caps, manifests=MANIFESTS)

            cfg = Config(
                env="test",
                db_path=Path(":memory:"),
                guild_id=424242,
                discord_token=None,
                log_level="INFO",
            )
            bot_default = AIBot(cfg, conn, MANIFESTS, enable_message_content=True, enable_members=False)
            bot_minimal = AIBot(cfg, conn, MANIFESTS, enable_message_content=False, enable_members=False)
            try:
                for bot, expect_mc in ((bot_default, True), (bot_minimal, False)):
                    self.assertTrue(bot.intents.guilds)
                    self.assertTrue(bot.intents.guild_messages)
                    self.assertTrue(bot.intents.guild_reactions)
                    self.assertTrue(bot.intents.emojis_and_stickers)
                    self.assertFalse(bot.intents.dm_messages)
                    self.assertEqual(bot.intents.message_content, expect_mc)
                    self.assertFalse(bot.intents.members)
                    self.assertFalse(bot._connection._chunk_guilds)
                    expected_intents = BASE_INTENTS | ({"message_content"} if expect_mc else set())
                    self.assertEqual(bot.capabilities.intents, expected_intents)
                    validate_toggle(conn, "reaction_roles", True, bot.capabilities, manifests=MANIFESTS)
            finally:
                await bot_default.close()
                await bot_minimal.close()
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
