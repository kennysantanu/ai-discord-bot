"""Permanent direct-mention reply path, independent of feature reconciliation."""

from __future__ import annotations

from collections.abc import Callable
import re
import sqlite3
import time
from typing import Any

import discord

from aibot.core.channels import channel_allowed
from aibot.core.chat_provider import ChatProviderError, build_mention_messages
from aibot.core.chat_settings import (
    get_chat_settings_revision,
    load_chat_settings_row,
    load_runtime_chat_settings,
)
from aibot.core.config import Config
from aibot.core.logging import get_logger

logger = get_logger(__name__)
FAILURE_REPLY = "Chat is temporarily unavailable."


class MentionCooldowns:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic, capacity: int = 4096):
        self.clock = clock
        self.capacity = capacity
        self.expires: dict[tuple[str, int], float] = {}

    def accept(self, user_id: int, channel_id: int) -> bool:
        now = self.clock()
        self.expires = {key: end for key, end in self.expires.items() if end > now}
        user = ("user", user_id)
        channel = ("channel", channel_id)
        if user in self.expires or channel in self.expires:
            return False
        if len(self.expires) + 2 > self.capacity:
            return False
        self.expires[user] = now + 10
        self.expires[channel] = now + 3
        return True


class MentionChat:
    def __init__(self, config: Config, conn: sqlite3.Connection, provider: Any,
                 *, cooldowns: MentionCooldowns | None = None):
        self.config = config
        self.conn = conn
        self.provider = provider
        self.cooldowns = cooldowns if cooldowns is not None else MentionCooldowns()

    def eligible(self, message: Any) -> bool:
        guild_id = getattr(getattr(message, "guild", None), "id", None)
        channel = getattr(message, "channel", None)
        return guild_id == self.config.guild_id and channel_allowed(
            self.conn, guild_id=guild_id, channel_id=getattr(channel, "id", None),
            parent_id=getattr(channel, "parent_id", None),
        )

    async def handle(self, message: Any, bot_id: int) -> None:
        author = getattr(message, "author", None)
        if author is None or getattr(author, "bot", True) or getattr(message, "webhook_id", None):
            return
        content = getattr(message, "content", "")
        mention = re.compile(rf"<@!?{bot_id}>")
        if not isinstance(content, str) or not mention.search(content):
            return
        try:
            if not self.eligible(message):
                return
            row = load_chat_settings_row(self.conn)
        except Exception:
            logger.warning("chat settings unavailable", extra={"category": "settings_failed"})
            return
        text = mention.sub("", content).strip()
        if row.enabled and not text:
            return
        if not self.cooldowns.accept(author.id, message.channel.id):
            return

        reply = row.fallback_reply
        if row.enabled:
            try:
                settings = load_runtime_chat_settings(self.conn, key_file=self.config.chat_key_file)
                if not settings.enabled or settings.revision != row.revision or not self.eligible(message):
                    return
                reply = await self.provider.complete(
                    settings.base_url,
                    settings.model,
                    settings.api_key,
                    build_mention_messages(text),
                )
            except ChatProviderError as exc:
                logger.warning("chat request failed", extra={"category": exc.category})
                reply = FAILURE_REPLY
            except Exception:
                logger.warning("chat request failed", extra={"category": "request_failed"})
                reply = FAILURE_REPLY

        try:
            if get_chat_settings_revision(self.conn) != row.revision or not self.eligible(message):
                return
            await message.reply(
                reply[:2000], allowed_mentions=discord.AllowedMentions.none(), mention_author=False,
            )
        except Exception:
            logger.warning("chat reply failed", extra={"category": "reply_failed"})
