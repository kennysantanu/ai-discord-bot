"""Permanent direct-mention reply path, independent of feature reconciliation."""

from __future__ import annotations

from collections.abc import Callable
import re
import sqlite3
import time
from typing import Any

import discord

from aibot.core.channels import channel_allowed
from aibot.core.chat_prompt import assemble_prompt, resolve_profile
from aibot.core.chat_provider import ChatProviderError
from aibot.core.chat_settings import (
    capture_mention_snapshot,
    get_chat_settings_revision,
    load_runtime_chat_settings,
)
from aibot.core.config import Config
from aibot.core.db import read_transaction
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

    def _current_and_eligible(self, message: Any, expected_revision: int) -> bool:
        with read_transaction(self.conn):
            if not self.eligible(message):
                return False
            return get_chat_settings_revision(self.conn) == expected_revision

    async def handle(self, message: Any, bot_id: int) -> None:
        author = getattr(message, "author", None)
        if author is None or getattr(author, "bot", True) or getattr(message, "webhook_id", None):
            return
        content = getattr(message, "content", "")
        mention = re.compile(rf"<@!?{bot_id}>")
        if not isinstance(content, str) or not mention.search(content):
            return
        guild_id = getattr(getattr(message, "guild", None), "id", None)
        if guild_id != self.config.guild_id:
            return
        channel = getattr(message, "channel", None)
        channel_id = getattr(channel, "id", None)
        parent_id = getattr(channel, "parent_id", None)
        try:
            snapshot = capture_mention_snapshot(
                self.conn,
                guild_id=guild_id,
                channel_id=channel_id,
                parent_id=parent_id,
            )
        except Exception:
            logger.warning("chat settings unavailable", extra={"category": "settings_failed"})
            return
        if snapshot is None:
            return
        row = snapshot.settings
        text = mention.sub("", content).strip()
        if row.enabled and not text:
            return
        if not self.cooldowns.accept(author.id, message.channel.id):
            return

        reply = row.fallback_reply
        if row.enabled:
            profile = resolve_profile(
                row,
                snapshot.override,
                snapshot.card,
                is_thread=snapshot.is_thread,
            )
            if profile.unavailable:
                logger.warning(
                    "chat profile unavailable",
                    extra={"category": "profile_unavailable", "card_id": profile.card_id},
                )
            author_name = (
                getattr(author, "display_name", None)
                or getattr(author, "global_name", None)
                or getattr(author, "name", None)
            )
            try:
                assembled = assemble_prompt(
                    profile=profile,
                    user_text=text,
                    author_name=author_name,
                    context_tokens=row.context_tokens,
                )
                settings = load_runtime_chat_settings(self.conn, key_file=self.config.chat_key_file)
                if (
                    not settings.enabled
                    or settings.revision != row.revision
                    or not self._current_and_eligible(message, row.revision)
                ):
                    return
                logger.debug(
                    "chat prompt assembled",
                    extra={
                        "is_legacy": assembled.is_legacy,
                        "system_bytes": assembled.system_bytes,
                        "user_bytes": assembled.user_bytes,
                        "total_bytes": assembled.total_bytes,
                        "estimated_tokens": assembled.estimated_tokens,
                        "trimmed_fields": list(assembled.trimmed_fields),
                        "omitted_fields": list(assembled.omitted_fields),
                        "admitted_examples": assembled.admitted_examples,
                        "skipped_examples": assembled.skipped_examples,
                        "user_truncated": assembled.user_truncated,
                    },
                )
                reply = await self.provider.complete(
                    settings.base_url,
                    settings.model,
                    settings.api_key,
                    list(assembled.messages),
                )
            except ChatProviderError as exc:
                logger.warning("chat request failed", extra={"category": exc.category})
                reply = FAILURE_REPLY
            except Exception:
                logger.warning("chat request failed", extra={"category": "request_failed"})
                reply = FAILURE_REPLY

        try:
            if not self._current_and_eligible(message, row.revision):
                return
            await message.reply(
                reply[:2000], allowed_mentions=discord.AllowedMentions.none(), mention_author=False,
            )
        except Exception:
            logger.warning("chat reply failed", extra={"category": "reply_failed"})
