"""Chat Discord cog owning the message listener and active turn cleanup."""

from __future__ import annotations

import asyncio
from typing import Any

from discord.ext import commands

from aibot.bot.chat import MentionChat


class ChatCog(commands.Cog):
    """Discord message listener for the Chat feature."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.mention_chat = MentionChat(
            bot.config,
            bot.conn,
            bot.chat_provider,
            message_content_enabled=bot.message_content_enabled,
            search_client=bot.searxng_client,
        )
        self._unloading = False
        self._active_tasks: set[asyncio.Task[Any]] = set()

    @commands.Cog.listener()
    async def on_message(self, message: Any) -> None:
        if self._unloading:
            return
        user = self.bot.user
        if user is None:
            return
        task = asyncio.current_task()
        if task is not None:
            self._active_tasks.add(task)
        try:
            await self.mention_chat.handle(message, user.id)
        finally:
            if task is not None:
                self._active_tasks.discard(task)

    async def cog_unload(self) -> None:
        self._unloading = True
        current = asyncio.current_task()
        tasks = tuple(task for task in self._active_tasks if task is not current)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ChatCog(bot))
