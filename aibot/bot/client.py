"""Discord bot client and single-guild interaction guard."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from datetime import datetime, timezone
import sqlite3
from typing import Any

from aibot.core.config import Config, ConfigError
from aibot.core.logging import get_logger
from aibot.core.migrate import migrate
from aibot.core.registry import (
    MANIFESTS,
    REQUIRED_INTENTS,
    Capabilities,
    FeatureManifest,
    seed_features,
    validate_registry,
)

try:
    import discord
    from discord import app_commands
    from discord.ext import commands
except ModuleNotFoundError:  # pragma: no cover - host tests may run without discord.py
    discord = None  # type: ignore[assignment]
    app_commands = None  # type: ignore[assignment]
    commands = None  # type: ignore[assignment]

logger = get_logger(__name__)


def _never_prefix(_bot: Any, _message: Any) -> list[str]:
    return []


async def _send_ephemeral_rejection(interaction: Any, message: str) -> None:
    response = getattr(interaction, "response", None)
    try:
        if response is not None and not response.is_done():
            await response.send_message(message, ephemeral=True)
            return
        followup = getattr(interaction, "followup", None)
        if followup is not None:
            await followup.send(message, ephemeral=True)
    except Exception as exc:
        logger.warning(
            "failed to send rejection reply",
            extra={"error_type": type(exc).__name__},
        )


async def check_guild_interaction(interaction: Any, allowed_guild_id: int) -> bool:
    """Reject DMs and interactions from any guild other than ``allowed_guild_id``."""
    guild_id = getattr(interaction, "guild_id", None)
    if guild_id is None:
        logger.warning(
            "interaction rejected",
            extra={"reason": "dm", "guild_id": None},
        )
        await _send_ephemeral_rejection(
            interaction,
            "This bot is only available in its configured server.",
        )
        return False

    if guild_id != allowed_guild_id:
        logger.warning(
            "interaction rejected",
            extra={"reason": "foreign_guild", "guild_id": guild_id},
        )
        await _send_ephemeral_rejection(
            interaction,
            "This bot is not enabled in this server.",
        )
        return False

    return True


if commands is not None and app_commands is not None:

    class _AIBotCommandTree(app_commands.CommandTree):
        """Command tree that enforces the bot's single-guild interaction check."""

        async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
            return await self.client.interaction_check(interaction)

    _BotBase: type[Any] = commands.Bot
else:
    _AIBotCommandTree = None  # type: ignore[assignment,misc]
    _BotBase = object


class AIBot(_BotBase):
    """Guild-scoped Discord bot driven by the SQLite feature registry."""

    def __init__(
        self,
        config: Config,
        conn: sqlite3.Connection,
        manifests: Iterable[FeatureManifest] = MANIFESTS,
    ) -> None:
        if discord is None or commands is None or _AIBotCommandTree is None:
            raise RuntimeError("discord.py is required to instantiate AIBot")
        if config.guild_id is None:
            raise ConfigError("AIBOT_GUILD_ID is required to instantiate AIBot")

        intents = discord.Intents.none()
        for intent_name in REQUIRED_INTENTS:
            setattr(intents, intent_name, True)

        super().__init__(
            command_prefix=_never_prefix,
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
            tree_cls=_AIBotCommandTree,
            help_command=None,
        )

        self.config = config
        self.conn = conn
        self.manifests: tuple[FeatureManifest, ...] = tuple(manifests)
        self.manifest_by_key: dict[str, FeatureManifest] = {
            manifest.key: manifest for manifest in self.manifests
        }
        self.loaded_extensions: set[str] = set()
        self.started_at: str = datetime.now(timezone.utc).isoformat()
        self.setup_complete: asyncio.Event = asyncio.Event()

        from aibot.bot.reconcile import default_capabilities

        self.capabilities: Capabilities = default_capabilities(self.config, self.manifests)

    async def load_extension(self, name: str, *, package: str | None = None) -> None:
        await super().load_extension(name, package=package)
        self.loaded_extensions.add(name)

    async def unload_extension(self, name: str, *, package: str | None = None) -> None:
        await super().unload_extension(name, package=package)
        self.loaded_extensions.discard(name)

    async def sync_guild_commands(self) -> list[Any]:
        """Copy loaded global app commands to the configured guild and sync only that guild."""
        assert self.config.guild_id is not None
        guild = discord.Object(id=self.config.guild_id)
        self.tree.clear_commands(guild=guild)
        self.tree.copy_global_to(guild=guild)
        synced = await self.tree.sync(guild=guild)
        return list(synced)

    async def interaction_check(self, interaction: Any) -> bool:
        """Allow interactions only from ``self.config.guild_id``."""
        if self.config.guild_id is None:
            raise ConfigError("AIBOT_GUILD_ID is required for interaction_check")
        return await check_guild_interaction(interaction, self.config.guild_id)

    async def setup_hook(self) -> None:
        """Run migrations, seed features, and reconcile once before connecting to gateway."""
        from aibot.bot.reconcile import reconcile_once

        validate_registry(self.manifests)
        migrate(self.conn)
        seed_features(self.conn, self.manifests)
        await reconcile_once(self, self.conn, self.manifests, self.capabilities)
        self.setup_complete.set()
