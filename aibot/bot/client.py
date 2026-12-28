"""Discord bot client and single-guild interaction guard."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from datetime import datetime, timezone
import sqlite3
from typing import Any

from aibot import __version__
from aibot.core.channels import channel_allowed
from aibot.core.config import Config, ConfigError
from aibot.core.logging import get_logger
from aibot.core.migrate import migrate
from aibot.core.reaction_roles import record_members_intent_status
from aibot.core.registry import (
    BASE_INTENTS,
    MANIFESTS,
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

GLOBAL_PURGE_TIMEOUT_SECONDS = 10.0
GLOBAL_PURGE_ACTION_SKIPPED = "skipped"
GLOBAL_PURGE_ACTION_PURGED = "purged"
GLOBAL_PURGE_ACTION_FAILED = "failed"


async def purge_global_commands(
    bot: Any,
    *,
    timeout: float = GLOBAL_PURGE_TIMEOUT_SECONDS,
) -> int:
    """Purge stale global application commands on startup without failing startup."""

    async def _run() -> int:
        try:
            existing = await bot.http.get_global_commands(bot.application_id)
        except Exception as exc:
            reason = f"read_failed: {type(exc).__name__}: {exc}"
            logger.warning(
                "global command purge action=%s count=%d reason=%s",
                GLOBAL_PURGE_ACTION_FAILED,
                0,
                reason,
                extra={
                    "action": GLOBAL_PURGE_ACTION_FAILED,
                    "count": 0,
                    "reason": reason,
                    "error_type": type(exc).__name__,
                },
            )
            return 0

        observed_count = len(existing) if existing is not None else 0
        if observed_count == 0:
            logger.info(
                "global command purge action=%s count=%d",
                GLOBAL_PURGE_ACTION_SKIPPED,
                0,
                extra={"action": GLOBAL_PURGE_ACTION_SKIPPED, "count": 0},
            )
            return 0

        try:
            remaining = await bot.http.bulk_upsert_global_commands(
                bot.application_id,
                payload=[],
            )
        except Exception as exc:
            reason = f"overwrite_failed: {type(exc).__name__}: {exc}"
            logger.warning(
                "global command purge action=%s count=%d reason=%s",
                GLOBAL_PURGE_ACTION_FAILED,
                0,
                reason,
                extra={
                    "action": GLOBAL_PURGE_ACTION_FAILED,
                    "count": 0,
                    "reason": reason,
                    "observed_count": observed_count,
                    "error_type": type(exc).__name__,
                },
            )
            return 0

        remaining_count = len(remaining) if remaining is not None else 0
        if remaining_count > 0:
            reason = f"non_empty_response: {remaining_count} global commands remained"
            logger.warning(
                "global command purge action=%s count=%d reason=%s",
                GLOBAL_PURGE_ACTION_FAILED,
                0,
                reason,
                extra={
                    "action": GLOBAL_PURGE_ACTION_FAILED,
                    "count": 0,
                    "reason": reason,
                    "observed_count": observed_count,
                    "remaining_count": remaining_count,
                },
            )
            return 0

        logger.info(
            "global command purge action=%s count=%d",
            GLOBAL_PURGE_ACTION_PURGED,
            observed_count,
            extra={"action": GLOBAL_PURGE_ACTION_PURGED, "count": observed_count},
        )
        return observed_count

    try:
        return await asyncio.wait_for(_run(), timeout=timeout)
    except asyncio.TimeoutError:
        reason = f"timeout after {timeout:.1f}s"
        logger.warning(
            "global command purge action=%s count=%d reason=%s",
            GLOBAL_PURGE_ACTION_FAILED,
            0,
            reason,
            extra={
                "action": GLOBAL_PURGE_ACTION_FAILED,
                "count": 0,
                "reason": reason,
                "timeout_s": timeout,
            },
        )
        return 0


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
        *,
        enable_message_content: bool = True,
        enable_members: bool = False,
        members_intent_status: str | None = None,
    ) -> None:
        if discord is None or commands is None or _AIBotCommandTree is None:
            raise RuntimeError("discord.py is required to instantiate AIBot")
        if config.guild_id is None:
            raise ConfigError("AIBOT_GUILD_ID is required to instantiate AIBot")

        active_intent_set = set(BASE_INTENTS)
        if enable_message_content:
            active_intent_set.add("message_content")
        if enable_members:
            active_intent_set.add("members")
        active_intents = frozenset(active_intent_set)

        intents = discord.Intents.none()
        for intent_name in active_intents:
            setattr(intents, intent_name, True)
        intents.dm_messages = False

        super().__init__(
            command_prefix=_never_prefix,
            intents=intents,
            max_messages=None,
            chunk_guilds_at_startup=False,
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
        self.message_content_enabled: bool = bool(intents.message_content)
        self.members_intent_enabled: bool = bool(intents.members)
        if members_intent_status is not None:
            self.members_intent_status: str = members_intent_status
        else:
            self.members_intent_status = "enabled" if self.members_intent_enabled else "off"

        from aibot.core.chat_provider import ChatProvider
        from aibot.core.searxng import SearxngClient

        self.chat_provider = ChatProvider(config)
        self.searxng_client = SearxngClient(config.searxng_origin)

        from aibot.bot.reconcile import default_capabilities

        self.capabilities: Capabilities = default_capabilities(
            self.config,
            self.manifests,
            intents=active_intents,
        )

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
        """Allow interactions only from ``self.config.guild_id`` and an allowed channel."""
        if self.config.guild_id is None:
            raise ConfigError("AIBOT_GUILD_ID is required for interaction_check")
        if not await check_guild_interaction(interaction, self.config.guild_id):
            return False

        channel = getattr(interaction, "channel", None)
        channel_id = getattr(interaction, "channel_id", None)
        if channel_id is None and channel is not None:
            channel_id = getattr(channel, "id", None)
        parent_id = getattr(channel, "parent_id", None) if channel is not None else None

        if not channel_allowed(
            self.conn,
            guild_id=getattr(interaction, "guild_id", None),
            channel_id=channel_id,
            parent_id=parent_id,
        ):
            logger.warning(
                "interaction rejected",
                extra={
                    "reason": "channel_not_allowed",
                    "guild_id": getattr(interaction, "guild_id", None),
                    "channel_id": channel_id,
                    "parent_id": parent_id,
                },
            )
            await _send_ephemeral_rejection(
                interaction,
                "This command is not available in this channel.",
            )
            return False

        return True

    async def on_ready(self) -> None:
        """Publish the configured guild's channel catalog once the gateway cache is ready."""
        from aibot.bot.channels import publish_guild_channels

        try:
            publish_guild_channels(self.conn, self)
        except Exception:
            logger.exception("channel catalog publish failed in on_ready")

    async def close(self) -> None:
        chat_manifest = self.manifest_by_key.get("chat")
        chat_extension = (
            chat_manifest.extension
            if chat_manifest is not None
            else next((m.extension for m in MANIFESTS if m.key == "chat"), None)
        )
        try:
            if chat_extension is not None and chat_extension in self.extensions:
                await self.unload_extension(chat_extension)
        finally:
            try:
                await self.searxng_client.close()
            finally:
                try:
                    await self.chat_provider.close()
                finally:
                    await super().close()

    async def setup_hook(self) -> None:
        """Run migrations, seed features, purge global commands, and reconcile once."""
        from aibot.bot.reconcile import reconcile_once

        validate_registry(self.manifests)
        migrate(self.conn)
        seed_features(self.conn, self.manifests)
        record_members_intent_status(
            self.conn,
            status=self.members_intent_status,
            guild_id=self.config.guild_id,
            started_at=self.started_at,
            version=__version__,
        )
        await purge_global_commands(self)
        await reconcile_once(self, self.conn, self.manifests, self.capabilities)
        self.setup_complete.set()
