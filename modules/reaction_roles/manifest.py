"""Feature manifest for the reaction roles module."""

from __future__ import annotations

from aibot.core.manifest import FeatureManifest

MANIFEST = FeatureManifest(
    key="reaction_roles",
    name="Reaction roles",
    description="Let members assign themselves roles by reacting to Discord messages.",
    extension="modules.reaction_roles.cog",
    commands=(),
    default_enabled=False,
    requires_intents=("guild_reactions", "guild_messages"),
)
