"""Feature manifest for the Chat module."""

from __future__ import annotations

from aibot.core.manifest import FeatureManifest

MANIFEST = FeatureManifest(
    key="chat",
    name="Chat",
    description="Respond to Discord mentions and replies, with optional tools and web search.",
    extension="modules.chat.cog",
    commands=(),
    requires_llm=False,
    requires_intents=(),
    default_enabled=False,
    depends_on=(),
)
