"""Feature manifest for the Deadlock stats module."""

from __future__ import annotations

from aibot.core.manifest import FeatureManifest

MANIFEST = FeatureManifest(
    key="deadlock",
    name="Deadlock stats",
    description="Deadlock player, matchup and patch commands",
    extension="modules.deadlock.cog",
    commands=("dl",),
    default_enabled=False,
)
