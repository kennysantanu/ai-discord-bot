"""Feature manifest data model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureManifest:
    key: str
    name: str
    description: str
    extension: str | None
    commands: tuple[str, ...] = ()
    requires_llm: bool = False
    requires_intents: tuple[str, ...] = ()
    default_enabled: bool = False
    depends_on: tuple[str, ...] = ()
