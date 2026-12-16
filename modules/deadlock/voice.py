"""Pure helpers for Deadlock hero voice lines."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import random
from typing import Any


def hero_slug_from_class_name(class_name: Any) -> str | None:
    """Extract a hero voice slug from a Deadlock hero class_name (strip leading hero_)."""
    if not isinstance(class_name, str):
        return None
    cleaned = class_name.strip().casefold()
    if not cleaned:
        return None
    slug = cleaned.removeprefix("hero_")
    return slug or None


def extract_hero_slugs(heroes: Any) -> frozenset[str]:
    """Collect valid hero voice slugs from a /v1/assets/heroes list."""
    if not isinstance(heroes, Iterable) or isinstance(heroes, (str, bytes, Mapping)):
        return frozenset()
    slugs: set[str] = set()
    for item in heroes:
        if not isinstance(item, Mapping):
            continue
        slug = hero_slug_from_class_name(item.get("class_name"))
        if slug is not None:
            slugs.add(slug)
    return frozenset(slugs)


def _is_https_url(url: str) -> bool:
    return url.startswith("https://")


def _collect_clips(
    node: Mapping[Any, Any],
    out: list[tuple[str, str]],
    url_validator: Callable[[str], Any],
) -> None:
    for key, value in node.items():
        if isinstance(value, Mapping):
            _collect_clips(value, out, url_validator)
        elif isinstance(key, str) and isinstance(value, str):
            clip_name = key.strip()
            url = value.strip()
            if clip_name and url_validator(url):
                out.append((clip_name, url))


def build_voice_index(
    sounds: Any,
    hero_slugs: Iterable[str],
    url_validator: Callable[[str], Any] | None = None,
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Build a hero-slug to sorted (clip_name, url) tuple index from sounds['vo']."""
    if not isinstance(sounds, Mapping):
        return {}
    vo = sounds.get("vo")
    if not isinstance(vo, Mapping):
        return {}

    allowed_slugs = {
        slug.strip().casefold()
        for slug in hero_slugs
        if isinstance(slug, str) and slug.strip()
    }
    if not allowed_slugs:
        return {}

    validator = _is_https_url if url_validator is None else url_validator
    index: dict[str, tuple[tuple[str, str], ...]] = {}
    for raw_slug, subtree in vo.items():
        if not isinstance(raw_slug, str) or not isinstance(subtree, Mapping):
            continue
        slug = raw_slug.strip().casefold()
        if slug not in allowed_slugs:
            continue
        clips: list[tuple[str, str]] = []
        _collect_clips(subtree, clips, validator)
        if clips:
            clips.sort(key=lambda pair: (pair[0], pair[1]))
            index[slug] = tuple(clips)

    return index


def pick_voice_clip(
    clips: Sequence[tuple[str, str]],
    search: str | None = None,
) -> tuple[str, str] | None:
    """Return a random case-insensitive substring match, or a random clip if search is empty."""
    if not clips:
        return None
    needle = search.strip().casefold() if isinstance(search, str) else ""
    if not needle:
        return random.choice(clips)
    matches = [(clip_name, url) for clip_name, url in clips if needle in clip_name.casefold()]
    if not matches:
        return None
    return random.choice(matches)


def voice_caption(hero_name: str, clip_name: str) -> str:
    """Format a single-line caption for a hero voice clip."""
    clean_hero = " ".join(hero_name.split())
    clean_clip = " ".join(clip_name.split())
    return f"{clean_hero} · {clean_clip}"
