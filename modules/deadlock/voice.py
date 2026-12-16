"""Pure helpers for Deadlock hero voice lines."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import gzip
import json
from pathlib import Path
import random
import re
from typing import Any
import zlib

VOICE_TRANSCRIPTS_PATH = Path(__file__).resolve().parent / "assets" / "voice_transcripts.json.gz"
MAX_VOICE_SEARCH_WORDS = 5
MAX_REPLAY_CLIP_LEN = 120
_INNER_QUOTE_TABLE = str.maketrans({'"': "'", "\u201c": "'", "\u201d": "'"})
_APOSTROPHE_TABLE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
_SEARCH_PUNCT_SPACE_RE = re.compile(r"[\W_]+")


class TooManySearchWordsError(ValueError):
    """Raised when a voice search exceeds MAX_VOICE_SEARCH_WORDS words."""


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


def load_transcript_index(path: Path) -> dict[str, dict[str, str]]:
    """Load a gzipped JSON hero-slug to {clip_name: text} index, returning {} on error."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, EOFError, ValueError, TypeError, zlib.error):
        return {}

    if not isinstance(raw, Mapping):
        return {}

    index: dict[str, dict[str, str]] = {}
    for raw_slug, raw_clips in raw.items():
        if not isinstance(raw_slug, str) or not isinstance(raw_clips, Mapping):
            continue
        slug = raw_slug.strip().casefold()
        if not slug:
            continue
        clips: dict[str, str] = {}
        for raw_name, raw_text in raw_clips.items():
            if isinstance(raw_name, str) and isinstance(raw_text, str):
                name = raw_name.strip()
                if name and raw_text.strip():
                    clips[name] = raw_text
        if clips:
            index[slug] = clips
    return index


def lookup_transcript(
    transcripts: Mapping[str, str] | None,
    clip_name: str,
) -> str | None:
    """Return the transcript text for clip_name from a per-hero mapping, or None."""
    if not isinstance(transcripts, Mapping) or not isinstance(clip_name, str):
        return None
    raw = transcripts.get(clip_name)
    if raw is None:
        raw = transcripts.get(clip_name.casefold())
    if isinstance(raw, str) and raw.strip():
        return raw
    return None


def normalize_search_text(text: str) -> str:
    """Normalise text for voice search: casefold, strip apostrophes, collapse punctuation/spaces."""
    cleaned = text.casefold().translate(_APOSTROPHE_TABLE).replace("'", "")
    return _SEARCH_PUNCT_SPACE_RE.sub(" ", cleaned).strip()


def parse_voice_search(search: str | None) -> tuple[str, ...] | None:
    """Parse and normalise voice search words, rejecting more than MAX_VOICE_SEARCH_WORDS words.

    Returns None when search is empty or whitespace (pick any clip), an empty tuple when
    search has only punctuation, or a tuple of 1..MAX_VOICE_SEARCH_WORDS normalised terms.
    """
    if not isinstance(search, str) or not search.strip():
        return None
    words = [
        norm
        for raw_word in search.split()
        if (norm := normalize_search_text(raw_word))
    ]
    if len(words) > MAX_VOICE_SEARCH_WORDS:
        raise TooManySearchWordsError(
            f"Search is limited to {MAX_VOICE_SEARCH_WORDS} words."
        )
    return tuple(words)


def pick_voice_clip(
    clips: Sequence[tuple[str, str]],
    search: str | None = None,
    transcripts: Mapping[str, str] | None = None,
) -> tuple[str, str, str | None] | None:
    """Return a random matching (clip_name, url, text) tuple, or None when nothing matches.

    Multi-word search is case-, apostrophe-, and punctuation-insensitive and
    order-insensitive, limited to MAX_VOICE_SEARCH_WORDS words (raising
    TooManySearchWordsError when exceeded). Every word must appear in the clip's
    normalised transcript text or normalised clip name.
    """
    words = parse_voice_search(search)
    if not clips:
        return None
    if words is None:
        clip_name, url = random.choice(clips)
        return (clip_name, url, lookup_transcript(transcripts, clip_name))
    if not words:
        return None

    matches: list[tuple[str, str, str | None]] = []
    for clip_name, url in clips:
        text = lookup_transcript(transcripts, clip_name)
        name_norm = normalize_search_text(clip_name)
        text_norm = normalize_search_text(text) if text is not None else ""
        if all(word in text_norm or word in name_norm for word in words):
            matches.append((clip_name, url, text))

    if not matches:
        return None
    return random.choice(matches)


def find_clip(
    clips_by_hero: Mapping[str, Sequence[tuple[str, str]]],
    clip_name: str,
) -> tuple[str, str, str] | None:
    """Find a clip by exact name across all heroes and return (hero_slug, clip_name, url)."""
    if not isinstance(clips_by_hero, Mapping) or not isinstance(clip_name, str):
        return None
    target = clip_name.strip()
    if not target:
        return None
    target_cf = target.casefold()
    fallback: tuple[str, str, str] | None = None
    for hero_slug in sorted(clips_by_hero):
        clips = clips_by_hero[hero_slug]
        for name, url in clips:
            if name == target:
                return (hero_slug, name, url)
            if fallback is None and name.casefold() == target_cf:
                fallback = (hero_slug, name, url)
    return fallback


def voice_caption(
    hero_name: str,
    clip_name: str,
    text: str | None = None,
) -> str:
    """Format a single-line caption for a hero voice clip."""
    clean_hero = " ".join(hero_name.split())
    if isinstance(text, str):
        clean_text = " ".join(text.split()).translate(_INNER_QUOTE_TABLE)
        if clean_text:
            return f'{clean_hero}: "{clean_text}"'
    clean_clip = " ".join(clip_name.split())
    return f"{clean_hero} · {clean_clip}"


def replay_hint(clip_name: str) -> str:
    """Format the replay command hint line for a voice clip."""
    clean_clip = " ".join(clip_name.split()).replace("`", "")[:MAX_REPLAY_CLIP_LEN]
    return f"Replay: /dl voice clip:`{clean_clip}`"
