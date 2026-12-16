from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
import datetime
import difflib
import email.utils
import hashlib
from html.parser import HTMLParser
import io
import json
import logging
import math
import os
import re
import time
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Sequence
from urllib.parse import urlsplit

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands

from modules.deadlock.card import ProfileCardData, RecentMatch, render_profile_card
from modules.deadlock.matchcard import (
    MatchCardData,
    MatchItem,
    MatchPlayer,
    compute_soul_lead_series,
    extract_death_times,
    extract_final_build_items,
    extract_player_combat_stats,
    extract_queried_player_stats,
    extract_rank_change,
    render_match_card,
)
from modules.deadlock.voice import (
    MAX_VOICE_SEARCH_WORDS,
    VOICE_TRANSCRIPTS_PATH,
    TooManySearchWordsError,
    build_voice_index,
    extract_hero_slugs,
    find_clip,
    hero_slug_from_class_name,
    load_transcript_index,
    lookup_transcript,
    parse_voice_search,
    pick_voice_clip,
    voice_caption,
)

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.deadlock-api.com"
STEAMID64_OFFSET = 76561197960265728
MAX_ACCOUNT_ID = 0xFFFFFFFF

DEFAULT_TIMEOUT_S = 15.0
COUNTER_TIMEOUT_S = 45.0
VOICE_CATALOG_TIMEOUT_S = 30.0
MAX_RETRY_AFTER_S = 10.0
RETRYABLE_STATUSES = frozenset({429, 503, 504})

CACHE_TTL_HEROES_S = 6 * 3600.0
CACHE_TTL_ITEMS_S = 6 * 3600.0
CACHE_TTL_NPC_UNITS_S = 6 * 3600.0
CACHE_TTL_RANKS_S = 6 * 3600.0
CACHE_TTL_COUNTERS_S = 6 * 3600.0
CACHE_TTL_PATCHES_S = 10 * 60.0
CACHE_TTL_RANKED_SEASONS_S = 3600.0
CACHE_TTL_RANK_DISTRIBUTION_S = 15 * 60.0
CACHE_TTL_PROFILE_CARD_S = 5 * 60.0
PROFILE_CARD_CACHE_MAX_ENTRIES = 64
CACHE_TTL_MATCH_METADATA_S = 5 * 60.0
MATCH_METADATA_CACHE_MAX_ENTRIES = 8
CACHE_TTL_HERO_ICON_S = 6 * 3600.0
HERO_ICON_CACHE_MAX_ENTRIES = 128
CACHE_TTL_ITEM_ICON_S = 6 * 3600.0
ITEM_ICON_CACHE_MAX_ENTRIES = 256
CACHE_TTL_PATRON_ICON_S = 6 * 3600.0

CARD_IMAGE_TIMEOUT_S = 4.0
CARD_IMAGE_MAX_BYTES = 2 * 1024 * 1024

_profile_card_cache: OrderedDict[tuple[int, int | None, str], tuple[float, bytes]] = OrderedDict()
_profile_card_cache_lock = asyncio.Lock()
_profile_card_inflight: dict[tuple[int, int | None, str], asyncio.Task[bytes]] = {}

MIN_COUNTER_MATCHES = 50

GAME_MODE_NORMAL = 1
GAME_MODE_STREET_BRAWL = 4
MATCH_MODE_UNRANKED = 1
MATCH_MODE_RANKED = 4
PLAYER_OUTCOME_WIN = 1
PLAYER_OUTCOME_LOSS = 2

MIN_FIXED_POINT_TIER = 1
MAX_FIXED_POINT_TIER = 10
SUBRANK_COUNT = 6

EMBED_TITLE_LIMIT = 256
EMBED_DESCRIPTION_LIMIT = 4096
PROFILE_DESCRIPTION_LIMIT = 512
EMBED_FIELD_NAME_LIMIT = 256
EMBED_FIELD_VALUE_LIMIT = 1024
EMBED_FOOTER_LIMIT = 2048
EMBED_MAX_FIELDS = 25
MESSAGE_CONTENT_LIMIT = 2000
VOICE_CAPTION_HERO_LIMIT = 128
VOICE_CAPTION_CLIP_LIMIT = 512
VOICE_CAPTION_TEXT_LIMIT = 800

_ROMAN_SUBRANKS = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
}


class DeadlockAPIError(Exception):
    """Base error raised for Deadlock API failures."""

    def __init__(
        self,
        user_message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.status = status
        self.retryable = retryable


class DeadlockTimeoutError(DeadlockAPIError):
    """Raised when a Deadlock API request times out."""

    def __init__(
        self,
        user_message: str = "The Deadlock API timed out. Please try again shortly.",
    ) -> None:
        super().__init__(user_message, status=None, retryable=True)


class DeadlockNotFoundError(DeadlockAPIError):
    """Raised when a Deadlock API endpoint returns HTTP 404."""

    def __init__(self, user_message: str = "Not found.") -> None:
        super().__init__(user_message, status=404, retryable=False)


class InvalidAccountIDError(ValueError):
    """Raised when an all-digit player input is outside valid Steam ID bounds."""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def parse_account_id(player: str) -> int | None:
    """Parse a 1-10 digit account ID or 17-digit SteamID64 to a uint32 account ID.

    Returns None for non-numeric inputs (caller should treat as Steam name search).
    Raises InvalidAccountIDError for all-digit inputs that are out of range or wrong length.
    """
    cleaned = player.strip()
    if not cleaned or not (cleaned.isascii() and cleaned.isdigit()):
        return None

    if 1 <= len(cleaned) <= 10:
        account_id = int(cleaned)
    elif len(cleaned) == 17:
        account_id = int(cleaned) - STEAMID64_OFFSET
    else:
        raise InvalidAccountIDError("Numeric ID has invalid length.")

    if 0 < account_id <= MAX_ACCOUNT_ID:
        return account_id
    raise InvalidAccountIDError("Numeric ID is out of valid account ID range.")


def decompose_badge(badge: int) -> tuple[int, int]:
    """Split a Deadlock badge integer (tier * 10 + subrank) into (tier, subrank)."""
    if badge <= 0:
        return (0, 0)
    return (badge // 10, badge % 10)


def resolve_badge_tier(
    badge: int,
    rank: Any = None,
    subrank: Any = None,
) -> tuple[int, int]:
    """Derive (tier, subrank) from badge; only trust rank/subrank if rank*10 + subrank == badge."""
    if (
        isinstance(rank, int)
        and not isinstance(rank, bool)
        and isinstance(subrank, int)
        and not isinstance(subrank, bool)
        and rank >= 0
        and 0 <= subrank < 10
        and rank * 10 + subrank == badge
    ):
        return (rank, subrank)
    return decompose_badge(badge)


def roman_subrank(subrank: int | None) -> str:
    """Convert a 1..6 subrank integer into a Roman numeral, or empty string."""
    if subrank is None:
        return ""
    return _ROMAN_SUBRANKS.get(subrank, "")


class _PatchHTMLParser(HTMLParser):
    """HTML-to-plain-text converter that preserves block and line breaks."""

    _BREAK_TAGS = frozenset({"br"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "tr",
            "blockquote",
            "pre",
            "hr",
            "section",
            "article",
            "ul",
            "ol",
        }
    )
    _SKIP_TAGS = frozenset({"script", "style"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._empty_block = False

    def _emit_newline(self) -> None:
        if not self._parts:
            return
        if not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in self._BREAK_TAGS:
            self._parts.append("\n")
        elif tag == "li":
            self._emit_newline()
            self._parts.append("- ")
            self._empty_block = True
        elif tag in self._BLOCK_TAGS:
            self._emit_newline()
            self._empty_block = True

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == "li" or tag in self._BLOCK_TAGS:
            if self._empty_block and tag == "p":
                # Empty <p></p> tags are used in Steam notes as paragraph dividers.
                self._parts.append("\n")
            else:
                self._emit_newline()
            self._empty_block = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        text = data.replace("\xa0", " ")
        if text.strip():
            self._empty_block = False
        self._parts.append(text)

    def get_text(self) -> str:
        raw = "".join(self._parts).replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip() for line in raw.split("\n")]
        normalized = "\n".join(lines)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()


def html_to_text(html: str) -> str:
    """Convert HTML markup to plain text while preserving paragraph and line breaks."""
    if not html:
        return ""
    parser = _PatchHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def format_winrate(wins: int, matches: int) -> str:
    """Format win rate as a one-decimal percentage, or 'N/A' when matches <= 0."""
    if matches <= 0:
        return "N/A"
    return f"{(wins / matches) * 100:.1f}%"


def format_duration(seconds: int) -> str:
    """Format a match duration in seconds as M:SS or H:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def resolve_hero_name(
    query: str,
    hero_names: Sequence[str],
) -> tuple[str | None, list[str]]:
    """Resolve a hero name by exact match, unique prefix, or up to 3 suggestions."""
    cleaned = query.strip()
    if not cleaned:
        return (None, [])

    q = cleaned.casefold()
    unique_names: list[str] = []
    seen: set[str] = set()
    for name in hero_names:
        if not name:
            continue
        key = name.casefold()
        if key not in seen:
            seen.add(key)
            unique_names.append(name)

    for name in unique_names:
        if name.casefold() == q:
            return (name, [])

    prefix_matches = [name for name in unique_names if name.casefold().startswith(q)]
    if len(prefix_matches) == 1:
        return (prefix_matches[0], [])
    if len(prefix_matches) > 1:
        return (None, sorted(prefix_matches, key=str.casefold)[:3])

    suggestions: list[str] = []
    seen_suggestions: set[str] = set()

    for name in sorted(unique_names, key=str.casefold):
        if q in name.casefold():
            suggestions.append(name)
            seen_suggestions.add(name.casefold())
            if len(suggestions) >= 3:
                return (None, suggestions)

    lower_to_name = {name.casefold(): name for name in unique_names}
    for match_lower in difflib.get_close_matches(q, lower_to_name.keys(), n=3, cutoff=0.4):
        if match_lower not in seen_suggestions:
            suggestions.append(lower_to_name[match_lower])
            seen_suggestions.add(match_lower)
            if len(suggestions) >= 3:
                break

    return (None, suggestions[:3])


def _truncate(text: str, limit: int, suffix: str = "...") -> str:
    """Truncate text to at most limit characters."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if len(suffix) >= limit:
        return suffix[:limit]
    return text[: limit - len(suffix)].rstrip() + suffix


def sanitize_display_text(text: str, *, max_len: int | None = None) -> str:
    """Escape Discord mentions and markdown, optionally truncating the raw text first."""
    cleaned = text.strip()
    if max_len is not None:
        cleaned = _truncate(cleaned, max_len)
    return discord.utils.escape_markdown(discord.utils.escape_mentions(cleaned))


_STEAM_AVATAR_HOST_SUFFIX = ".steamstatic.com"
_RANK_IMAGE_HOSTS = frozenset({"assets-bucket.deadlock-api.com", "api.deadlock-api.com"})


def _allowed_image_url(url: Any, hosts: frozenset[str] | None = None) -> str | None:
    """Return a trimmed https image URL from an allowed host, or None.

    Rejects backslashes, userinfo and explicit ports so a crafted authority
    cannot be read differently by a browser than by urlsplit.
    """
    if not isinstance(url, str):
        return None
    candidate = url.strip()
    if any(ch.isspace() or not ch.isprintable() for ch in candidate):
        return None
    if "\\" in candidate or "@" in candidate:
        return None
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname or port is not None:
        return None
    if "%" in parsed.hostname or parsed.netloc.endswith(":"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    host = parsed.hostname.casefold()
    if hosts is not None and host not in hosts:
        return None
    return candidate


_INVISIBLE_NAME_CHARS = frozenset(
    {0x00AD, 0x061C, 0x115F, 0x1160, 0x200B, 0x200E, 0x200F, 0x2800, 0x3164, 0xFEFF, 0xFFA0}
)


def _plain_author_name(name: str | None) -> str | None:
    """Normalise a display name for an embed author line, which does not render markdown."""
    if not isinstance(name, str):
        return None
    parts: list[str] = []
    for ch in name:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            parts.append(" ")
        elif 0x202A <= code <= 0x202E or 0x2066 <= code <= 0x2069:
            parts.append(" ")
        elif code in _INVISIBLE_NAME_CHARS or 0x2060 <= code <= 0x2064:
            parts.append(" ")
        else:
            parts.append(ch)
    cleaned = re.sub(r"\s+", " ", "".join(parts)).strip()
    return _truncate(cleaned, EMBED_TITLE_LIMIT) or None


def _steam_avatar_url(row: Any, *, prefer_full: bool = False) -> str | None:
    """Pick the best Steam avatar URL from a steam-search or steam profile row."""
    if not isinstance(row, dict):
        return None
    keys = ("avatarfull", "avatarmedium", "avatar") if prefer_full else ("avatarmedium", "avatar", "avatarfull")
    for key in keys:
        candidate = _allowed_image_url(row.get(key))
        if candidate is None:
            continue
        host = (urlsplit(candidate).hostname or "").casefold()
        if host == "steamstatic.com" or host.endswith(_STEAM_AVATAR_HOST_SUFFIX):
            return candidate
    return None


def rank_image_url(
    ranks_map: dict[int, dict[str, Any]],
    tier: int,
    subrank: int | None,
) -> str | None:
    """Return the cached rank badge asset URL for a tier and division, if any."""
    info = ranks_map.get(tier)
    images = info.get("images") if isinstance(info, dict) else None
    if not isinstance(images, dict):
        return None
    if isinstance(subrank, int) and not isinstance(subrank, bool) and 1 <= subrank <= 6:
        key = f"large_subrank{subrank}"
    else:
        key = "large"
    return _allowed_image_url(images.get(key), _RANK_IMAGE_HOSTS) or _allowed_image_url(
        images.get("large"), _RANK_IMAGE_HOSTS
    )


def hero_icon_url(hero: Any) -> str | None:
    """Return the validated small hero portrait URL from a heroes asset entry, if any."""
    if not isinstance(hero, dict):
        return None
    images = hero.get("images")
    if not isinstance(images, dict):
        return None
    return _allowed_image_url(images.get("icon_image_small"), _RANK_IMAGE_HOSTS)


def item_icon_url(item: Any) -> str | None:
    """Return the validated shop item icon URL, falling back to the base image URL."""
    if not isinstance(item, Mapping):
        return None
    return _allowed_image_url(item.get("shop_image"), _RANK_IMAGE_HOSTS) or _allowed_image_url(
        item.get("image"), _RANK_IMAGE_HOSTS
    )


def patron_icon_urls(npc_units: Any) -> tuple[str | None, str | None]:
    """Extract validated Hidden King (team 0) and Archmother (team 1) icon URLs from npc-units."""
    if not isinstance(npc_units, Sequence) or isinstance(npc_units, (str, bytes)):
        return (None, None)
    team0_url: str | None = None
    team1_url: str | None = None
    for entry in npc_units:
        if not isinstance(entry, Mapping):
            continue
        raw_image = entry.get("image")
        if not isinstance(raw_image, str):
            continue
        lowered = raw_image.casefold()
        if team0_url is None and "patron_hiddenking" in lowered:
            team0_url = _allowed_image_url(raw_image, _RANK_IMAGE_HOSTS)
        elif team1_url is None and "patron_archmother" in lowered:
            team1_url = _allowed_image_url(raw_image, _RANK_IMAGE_HOSTS)
        if team0_url is not None and team1_url is not None:
            break
    return (team0_url, team1_url)


def _clamp_embed(embed: discord.Embed, *, description_suffix: str = "...") -> discord.Embed:
    """Enforce Discord per-field embed size limits defensively without raising."""
    if embed.title:
        embed.title = _truncate(str(embed.title), EMBED_TITLE_LIMIT)
    if embed.description:
        embed.description = _truncate(
            str(embed.description),
            EMBED_DESCRIPTION_LIMIT,
            suffix=description_suffix,
        )
    if embed.footer and embed.footer.text:
        embed.set_footer(
            text=_truncate(str(embed.footer.text), EMBED_FOOTER_LIMIT),
            icon_url=embed.footer.icon_url,
        )

    fields = list(embed.fields)[:EMBED_MAX_FIELDS]
    embed.clear_fields()
    for field in fields:
        name = _truncate(str(field.name) or "\u200b", EMBED_FIELD_NAME_LIMIT)
        value = _truncate(str(field.value) or "\u200b", EMBED_FIELD_VALUE_LIMIT)
        embed.add_field(name=name, value=value, inline=field.inline)

    return embed


def _parse_retry_after(header_value: str | None) -> float:
    """Parse Retry-After header (seconds or HTTP-date), capped at MAX_RETRY_AFTER_S."""
    if not header_value:
        return 1.0
    raw = header_value.strip()
    try:
        seconds = float(raw)
        if math.isfinite(seconds):
            return max(0.0, min(MAX_RETRY_AFTER_S, seconds))
    except ValueError:
        pass

    try:
        target = email.utils.parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        delta = (target - now).total_seconds()
        return max(0.0, min(MAX_RETRY_AFTER_S, delta))
    except (TypeError, ValueError, OverflowError):
        return 1.0


def _format_patch_date(pub_date: Any) -> str:
    if not isinstance(pub_date, str) or not pub_date.strip():
        return ""
    raw = pub_date.strip()
    if len(raw) >= 10 and raw[4] == "-" and raw[7] == "-":
        return raw[:10]
    return raw


def _extract_ranked_delta(
    rank_data: dict[str, Any] | None,
    match_history: list[dict[str, Any]],
) -> int | None:
    """Extract the most recent ranked delta from last_match or match history by match_id."""
    last_match = rank_data.get("last_match") if isinstance(rank_data, dict) else None
    if isinstance(last_match, dict):
        direct = last_match.get("ranked_delta")
        if isinstance(direct, int) and not isinstance(direct, bool):
            return direct

        target_match_id = last_match.get("match_id")
        if target_match_id is not None:
            for row in match_history:
                if not isinstance(row, dict):
                    continue
                row_delta = row.get("ranked_delta")
                if (
                    row.get("match_id") == target_match_id
                    and isinstance(row_delta, int)
                    and not isinstance(row_delta, bool)
                ):
                    return row_delta

    return None


def sort_match_history(match_history: Sequence[Any]) -> list[dict[str, Any]]:
    """Return valid match-history rows sorted newest-first by start_time."""
    rows = [r for r in match_history if isinstance(r, dict)]

    def _start_time_key(row: dict[str, Any]) -> tuple[int, float]:
        raw = row.get("start_time")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return (1, float(raw))
        return (0, 0.0)

    return sorted(rows, key=_start_time_key, reverse=True)


def select_counter_matchups(
    qualifying: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split qualifying counter rows into (strong_rows, weak_rows) at a 50% win-rate threshold.

    Strong rows have a win rate >= 50% (sorted best first by win rate then most matches, capped at 5).
    Weak rows have a win rate < 50% (sorted worst first by win rate then most matches, capped at 3).
    """
    strong_rows = sorted(
        (r for r in qualifying if r["wins"] * 2 >= r["matches_played"]),
        key=lambda r: (-(r["wins"] / r["matches_played"]), -r["matches_played"]),
    )[:5]
    weak_rows = sorted(
        (r for r in qualifying if r["wins"] * 2 < r["matches_played"]),
        key=lambda r: (r["wins"] / r["matches_played"], -r["matches_played"]),
    )[:3]
    return (strong_rows, weak_rows)


def _is_int(value: Any) -> bool:
    """Return True if value is a plain int (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_timestamp(value: Any) -> bool:
    """Return True if value is a finite int/float timestamp (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class ActiveSeason:
    """Active normal ranked season interval and optional subrank XP caps."""

    name: str
    interval: int
    start_timestamp: int
    end_timestamp: int
    sub_rank_xp: tuple[int, ...] | None


@dataclass(frozen=True)
class ProfileHistoryStats:
    """Aggregated ranked-season and per-mode W/L totals from recorded history."""

    ranked: tuple[int, int]
    ranked_coverage: str
    normal: tuple[int, int]
    street_brawl: tuple[int, int]
    chart_points: tuple[tuple[int, int], ...] = ()


def _extract_sub_rank_xp(rank_info: Any) -> tuple[int, ...] | None:
    """Extract the single distinct 6-element positive sub_rank_xp vector from rank_info."""
    if not isinstance(rank_info, list):
        return None
    distinct: set[tuple[int, ...]] = set()
    for entry in rank_info:
        if not isinstance(entry, dict):
            return None
        if "sub_rank_xp" not in entry or entry["sub_rank_xp"] is None:
            continue
        raw_xp = entry["sub_rank_xp"]
        if not isinstance(raw_xp, list) or len(raw_xp) != SUBRANK_COUNT:
            return None
        if not all(_is_int(v) and v > 0 for v in raw_xp):
            return None
        distinct.add(tuple(raw_xp))
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def select_active_season(seasons: Any, now: int) -> ActiveSeason | None:
    """Select the active normal ranked interval at UTC Unix timestamp `now`."""
    if not _is_finite_timestamp(now):
        return None
    if not isinstance(seasons, Sequence) or isinstance(seasons, (str, bytes)):
        return None

    best_key: tuple[int, int, str] | None = None
    best_season: ActiveSeason | None = None

    for season in seasons:
        if not isinstance(season, dict):
            continue
        if season.get("ranked_type") != "normal":
            continue
        raw_name = season.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        name = raw_name.strip()
        raw_class = season.get("class_name")
        class_name = raw_class if isinstance(raw_class, str) else ""
        intervals = season.get("intervals")
        if not isinstance(intervals, list):
            continue

        caps = _extract_sub_rank_xp(season.get("rank_info"))
        for entry in intervals:
            if not isinstance(entry, dict):
                continue
            interval_id = entry.get("interval")
            start_ts = entry.get("start_timestamp")
            end_ts = entry.get("end_timestamp")
            if not (_is_int(interval_id) and interval_id >= 0):
                continue
            if not (_is_int(start_ts) and _is_int(end_ts)):
                continue
            if not (start_ts <= now < end_ts):
                continue
            key = (start_ts, interval_id, class_name)
            if best_key is None or key > best_key:
                best_key = key
                best_season = ActiveSeason(
                    name=name,
                    interval=interval_id,
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    sub_rank_xp=caps,
                )

    return best_season


def aggregate_profile_history(
    history: Sequence[Any],
    active_season: ActiveSeason | None,
    now: int,
) -> ProfileHistoryStats:
    """Aggregate active-season ranked W/L and recorded per-mode W/L from match history."""
    ranked_wins = 0
    ranked_losses = 0
    normal_wins = 0
    normal_losses = 0
    brawl_wins = 0
    brawl_losses = 0
    oldest_ts: int | None = None
    raw_chart_points: list[tuple[int, int, int]] = []

    valid_now = _is_finite_timestamp(now)
    rows = history if isinstance(history, Sequence) and not isinstance(history, (str, bytes)) else ()
    seen_match_ids: set[int] = set()

    for row in rows:
        if not isinstance(row, dict):
            continue

        start_time = row.get("start_time")
        has_valid_ts = valid_now and _is_int(start_time) and 0 <= start_time <= now
        if has_valid_ts:
            if oldest_ts is None or start_time < oldest_ts:
                oldest_ts = start_time

        match_id = row.get("match_id")
        if not (_is_int(match_id) and match_id > 0):
            continue
        if match_id in seen_match_ids:
            continue
        seen_match_ids.add(match_id)

        if start_time is not None and not has_valid_ts:
            continue

        game_mode = row.get("game_mode")
        match_mode = row.get("match_mode")
        outcome = row.get("player_match_outcome")
        if not (_is_int(game_mode) and _is_int(match_mode) and _is_int(outcome)):
            continue
        if match_mode not in (MATCH_MODE_UNRANKED, MATCH_MODE_RANKED):
            continue

        if outcome in (PLAYER_OUTCOME_WIN, PLAYER_OUTCOME_LOSS):
            is_win = outcome == PLAYER_OUTCOME_WIN
        elif outcome == 0:
            # Older rows leave the outcome unset; the team result still records W/L.
            abandoned = row.get("abandoned_time_s")
            if abandoned is not None and (not _is_int(abandoned) or abandoned != 0):
                continue
            match_result = row.get("match_result")
            player_team = row.get("player_team")
            if not (
                _is_int(match_result)
                and _is_int(player_team)
                and match_result in (0, 1)
                and player_team in (0, 1)
            ):
                continue
            is_win = match_result == player_team
        else:
            continue
        if game_mode == GAME_MODE_NORMAL:
            if is_win:
                normal_wins += 1
            else:
                normal_losses += 1
            if (
                active_season is not None
                and match_mode == MATCH_MODE_RANKED
                and has_valid_ts
                and active_season.start_timestamp <= start_time < active_season.end_timestamp
            ):
                if is_win:
                    ranked_wins += 1
                else:
                    ranked_losses += 1
                badge = row.get("ranked_display_badge")
                if _is_int(badge) and badge > 0:
                    raw_chart_points.append((start_time, match_id, badge))
        elif game_mode == GAME_MODE_STREET_BRAWL:
            if is_win:
                brawl_wins += 1
            else:
                brawl_losses += 1

    if active_season is None or oldest_ts is None:
        ranked_coverage = "unavailable"
    elif oldest_ts > active_season.start_timestamp:
        ranked_coverage = "partial"
    else:
        ranked_coverage = "complete"

    raw_chart_points.sort(key=lambda item: (item[0], item[1]))
    chart_points = tuple((ts, badge) for ts, _, badge in raw_chart_points)

    return ProfileHistoryStats(
        ranked=(ranked_wins, ranked_losses),
        ranked_coverage=ranked_coverage,
        normal=(normal_wins, normal_losses),
        street_brawl=(brawl_wins, brawl_losses),
        chart_points=chart_points,
    )


def _validate_rank_distribution(value: Any) -> list[tuple[int, int]] | None:
    """Validate rank distribution as unique badge rows with nonnegative integer counts."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        return None
    seen_badges: set[int] = set()
    validated: list[tuple[int, int]] = []
    for row in value:
        if not isinstance(row, dict):
            return None
        badge = row.get("badge")
        players = row.get("players")
        if not (_is_int(badge) and badge >= 0):
            return None
        if not (_is_int(players) and players >= 0):
            return None
        if badge in seen_badges:
            return None
        seen_badges.add(badge)
        validated.append((badge, players))
    return validated


def _is_valid_rank_distribution(value: Any) -> bool:
    return isinstance(value, list) and _validate_rank_distribution(value) is not None


def top_ranked_percent(badge: Any, distribution: Any) -> int | None:
    """Compute rounded-half-up Top N% complement for a positive badge, or None."""
    if not (_is_int(badge) and badge > 0):
        return None
    validated = _validate_rank_distribution(distribution)
    if validated is None:
        return None

    total = 0
    at_or_below = 0
    for row_badge, players in validated:
        if row_badge > 0:
            total += players
            if row_badge <= badge:
                at_or_below += players

    if total <= 0:
        return None

    above = total - at_or_below
    return (200 * above + total) // (2 * total)


def subrank_progress(
    rank_data: Any,
    active_season: ActiveSeason | None,
    now: int,
) -> tuple[int, int] | None:
    """Compute (current, cap) progress within the current fixed-point subrank, or None."""
    if active_season is None or active_season.sub_rank_xp is None:
        return None
    caps = active_season.sub_rank_xp
    if len(caps) != SUBRANK_COUNT or not all(_is_int(v) and v > 0 for v in caps):
        return None
    if not _is_finite_timestamp(now):
        return None
    if not isinstance(rank_data, dict):
        return None

    badge = rank_data.get("badge")
    if not (_is_int(badge) and badge > 0):
        return None
    tier, subrank = resolve_badge_tier(badge, rank_data.get("rank"), rank_data.get("subrank"))
    if not (MIN_FIXED_POINT_TIER <= tier <= MAX_FIXED_POINT_TIER and 1 <= subrank <= SUBRANK_COUNT):
        return None

    last_match = rank_data.get("last_match")
    if not isinstance(last_match, dict):
        return None

    start_time = last_match.get("start_time")
    if not (
        _is_int(start_time)
        and active_season.start_timestamp <= start_time < active_season.end_timestamp
        and start_time <= now
    ):
        return None

    rank_interval = last_match.get("rank_interval")
    if rank_interval is not None:
        if not (_is_int(rank_interval) and rank_interval == active_season.interval):
            return None

    flat_progress = last_match.get("player_rank_final_flat_progress")
    if not (_is_int(flat_progress) and flat_progress >= 0):
        return None

    tier_xp = sum(caps)
    subrank_start = (tier - 1) * tier_xp + sum(caps[: subrank - 1])
    current = flat_progress - subrank_start
    cap = caps[subrank - 1]
    if 0 <= current < cap:
        return (current, cap)
    return None


def _is_non_empty_dict_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0 and any(isinstance(item, dict) for item in value)


@dataclass(frozen=True)
class _ResolvedPlayer:
    """Result of resolving a player argument from account ID, SteamID64, or Steam name."""

    account_id: int
    numeric_lookup: bool
    persona_name: str | None = None
    matches_30d: int | None = None
    avatar_url: str | None = None


def _player_won_from_row(
    row: Mapping[str, Any],
    winning_team: int | None = None,
) -> bool | None:
    """Return True/False/None for a player's outcome in match metadata or history."""
    outcome = row.get("player_match_outcome")
    if _is_int(outcome):
        if outcome == PLAYER_OUTCOME_WIN:
            return True
        if outcome == PLAYER_OUTCOME_LOSS:
            return False
    team = row.get("team")
    if not _is_int(team):
        team = row.get("player_team")
    if _is_int(winning_team) and _is_int(team):
        return team == winning_team
    match_result = row.get("match_result")
    if _is_int(match_result) and _is_int(team) and match_result in (0, 1) and team in (0, 1):
        return match_result == team
    return None


def _nonneg_int(value: Any) -> int | None:
    return value if _is_int(value) and value >= 0 else None


def _format_last_match_caption(
    *,
    player_name: str,
    victory: bool | None,
    kills: int | None,
    deaths: int | None,
    assists: int | None,
    net_worth: int | None,
    duration_s: int | None,
) -> str:
    safe_player = sanitize_display_text(player_name, max_len=64) or "Player"
    if victory is True:
        outcome = "Victory"
    elif victory is False:
        outcome = "Defeat"
    else:
        outcome = "Match"
    k = str(kills) if _nonneg_int(kills) is not None else "?"
    d = str(deaths) if _nonneg_int(deaths) is not None else "?"
    a = str(assists) if _nonneg_int(assists) is not None else "?"
    souls = f"{net_worth:,} souls" if _nonneg_int(net_worth) is not None else "? souls"
    dur = format_duration(duration_s) if _nonneg_int(duration_s) is not None else "?"
    return _truncate(
        f"{safe_player}: {outcome} \u00b7 {k}/{d}/{a} \u00b7 {souls} \u00b7 {dur}",
        MESSAGE_CONTENT_LIMIT,
    )


# The API only defines Team0/Team1; this mapping follows the team colour order
# in the generic data (team 1 amber = Hidden King, team 2 blue = Archmother).
_PATRON_TEAM_LABELS: dict[int, str] = {
    0: "Hidden King",
    1: "Archmother",
}


def _build_last_match_fallback_embed(
    *,
    player_name: str,
    hero_name: str | None,
    victory: bool | None,
    kills: int | None,
    deaths: int | None,
    assists: int | None,
    net_worth: int | None,
    duration_s: int | None,
    your_team_souls: int | None,
    enemy_team_souls: int | None,
    match_id: int | None,
    game_mode: int | None,
    match_mode: int | None,
    player_team: int | None = None,
) -> discord.Embed:
    if victory is True:
        outcome = "Victory"
        color = discord.Color.green()
    elif victory is False:
        outcome = "Defeat"
        color = discord.Color.red()
    else:
        outcome = "Match result"
        color = discord.Color.blurple()

    plain_player = _plain_author_name(player_name) or "Player"
    safe_player = sanitize_display_text(plain_player, max_len=64) or "Player"
    safe_hero = sanitize_display_text(hero_name or "Unknown", max_len=64)
    k = str(kills) if _nonneg_int(kills) is not None else "?"
    d = str(deaths) if _nonneg_int(deaths) is not None else "?"
    a = str(assists) if _nonneg_int(assists) is not None else "?"
    souls = f"{net_worth:,} souls" if _nonneg_int(net_worth) is not None else "? souls"
    dur = format_duration(duration_s) if _nonneg_int(duration_s) is not None else "?"

    embed = discord.Embed(
        title=f"{safe_player}: {outcome}",
        description=f"**{safe_hero}** \u00b7 {k}/{d}/{a} \u00b7 {souls} \u00b7 {dur}",
        color=color,
    )
    if your_team_souls is not None or enemy_team_souls is not None:
        embed.add_field(
            name="Your team",
            value=f"{your_team_souls:,} souls" if your_team_souls is not None else "?",
            inline=True,
        )
        embed.add_field(
            name="Enemy team",
            value=f"{enemy_team_souls:,} souls" if enemy_team_souls is not None else "?",
            inline=True,
        )
    elif player_team in _PATRON_TEAM_LABELS:
        enemy_team = 1 if player_team == 0 else 0
        embed.add_field(
            name="Your team",
            value=_PATRON_TEAM_LABELS[player_team],
            inline=True,
        )
        embed.add_field(
            name="Enemy team",
            value=_PATRON_TEAM_LABELS[enemy_team],
            inline=True,
        )
    else:
        embed.add_field(name="Your team", value="?", inline=True)
        embed.add_field(name="Enemy team", value="?", inline=True)

    footer_parts: list[str] = [
        f"Match #{match_id}" if _is_int(match_id) and match_id > 0 else "Match #?"
    ]
    if game_mode == GAME_MODE_NORMAL:
        footer_parts.append("Normal")
    elif game_mode == GAME_MODE_STREET_BRAWL:
        footer_parts.append("Street Brawl")
    if match_mode == MATCH_MODE_RANKED:
        footer_parts.append("Ranked")
    elif match_mode == MATCH_MODE_UNRANKED:
        footer_parts.append("Unranked")
    embed.set_footer(text=" \u00b7 ".join(footer_parts))
    return _clamp_embed(embed)


_TRIMMED_MATCH_INFO_KEYS = (
    "match_id",
    "duration_s",
    "start_time",
    "game_mode",
    "match_mode",
    "winning_team",
    "objectives",
    "mid_boss",
)
_TRIMMED_PLAYER_SCALAR_KEYS = (
    "account_id",
    "team",
    "hero_id",
    "kills",
    "deaths",
    "assists",
    "net_worth",
    "level",
    "assigned_lane",
    "player_slot",
    "mvp_rank",
    "player_match_outcome",
    "match_result",
)
_TRIMMED_RANK_DATA_KEYS = (
    "initial_display_rank",
    "initial_flat_progress",
    "final_flat_progress",
    "desired_progress_change",
)
_TRIMMED_FINAL_STATS_KEYS = (
    "time_stamp_s",
    "net_worth",
    "level",
    "player_damage",
    "boss_damage",
    "player_damage_taken",
    "player_healing",
)


def _trim_player_stats(raw_stats: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_stats, list):
        return []
    best_idx: int | None = None
    best_key: tuple[int, int, int] | None = None
    for idx, sample in enumerate(raw_stats):
        if not isinstance(sample, Mapping):
            continue
        ts = _nonneg_int(sample.get("time_stamp_s"))
        key = (1, ts, idx) if ts is not None else (0, 0, idx)
        if best_key is None or key > best_key:
            best_key = key
            best_idx = idx

    trimmed: list[dict[str, Any]] = []
    for idx, sample in enumerate(raw_stats):
        if not isinstance(sample, Mapping):
            continue
        if idx == best_idx:
            trimmed.append({k: sample[k] for k in _TRIMMED_FINAL_STATS_KEYS if k in sample})
        else:
            ts = _nonneg_int(sample.get("time_stamp_s"))
            nw = _nonneg_int(sample.get("net_worth"))
            if ts is not None and nw is not None:
                trimmed.append({"time_stamp_s": ts, "net_worth": nw})
    return trimmed


def _trim_match_metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the metadata fields used by the match card and fallback embed."""
    raw_info = data["match_info"]
    trimmed_info: dict[str, Any] = {
        k: raw_info[k] for k in _TRIMMED_MATCH_INFO_KEYS if k in raw_info
    }

    raw_players = raw_info.get("players")
    if isinstance(raw_players, list):
        trimmed_players: list[dict[str, Any]] = []
        for row in raw_players:
            if not isinstance(row, Mapping):
                continue
            player: dict[str, Any] = {
                k: row[k] for k in _TRIMMED_PLAYER_SCALAR_KEYS if k in row
            }
            raw_rank = row.get("player_rank_data")
            if isinstance(raw_rank, Mapping):
                player["player_rank_data"] = {
                    k: raw_rank[k] for k in _TRIMMED_RANK_DATA_KEYS if k in raw_rank
                }
            if "stats" in row:
                player["stats"] = _trim_player_stats(row.get("stats"))
            raw_deaths = row.get("death_details")
            if isinstance(raw_deaths, list):
                player["death_details"] = [
                    {"game_time_s": entry["game_time_s"]}
                    for entry in raw_deaths
                    if isinstance(entry, Mapping) and "game_time_s" in entry
                ]
            raw_items = row.get("items")
            if isinstance(raw_items, list):
                player["items"] = [
                    {
                        k: entry[k]
                        for k in ("item_id", "sold_time_s", "game_time_s")
                        if k in entry
                    }
                    for entry in raw_items
                    if isinstance(entry, Mapping)
                ]
            trimmed_players.append(player)
        trimmed_info["players"] = trimmed_players

    return {"match_info": trimmed_info}


def _cache_lru_put(
    cache: OrderedDict[int, tuple[float, Any]],
    key: int,
    value: Any,
    *,
    ttl_s: float,
    max_entries: int,
) -> None:
    """Drop expired entries, insert/update key as MRU, and evict LRU entries over capacity."""
    now = time.monotonic()
    expired = [k for k, (expires_at, _) in cache.items() if expires_at <= now]
    for k in expired:
        cache.pop(k, None)
    cache[key] = (now + ttl_s, value)
    cache.move_to_end(key)
    while len(cache) > max_entries:
        cache.popitem(last=False)


def _format_match_outcome(row: dict[str, Any]) -> str:
    """Determine W/L/? using match_result == player_team."""
    match_result = row.get("match_result")
    player_team = row.get("player_team")
    if match_result is None or player_team is None:
        return "?"
    return "W" if match_result == player_team else "L"


# ---------------------------------------------------------------------------
# Cog implementation
# ---------------------------------------------------------------------------


def _validate_image_fetch_url(
    url: str | None,
    *,
    allowed_hosts: frozenset[str] | None = None,
    allow_steam_avatar: bool = False,
) -> str | None:
    if not url:
        return None
    safe_url = _allowed_image_url(url, allowed_hosts)
    if safe_url is None:
        return None
    if allow_steam_avatar:
        host = (urlsplit(safe_url).hostname or "").casefold()
        if not (host == "steamstatic.com" or host.endswith(_STEAM_AVATAR_HOST_SUFFIX)):
            return None
    return safe_url


def _normalize_digest_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _normalize_digest_value(getattr(value, f.name))
            for f in fields(value)
        }
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, Mapping):
        return [
            [_normalize_digest_value(k), _normalize_digest_value(v)]
            for k, v in sorted(
                value.items(),
                key=lambda item: (type(item[0]).__name__, str(item[0])),
            )
        ]
    if isinstance(value, (tuple, list)):
        return [_normalize_digest_value(v) for v in value]
    return value


def _profile_card_input_digest(
    card_data: ProfileCardData,
    *,
    avatar_url: str | None,
    emblem_url: str | None,
    recent_hero_ids: Sequence[int | None] = (),
    recent_hero_icon_urls: Sequence[str | None] = (),
) -> str:
    payload = {
        "card_data": {
            f.name: _normalize_digest_value(getattr(card_data, f.name))
            for f in fields(card_data)
        },
        "avatar_url": avatar_url,
        "emblem_url": emblem_url,
        "recent_hero_ids": _normalize_digest_value(tuple(recent_hero_ids)),
        "recent_hero_icon_urls": _normalize_digest_value(tuple(recent_hero_icon_urls)),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Deadlock(commands.Cog):
    """Deadlock player profiles, hero counters, and patch notes."""

    dl = app_commands.Group(
        name="dl",
        description="Deadlock stats, hero counters, and patch notes",
    )

    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        self.session: aiohttp.ClientSession | None = None
        self._image_session: aiohttp.ClientSession | None = None
        self._cache: dict[str, tuple[float, Any]] = {}
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        self._match_metadata_cache: OrderedDict[int, tuple[float, dict[str, Any]]] = OrderedDict()
        self._hero_icon_cache: OrderedDict[int, tuple[float, bytes]] = OrderedDict()
        self._item_icon_cache: OrderedDict[int, tuple[float, bytes]] = OrderedDict()
        self._patron_icon_cache: dict[int, tuple[float, bytes]] = {}
        self._voice_index: dict[str, tuple[tuple[str, str], ...]] | None = None
        self._voice_transcripts: dict[str, dict[str, str]] | None = None

    async def cog_load(self) -> None:
        headers: dict[str, str] = {"User-Agent": "aibot-deadlock-cog/1.0"}
        api_key = (os.getenv("DEADLOCK_API_KEY") or "").strip()
        if api_key:
            headers["X-API-KEY"] = api_key
        self.session = aiohttp.ClientSession(headers=headers)
        self._image_session = aiohttp.ClientSession(
            headers={"User-Agent": "aibot-deadlock-cog/1.0"}
        )

    async def cog_unload(self) -> None:
        tasks = list(self._inflight.values())
        self._inflight.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if self.session is not None and not self.session.closed:
            await self.session.close()
        if self._image_session is not None and not self._image_session.closed:
            await self._image_session.close()

    async def cog_app_command_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        orig = getattr(error, "original", error)
        logger.error(
            "deadlock_command_error command=%s error_class=%s",
            getattr(interaction.command, "qualified_name", "unknown"),
            type(orig).__name__,
            exc_info=orig,
        )
        message = "Something went wrong while running this Deadlock command. Please try again shortly."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(
                    message,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            else:
                await interaction.response.send_message(
                    message,
                    ephemeral=True,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except discord.HTTPException:
            logger.warning("deadlock_command_error_response_failed")

    async def _get_json(
        self,
        endpoint_template: str,
        path: str,
        *,
        params: Mapping[str, Any] | Sequence[tuple[str, str]] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> Any:
        if self.session is None or self.session.closed:
            raise DeadlockAPIError("Deadlock HTTP session is not available.")

        url = f"{API_BASE_URL}{path}"
        req_timeout = aiohttp.ClientTimeout(total=timeout)

        for attempt in range(2):
            started = time.monotonic()
            retry_wait: float | None = None
            try:
                async with self.session.get(
                    url,
                    params=params,
                    timeout=req_timeout,
                ) as resp:
                    status = resp.status
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    logger.info(
                        "deadlock_api endpoint=%s status=%s elapsed_ms=%d",
                        endpoint_template,
                        status,
                        elapsed_ms,
                    )

                    if status == 200:
                        try:
                            return await resp.json(content_type=None)
                        except (ValueError, aiohttp.ContentTypeError) as exc:
                            raise DeadlockAPIError(
                                "Received an invalid response from the Deadlock API.",
                                status=status,
                            ) from exc

                    if status in RETRYABLE_STATUSES:
                        if attempt == 0:
                            retry_wait = _parse_retry_after(resp.headers.get("Retry-After"))
                        else:
                            raise DeadlockAPIError(
                                "The Deadlock API is busy right now. Please try again shortly.",
                                status=status,
                                retryable=True,
                            )
                    elif status == 404:
                        raise DeadlockNotFoundError()
                    else:
                        raise DeadlockAPIError(
                            f"Deadlock API request failed (HTTP {status}).",
                            status=status,
                        )

            except asyncio.TimeoutError as exc:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                logger.warning(
                    "deadlock_api endpoint=%s status=timeout elapsed_ms=%d",
                    endpoint_template,
                    elapsed_ms,
                )
                raise DeadlockTimeoutError() from exc
            except aiohttp.ClientError as exc:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                logger.warning(
                    "deadlock_api endpoint=%s status=client_error elapsed_ms=%d",
                    endpoint_template,
                    elapsed_ms,
                )
                raise DeadlockAPIError(
                    "Could not reach the Deadlock API right now. Please try again shortly."
                ) from exc

            if retry_wait is not None:
                await asyncio.sleep(retry_wait)
                continue

        raise DeadlockAPIError(
            "The Deadlock API is busy right now. Please try again shortly.",
            retryable=True,
        )

    async def _get_cached(
        self,
        key: str,
        ttl_seconds: float,
        fetcher: Callable[[], Awaitable[Any]],
        *,
        validator: Callable[[Any], bool] | None = None,
    ) -> Any:
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]

        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> Any:
                try:
                    value = await fetcher()
                    if validator is not None and not validator(value):
                        raise DeadlockAPIError(
                            "Received an empty or invalid response from the Deadlock API.",
                            retryable=True,
                        )
                finally:
                    self._inflight.pop(key, None)
                self._cache[key] = (time.monotonic() + ttl_seconds, value)
                return value

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _get_heroes(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "heroes",
            CACHE_TTL_HEROES_S,
            lambda: self._get_json("/v1/assets/heroes", "/v1/assets/heroes"),
            validator=_is_non_empty_dict_list,
        )
        return data

    async def _get_items(self) -> dict[int, dict[str, Any]]:
        data = await self._get_cached(
            "items",
            CACHE_TTL_ITEMS_S,
            lambda: self._get_json("/v1/assets/items", "/v1/assets/items"),
            validator=_is_non_empty_dict_list,
        )
        result: dict[int, dict[str, Any]] = {}
        for entry in data:
            if isinstance(entry, dict) and _is_int(entry.get("id")):
                result[entry["id"]] = entry
        return result

    async def _get_npc_units(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "npc-units",
            CACHE_TTL_NPC_UNITS_S,
            lambda: self._get_json("/v1/assets/npc-units", "/v1/assets/npc-units"),
            validator=_is_non_empty_dict_list,
        )
        return data

    async def _get_ranks(self) -> dict[int, dict[str, Any]]:
        data = await self._get_cached(
            "ranks",
            CACHE_TTL_RANKS_S,
            lambda: self._get_json("/v1/assets/ranks", "/v1/assets/ranks"),
            validator=_is_non_empty_dict_list,
        )
        result: dict[int, dict[str, Any]] = {}
        for entry in data:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("tier"), int)
                and not isinstance(entry.get("tier"), bool)
            ):
                result[entry["tier"]] = entry
        return result

    async def _get_counter_stats(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "counter-all",
            CACHE_TTL_COUNTERS_S,
            lambda: self._get_json(
                "/v1/analytics/hero-counter-stats",
                "/v1/analytics/hero-counter-stats",
                timeout=COUNTER_TIMEOUT_S,
            ),
            validator=_is_non_empty_dict_list,
        )
        return data

    async def _get_patches(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "patches",
            CACHE_TTL_PATCHES_S,
            lambda: self._get_json("/v2/patches", "/v2/patches"),
            validator=_is_non_empty_dict_list,
        )
        return data

    async def _get_ranked_seasons(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "ranked-seasons",
            CACHE_TTL_RANKED_SEASONS_S,
            lambda: self._get_json("/v1/assets/ranked-seasons", "/v1/assets/ranked-seasons"),
            validator=_is_non_empty_dict_list,
        )
        return data

    async def _get_rank_distribution(self) -> list[dict[str, Any]]:
        data = await self._get_cached(
            "rank-distribution",
            CACHE_TTL_RANK_DISTRIBUTION_S,
            lambda: self._get_json(
                "/v1/players/rank/distribution",
                "/v1/players/rank/distribution",
            ),
            validator=_is_valid_rank_distribution,
        )
        return data

    async def _get_voice_index(
        self,
        heroes_list: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, tuple[tuple[str, str], ...]]:
        cached = getattr(self, "_voice_index", None)
        if cached is not None:
            return cached

        key = "voice-index"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> dict[str, tuple[tuple[str, str], ...]]:
                try:
                    resolved_heroes = heroes_list
                    if resolved_heroes is None:
                        resolved_heroes = await self._get_heroes()
                    hero_slugs = extract_hero_slugs(resolved_heroes)
                    sounds = await self._get_json(
                        "/v1/assets/sounds",
                        "/v1/assets/sounds",
                        timeout=VOICE_CATALOG_TIMEOUT_S,
                    )
                    if not isinstance(sounds, Mapping) or not isinstance(sounds.get("vo"), Mapping):
                        raise DeadlockAPIError(
                            "Received an invalid response from the Deadlock API.",
                            retryable=True,
                        )
                    index = build_voice_index(
                        sounds,
                        hero_slugs,
                        url_validator=lambda url: _allowed_image_url(url, _RANK_IMAGE_HOSTS)
                        is not None,
                    )
                    if not index:
                        raise DeadlockAPIError(
                            "Received an empty or invalid response from the Deadlock API.",
                            retryable=True,
                        )
                    self._voice_index = index
                    return index
                finally:
                    self._inflight.pop(key, None)

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _get_voice_transcripts(self) -> dict[str, dict[str, str]]:
        cached = getattr(self, "_voice_transcripts", None)
        if cached is not None:
            return cached

        key = "voice-transcripts"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> dict[str, dict[str, str]]:
                try:
                    index = await asyncio.to_thread(
                        load_transcript_index,
                        VOICE_TRANSCRIPTS_PATH,
                    )
                    self._voice_transcripts = index
                    return index
                finally:
                    self._inflight.pop(key, None)

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    @staticmethod
    def _hero_display_name_for_slug(
        heroes_list: Sequence[dict[str, Any]],
        hero_slug: str,
    ) -> str:
        fallback_name: str | None = None
        for item in heroes_list:
            if not isinstance(item, dict):
                continue
            if hero_slug_from_class_name(item.get("class_name")) != hero_slug:
                continue
            name = item.get("name")
            if isinstance(name, str) and name.strip():
                if item.get("disabled") is not True:
                    return name
                if fallback_name is None:
                    fallback_name = name
        return fallback_name or hero_slug.replace("_", " ").title()

    async def _resolve_hero_query(
        self,
        interaction: discord.Interaction,
        query: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, str]] | None:
        """Fetch heroes, resolve a user hero query, or send an unknown/ambiguous reply."""
        heroes_list = await self._get_heroes()
        heroes_by_lower: dict[str, dict[str, Any]] = {}
        hero_names_by_id: dict[int, str] = {}
        hero_names: list[str] = []
        for item in heroes_list:
            if (
                isinstance(item, dict)
                and isinstance(item.get("id"), int)
                and not isinstance(item.get("id"), bool)
                and isinstance(item.get("name"), str)
            ):
                hero_names_by_id[item["id"]] = item["name"]
                if item.get("disabled") is True:
                    continue
                heroes_by_lower[item["name"].casefold()] = item
                hero_names.append(item["name"])

        matched_name, suggestions = resolve_hero_name(query, hero_names)
        if matched_name is None:
            safe_query = sanitize_display_text(query, max_len=64)
            if suggestions:
                safe_suggestions = [sanitize_display_text(s) for s in suggestions]
                await interaction.followup.send(
                    f'Unknown or ambiguous hero "{safe_query}". Did you mean: {", ".join(safe_suggestions)}?',
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            else:
                await interaction.followup.send(
                    f'Could not find a hero matching "{safe_query}".',
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            return None

        return (heroes_by_lower[matched_name.casefold()], heroes_list, hero_names_by_id)

    def _utc_now(self) -> int:
        return int(time.time())

    async def _fetch_steam_metadata(
        self,
        account_id: int,
    ) -> tuple[str | None, int | None, str | None]:
        search_rows = await self._get_json(
            "/v1/players/steam-search",
            "/v1/players/steam-search",
            params={
                "search_query": str(account_id),
                "limit": "5",
                "min_matches_played_last_30d": "0",
            },
        )
        if isinstance(search_rows, list):
            for row in search_rows:
                if isinstance(row, dict) and row.get("account_id") == account_id:
                    raw_name = row.get("personaname")
                    persona = (
                        raw_name.strip()
                        if isinstance(raw_name, str) and raw_name.strip()
                        else None
                    )
                    raw_30d = row.get("matches_played_last_30d")
                    m30 = (
                        raw_30d
                        if isinstance(raw_30d, int) and not isinstance(raw_30d, bool)
                        else None
                    )
                    return (persona, m30, _steam_avatar_url(row))
        return (None, None, None)

    async def _fetch_player_rank(self, account_id: int) -> dict[str, Any] | None:
        try:
            data = await self._get_json(
                "/v1/players/{account_id}/rank",
                f"/v1/players/{account_id}/rank",
            )
            return data if isinstance(data, dict) else None
        except DeadlockNotFoundError:
            return None

    async def _fetch_match_history(self, account_id: int) -> list[dict[str, Any]]:
        try:
            data = await self._get_json(
                "/v1/players/{account_id}/match-history",
                f"/v1/players/{account_id}/match-history",
            )
            return data if isinstance(data, list) else []
        except DeadlockNotFoundError:
            return []

    async def _get_match_metadata(self, match_id: int) -> dict[str, Any]:
        now = time.monotonic()
        cached = self._match_metadata_cache.get(match_id)
        if cached is not None:
            if cached[0] > now:
                self._match_metadata_cache.move_to_end(match_id)
                return cached[1]
            self._match_metadata_cache.pop(match_id, None)

        key = f"match-metadata:{match_id}"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> dict[str, Any]:
                try:
                    data = await self._get_json(
                        "/v1/matches/{match_id}/metadata",
                        f"/v1/matches/{match_id}/metadata",
                    )
                    if not isinstance(data, dict) or not isinstance(data.get("match_info"), dict):
                        raise DeadlockAPIError(
                            "Received an empty or invalid response from the Deadlock API.",
                            retryable=True,
                        )
                finally:
                    self._inflight.pop(key, None)

                trimmed = _trim_match_metadata(data)
                _cache_lru_put(
                    self._match_metadata_cache,
                    match_id,
                    trimmed,
                    ttl_s=CACHE_TTL_MATCH_METADATA_S,
                    max_entries=MATCH_METADATA_CACHE_MAX_ENTRIES,
                )
                return trimmed

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _get_hero_icon(self, hero_id: int, icon_url: str | None) -> bytes | None:
        now = time.monotonic()
        cached = self._hero_icon_cache.get(hero_id)
        if cached is not None:
            if cached[0] > now:
                self._hero_icon_cache.move_to_end(hero_id)
                return cached[1]
            self._hero_icon_cache.pop(hero_id, None)

        safe_url = _validate_image_fetch_url(icon_url, allowed_hosts=_RANK_IMAGE_HOSTS)
        if safe_url is None:
            return None

        key = f"hero-icon:{hero_id}"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> bytes | None:
                try:
                    raw = await self._fetch_image_bytes(
                        safe_url,
                        allowed_hosts=_RANK_IMAGE_HOSTS,
                    )
                finally:
                    self._inflight.pop(key, None)
                if raw:
                    _cache_lru_put(
                        self._hero_icon_cache,
                        hero_id,
                        raw,
                        ttl_s=CACHE_TTL_HERO_ICON_S,
                        max_entries=HERO_ICON_CACHE_MAX_ENTRIES,
                    )
                return raw

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _get_item_icon(self, item_id: int, icon_url: str | None) -> bytes | None:
        now = time.monotonic()
        cached = self._item_icon_cache.get(item_id)
        if cached is not None:
            if cached[0] > now:
                self._item_icon_cache.move_to_end(item_id)
                return cached[1]
            self._item_icon_cache.pop(item_id, None)

        safe_url = _validate_image_fetch_url(icon_url, allowed_hosts=_RANK_IMAGE_HOSTS)
        if safe_url is None:
            return None

        key = f"item-icon:{item_id}"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> bytes | None:
                try:
                    raw = await self._fetch_image_bytes(
                        safe_url,
                        allowed_hosts=_RANK_IMAGE_HOSTS,
                    )
                finally:
                    self._inflight.pop(key, None)
                if raw:
                    _cache_lru_put(
                        self._item_icon_cache,
                        item_id,
                        raw,
                        ttl_s=CACHE_TTL_ITEM_ICON_S,
                        max_entries=ITEM_ICON_CACHE_MAX_ENTRIES,
                    )
                return raw

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _get_patron_icon(self, team_id: int, icon_url: str | None) -> bytes | None:
        now = time.monotonic()
        cached = self._patron_icon_cache.get(team_id)
        if cached is not None:
            if cached[0] > now:
                return cached[1]
            self._patron_icon_cache.pop(team_id, None)

        safe_url = _validate_image_fetch_url(icon_url, allowed_hosts=_RANK_IMAGE_HOSTS)
        if safe_url is None:
            return None

        key = f"patron-icon:{team_id}"
        task = self._inflight.get(key)
        if task is None:
            async def _runner() -> bytes | None:
                try:
                    raw = await self._fetch_image_bytes(
                        safe_url,
                        allowed_hosts=_RANK_IMAGE_HOSTS,
                    )
                finally:
                    self._inflight.pop(key, None)
                if raw:
                    self._patron_icon_cache[team_id] = (
                        time.monotonic() + CACHE_TTL_PATRON_ICON_S,
                        raw,
                    )
                return raw

            task = asyncio.create_task(_runner())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def _fetch_steam_profiles(
        self,
        account_ids: Sequence[int],
    ) -> tuple[dict[int, str], dict[int, str]]:
        unique_ids = list(
            dict.fromkeys(
                aid for aid in account_ids if _is_int(aid) and 0 < aid <= MAX_ACCOUNT_ID
            )
        )
        if not unique_ids:
            return {}, {}
        try:
            rows = await self._get_json(
                "/v1/players/steam",
                "/v1/players/steam",
                params=[("account_ids", str(aid)) for aid in unique_ids],
            )
        except DeadlockNotFoundError:
            return {}, {}
        except DeadlockAPIError as exc:
            logger.warning(
                "deadlock_steam_batch_failed status=%s",
                exc.status,
            )
            return {}, {}

        names: dict[int, str] = {}
        avatars: dict[int, str] = {}
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                aid = row.get("account_id")
                if not _is_int(aid):
                    continue
                cleaned = _plain_author_name(row.get("personaname"))
                if cleaned:
                    names[aid] = cleaned
                avatar = _steam_avatar_url(row, prefer_full=True)
                if avatar:
                    avatars[aid] = avatar
        return names, avatars

    async def _resolve_player_query(
        self,
        interaction: discord.Interaction,
        player: str | None,
        *,
        usage_command: str,
    ) -> _ResolvedPlayer | None:
        if player is None or not player.strip():
            await interaction.followup.send(
                f"Usage: `/dl {usage_command} <player>`. Pass a Steam name, 1-10 digit account ID, or 17-digit SteamID64.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return None

        query = player.strip()
        try:
            account_id = parse_account_id(query)
        except InvalidAccountIDError:
            safe_query = sanitize_display_text(query, max_len=64)
            await interaction.followup.send(
                f'Invalid Steam account ID "{safe_query}". Pass a 1-10 digit account ID (up to {MAX_ACCOUNT_ID}), a 17-digit SteamID64, or a Steam name.',
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return None

        if account_id is not None:
            return _ResolvedPlayer(account_id=account_id, numeric_lookup=True)

        try:
            search_rows = await self._get_json(
                "/v1/players/steam-search",
                "/v1/players/steam-search",
                params={"search_query": query, "limit": "5"},
            )
        except DeadlockNotFoundError:
            search_rows = []

        rows = [r for r in search_rows if isinstance(r, dict)] if isinstance(search_rows, list) else []
        if not rows:
            await interaction.followup.send(
                "No Steam player found for that query. Try another Steam name or a 17-digit SteamID64.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return None

        exact = [
            r
            for r in rows
            if isinstance(r.get("personaname"), str)
            and r["personaname"].strip().casefold() == query.casefold()
        ]
        chosen: dict[str, Any] | None = None
        if len(exact) == 1:
            chosen = exact[0]
        elif len(rows) == 1:
            chosen = rows[0]

        if chosen is None:
            lines = ["Multiple players matched. Please refine your Steam name or pass an account ID:"]
            for row in rows[:3]:
                name = sanitize_display_text(
                    str(row.get("personaname") or "Unknown"),
                    max_len=64,
                )
                raw_row_aid = row.get("account_id")
                aid_text = (
                    f"`{raw_row_aid}`"
                    if isinstance(raw_row_aid, int) and not isinstance(raw_row_aid, bool)
                    else sanitize_display_text(str(raw_row_aid or "?"), max_len=32)
                )
                m30 = row.get("matches_played_last_30d")
                m30_text = (
                    f"{m30} matches (30d)"
                    if isinstance(m30, int) and not isinstance(m30, bool)
                    else "30d unknown"
                )
                lines.append(f"- **{name}** (ID {aid_text}, {m30_text})")
            await interaction.followup.send(
                _truncate("\n".join(lines), 1900),
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return None

        raw_aid = chosen.get("account_id")
        if not isinstance(raw_aid, int) or isinstance(raw_aid, bool):
            await interaction.followup.send(
                "Could not read an account ID for that player. Try a 17-digit SteamID64.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return None

        raw_name = chosen.get("personaname")
        persona_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
        raw_30d = chosen.get("matches_played_last_30d")
        matches_30d = raw_30d if isinstance(raw_30d, int) and not isinstance(raw_30d, bool) else None
        avatar_url = _steam_avatar_url(chosen)
        return _ResolvedPlayer(
            account_id=raw_aid,
            numeric_lookup=False,
            persona_name=persona_name,
            matches_30d=matches_30d,
            avatar_url=avatar_url,
        )

    async def _fetch_image_bytes(
        self,
        url: str | None,
        *,
        allowed_hosts: frozenset[str] | None = None,
        allow_steam_avatar: bool = False,
    ) -> bytes | None:
        safe_url = _validate_image_fetch_url(
            url,
            allowed_hosts=allowed_hosts,
            allow_steam_avatar=allow_steam_avatar,
        )
        if safe_url is None:
            return None

        session = getattr(self, "_image_session", None)
        if session is None or session.closed:
            return None

        req_timeout = aiohttp.ClientTimeout(total=CARD_IMAGE_TIMEOUT_S)
        try:
            async with session.get(
                safe_url,
                timeout=req_timeout,
                allow_redirects=False,
            ) as resp:
                if resp.status != 200:
                    return None
                raw_len = resp.headers.get("Content-Length")
                if raw_len is not None:
                    try:
                        if int(raw_len) > CARD_IMAGE_MAX_BYTES:
                            return None
                    except ValueError:
                        pass
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.content.iter_chunked(65536):
                    total += len(chunk)
                    if total > CARD_IMAGE_MAX_BYTES:
                        return None
                    chunks.append(chunk)
                return b"".join(chunks) if chunks else None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None

    async def _get_profile_card_png(
        self,
        *,
        account_id: int,
        season_id: int | None,
        card_data: ProfileCardData,
        avatar_url: str | None,
        emblem_url: str | None,
        recent_hero_ids: Sequence[int | None] = (),
        recent_hero_icon_urls: Sequence[str | None] = (),
    ) -> bytes:
        row_icon_urls: list[str | None] = []
        for idx, match in enumerate(card_data.recent_matches[:5]):
            if match.hero_icon_png is not None:
                row_icon_urls.append(None)
            elif idx < len(recent_hero_icon_urls):
                row_icon_urls.append(
                    _validate_image_fetch_url(
                        recent_hero_icon_urls[idx],
                        allowed_hosts=_RANK_IMAGE_HOSTS,
                    )
                )
            else:
                row_icon_urls.append(None)

        digest = _profile_card_input_digest(
            card_data,
            avatar_url=avatar_url,
            emblem_url=emblem_url,
            recent_hero_ids=tuple(recent_hero_ids[:5]),
            recent_hero_icon_urls=tuple(row_icon_urls),
        )
        cache_key = (account_id, season_id, digest)

        async with _profile_card_cache_lock:
            now_mono = time.monotonic()
            cached = _profile_card_cache.get(cache_key)
            if cached is not None:
                if cached[0] > now_mono:
                    _profile_card_cache.move_to_end(cache_key)
                    return cached[1]
                _profile_card_cache.pop(cache_key, None)

            task = _profile_card_inflight.get(cache_key)
            if task is None or task.done():
                async def _render_once() -> bytes:
                    try:
                        unique_icon_urls = list(
                            dict.fromkeys(url for url in row_icon_urls if url is not None)
                        )
                        fetched = await asyncio.gather(
                            self._fetch_image_bytes(avatar_url, allow_steam_avatar=True),
                            self._fetch_image_bytes(emblem_url, allowed_hosts=_RANK_IMAGE_HOSTS),
                            *(
                                self._fetch_image_bytes(url, allowed_hosts=_RANK_IMAGE_HOSTS)
                                for url in unique_icon_urls
                            ),
                            return_exceptions=True,
                        )
                        for result in fetched:
                            if isinstance(result, BaseException) and not isinstance(result, Exception):
                                raise result
                        avatar_bytes = fetched[0] if isinstance(fetched[0], bytes) else None
                        emblem_bytes = fetched[1] if isinstance(fetched[1], bytes) else None
                        icon_bytes_by_url = {
                            url: (result if isinstance(result, bytes) else None)
                            for url, result in zip(unique_icon_urls, fetched[2:])
                        }

                        if any(icon_bytes_by_url.values()):
                            updated_matches = tuple(
                                replace(
                                    match,
                                    hero_icon_png=(
                                        match.hero_icon_png
                                        if match.hero_icon_png is not None
                                        else (
                                            icon_bytes_by_url.get(row_icon_urls[idx])
                                            if idx < len(row_icon_urls) and row_icon_urls[idx] is not None
                                            else None
                                        )
                                    ),
                                )
                                for idx, match in enumerate(card_data.recent_matches)
                            )
                            render_data = replace(card_data, recent_matches=updated_matches)
                        else:
                            render_data = card_data

                        png = await asyncio.to_thread(
                            render_profile_card,
                            render_data,
                            avatar_png=avatar_bytes,
                            emblem_png=emblem_bytes,
                        )

                        session = getattr(self, "_image_session", None)
                        has_image_session = session is not None and not session.closed
                        avatar_download_failed = (
                            has_image_session
                            and _validate_image_fetch_url(avatar_url, allow_steam_avatar=True) is not None
                            and avatar_bytes is None
                        )
                        emblem_download_failed = (
                            has_image_session
                            and _validate_image_fetch_url(emblem_url, allowed_hosts=_RANK_IMAGE_HOSTS) is not None
                            and emblem_bytes is None
                        )
                        hero_icon_download_failed = has_image_session and any(
                            icon_bytes_by_url.get(url) is None for url in unique_icon_urls
                        )

                        if not (
                            avatar_download_failed
                            or emblem_download_failed
                            or hero_icon_download_failed
                        ):
                            async with _profile_card_cache_lock:
                                expires_at = time.monotonic() + CACHE_TTL_PROFILE_CARD_S
                                _profile_card_cache[cache_key] = (expires_at, png)
                                _profile_card_cache.move_to_end(cache_key)
                                while len(_profile_card_cache) > PROFILE_CARD_CACHE_MAX_ENTRIES:
                                    _profile_card_cache.popitem(last=False)

                        return png
                    finally:
                        if _profile_card_inflight.get(cache_key) is task:
                            _profile_card_inflight.pop(cache_key, None)

                def _cleanup_done(done_task: asyncio.Task[bytes]) -> None:
                    if _profile_card_inflight.get(cache_key) is done_task:
                        _profile_card_inflight.pop(cache_key, None)
                    if not done_task.cancelled():
                        done_task.exception()

                task = asyncio.create_task(_render_once())
                task.add_done_callback(_cleanup_done)
                _profile_card_inflight[cache_key] = task

        return await asyncio.shield(task)

    async def _recover_ambiguous_card_upload(
        self,
        interaction: discord.Interaction,
        embed: discord.Embed,
        account_id: int,
        *,
        log_prefix: str = "deadlock_profile_card_upload",
    ) -> None:
        try:
            original = await interaction.original_response()
        except (discord.DiscordException, aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "%s_recovery_failed account_id=%s stage=fetch error_class=%s",
                log_prefix,
                account_id,
                type(exc).__name__,
            )
            return

        if getattr(original, "embeds", None) or getattr(original, "attachments", None):
            logger.warning(
                "%s_already_delivered account_id=%s",
                log_prefix,
                account_id,
            )
            return

        try:
            await interaction.edit_original_response(
                embed=embed,
                attachments=[],
                allowed_mentions=discord.AllowedMentions.none(),
            )
        except (discord.DiscordException, aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "%s_recovery_failed account_id=%s stage=edit error_class=%s",
                log_prefix,
                account_id,
                type(exc).__name__,
            )

    @dl.command(name="profile", description="Look up a Deadlock player's rank and recent matches")
    @app_commands.describe(player="Steam name, 1-10 digit account ID, or 17-digit SteamID64")
    async def profile(
        self,
        interaction: discord.Interaction,
        player: app_commands.Range[str, 1, 64] | None = None,
    ) -> None:
        await interaction.response.defer(thinking=True)

        try:
            resolved = await self._resolve_player_query(
                interaction,
                player,
                usage_command="profile",
            )
            if resolved is None:
                return

            account_id = resolved.account_id
            persona_name = resolved.persona_name
            matches_30d = resolved.matches_30d
            avatar_url = resolved.avatar_url
            numeric_lookup = resolved.numeric_lookup

            if numeric_lookup:
                (
                    rank_res,
                    history_res,
                    ranks_res,
                    heroes_res,
                    seasons_res,
                    dist_res,
                    meta_res,
                ) = await asyncio.gather(
                    self._fetch_player_rank(account_id),
                    self._fetch_match_history(account_id),
                    self._get_ranks(),
                    self._get_heroes(),
                    self._get_ranked_seasons(),
                    self._get_rank_distribution(),
                    self._fetch_steam_metadata(account_id),
                    return_exceptions=True,
                )
                if not isinstance(meta_res, BaseException):
                    persona_name, matches_30d, avatar_url = meta_res
                elif not isinstance(meta_res, DeadlockAPIError):
                    raise meta_res
            else:
                (
                    rank_res,
                    history_res,
                    ranks_res,
                    heroes_res,
                    seasons_res,
                    dist_res,
                ) = await asyncio.gather(
                    self._fetch_player_rank(account_id),
                    self._fetch_match_history(account_id),
                    self._get_ranks(),
                    self._get_heroes(),
                    self._get_ranked_seasons(),
                    self._get_rank_distribution(),
                    return_exceptions=True,
                )

            for res in (rank_res, history_res, ranks_res, heroes_res):
                if isinstance(res, BaseException):
                    raise res

            seasons_data: Any = None
            if isinstance(seasons_res, DeadlockAPIError):
                seasons_data = None
            elif isinstance(seasons_res, BaseException):
                raise seasons_res
            else:
                seasons_data = seasons_res

            distribution_data: Any = None
            if isinstance(dist_res, DeadlockAPIError):
                distribution_data = None
            elif isinstance(dist_res, BaseException):
                raise dist_res
            else:
                distribution_data = dist_res

            rank_data = rank_res
            match_history = history_res
            ranks_map = ranks_res
            heroes_list = heroes_res
        except DeadlockAPIError as exc:
            await interaction.followup.send(
                exc.user_message,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        now = self._utc_now()
        active_season = select_active_season(seasons_data, now) if seasons_data is not None else None
        history_stats = aggregate_profile_history(match_history, active_season, now)

        hero_names_by_id = {
            h["id"]: h["name"]
            for h in heroes_list
            if isinstance(h, dict)
            and isinstance(h.get("id"), int)
            and not isinstance(h.get("id"), bool)
            and isinstance(h.get("name"), str)
        }
        hero_icons_by_id: dict[int, str] = {}
        for h in heroes_list:
            if isinstance(h, dict) and _is_int(h.get("id")):
                icon_url = hero_icon_url(h)
                if icon_url is not None:
                    hero_icons_by_id[h["id"]] = icon_url

        badge = rank_data.get("badge") if isinstance(rank_data, dict) else None
        if not (_is_int(badge) and badge > 0):
            fallback_badge = history_stats.chart_points[-1][1] if history_stats.chart_points else None
            if fallback_badge is not None:
                badge = fallback_badge
        badge_image: str | None = None
        card_tier: int | None = None
        card_subrank: int | None = None
        card_rank_label = "Unranked"
        if _is_int(badge) and badge > 0:
            raw_tier = rank_data.get("rank") if isinstance(rank_data, dict) else None
            raw_subrank = rank_data.get("subrank") if isinstance(rank_data, dict) else None
            tier, subrank = resolve_badge_tier(badge, raw_tier, raw_subrank)
            tier_info = ranks_map.get(tier, {})
            raw_tier_name = str(tier_info.get("name") or f"Tier {tier}")
            tier_name = sanitize_display_text(
                raw_tier_name,
                max_len=64,
            )
            roman = roman_subrank(subrank)
            rank_label = f"{tier_name} {roman}".strip()
            rank_text = f"**{rank_label}**"
            badge_image = rank_image_url(ranks_map, tier, subrank)
            card_tier = tier
            card_subrank = subrank
            plain_tier_name = _plain_author_name(raw_tier_name) or f"Tier {tier}"
            card_rank_label = f"{plain_tier_name} {roman}".strip()
        else:
            rank_text = "**Unranked**"
            if _is_int(badge) and badge == 0:
                card_tier = 0
                card_subrank = 0

        sorted_history = sort_match_history(match_history)
        delta = _extract_ranked_delta(rank_data, sorted_history)
        top_pct = top_ranked_percent(badge, distribution_data)
        progress = subrank_progress(rank_data, active_season, now)

        desc_lines: list[str] = []
        if active_season is not None:
            season_name = sanitize_display_text(active_season.name, max_len=128)
            if season_name:
                desc_lines.append(season_name)

        rank_parts: list[str] = [rank_text]
        if active_season is not None:
            if history_stats.ranked_coverage == "unavailable":
                rank_parts.append("Ranked history unavailable")
            else:
                r_wins, r_losses = history_stats.ranked
                r_wr = format_winrate(r_wins, r_wins + r_losses)
                rank_parts.append(f"Ranked {r_wins} W / {r_losses} L ({r_wr})")
                if history_stats.ranked_coverage == "partial":
                    rank_parts.append("Partial history")

        if _is_int(delta):
            delta_text = "0" if delta == 0 else f"{delta:+d}"
            rank_parts.append(f"Last ranked {delta_text}")

        desc_lines.append(" · ".join(rank_parts))

        if top_pct is not None:
            pct_label = "<1%" if top_pct <= 0 else f"{top_pct}%"
            desc_lines.append(f"Top {pct_label} of recently ranked players")

        description = _truncate("\n".join(desc_lines), PROFILE_DESCRIPTION_LIMIT)

        embed = discord.Embed(
            description=description,
            color=discord.Color.blurple(),
        )
        author_name = _plain_author_name(persona_name) or f"account {account_id}"
        if avatar_url:
            embed.set_author(name=author_name, icon_url=avatar_url)
        else:
            embed.set_author(name=author_name)
        if badge_image:
            embed.set_thumbnail(url=badge_image)

        if progress is not None:
            current_xp, cap_xp = progress
            filled = (10 * current_xp) // cap_xp
            bar = "#" * filled + "-" * (10 - filled)
            embed.add_field(
                name="Next subrank",
                value=f"`[{bar}]` {current_xp} / {cap_xp}",
                inline=False,
            )

        def _format_mode_line(label: str, record: tuple[int, int]) -> str:
            wins, losses = record
            total = wins + losses
            if total <= 0:
                return f"{label} · No scored matches"
            return f"{label} · {wins} W / {losses} L ({format_winrate(wins, total)})"

        modes_value = "\n".join(
            (
                _format_mode_line("Normal", history_stats.normal),
                _format_mode_line("Street Brawl", history_stats.street_brawl),
            )
        )
        embed.add_field(
            name="Modes (recorded history)",
            value=modes_value,
            inline=False,
        )

        recent_rows = sorted_history[:5]
        if recent_rows:
            match_lines: list[str] = []
            for row in recent_rows:
                hero_id = row.get("hero_id")
                raw_hero = hero_names_by_id.get(
                    hero_id,
                    f"Hero #{hero_id}" if hero_id is not None else "Unknown",
                )
                hero_name = sanitize_display_text(raw_hero)
                outcome = _format_match_outcome(row)
                kills = row.get("player_kills")
                deaths = row.get("player_deaths")
                assists = row.get("player_assists")
                kda = (
                    f"{kills}/{deaths}/{assists}"
                    if kills is not None and deaths is not None and assists is not None
                    else "?/?/?"
                )
                net_worth = row.get("net_worth")
                nw_text = (
                    f"{net_worth:,}"
                    if isinstance(net_worth, int) and not isinstance(net_worth, bool)
                    else "?"
                )
                duration_s = row.get("match_duration_s")
                dur_text = (
                    format_duration(duration_s)
                    if isinstance(duration_s, int) and not isinstance(duration_s, bool)
                    else "?"
                )
                match_lines.append(f"{hero_name}  {outcome}  {kda}  {nw_text}  {dur_text}")
            recent_value = "\n".join(match_lines)
        else:
            recent_value = "No recent matches"

        embed.add_field(name="Recent matches", value=recent_value, inline=False)

        if isinstance(matches_30d, int) and not isinstance(matches_30d, bool):
            embed.add_field(name="Last 30 days", value=f"{matches_30d} matches", inline=False)

        _clamp_embed(embed)

        if active_season is not None and history_stats.ranked_coverage != "unavailable":
            card_ranked_wins, card_ranked_losses = history_stats.ranked
            card_ranked_coverage: str | None = history_stats.ranked_coverage
        else:
            card_ranked_wins, card_ranked_losses = None, None
            card_ranked_coverage = "unavailable"

        card_tier_labels: dict[int, str] = {}
        if isinstance(ranks_map, dict):
            for rank_tier in sorted(t for t in ranks_map if _is_int(t)):
                entry = ranks_map.get(rank_tier)
                if not isinstance(entry, dict):
                    continue
                cleaned_tier_name = _plain_author_name(entry.get("name"))
                if cleaned_tier_name:
                    card_tier_labels[rank_tier] = cleaned_tier_name

        card_recent_matches: list[RecentMatch] = []
        recent_hero_ids: list[int | None] = []
        recent_hero_icon_urls: list[str | None] = []
        for row in recent_rows:
            hero_id = row.get("hero_id")
            valid_hero_id = hero_id if _is_int(hero_id) else None
            recent_hero_ids.append(valid_hero_id)
            recent_hero_icon_urls.append(
                hero_icons_by_id.get(valid_hero_id) if valid_hero_id is not None else None
            )
            raw_card_hero = hero_names_by_id.get(
                hero_id,
                f"Hero #{hero_id}" if _is_int(hero_id) else None,
            )
            card_hero_name = _plain_author_name(raw_card_hero) or "unknown"
            outcome = _format_match_outcome(row)
            won: bool | None = True if outcome == "W" else (False if outcome == "L" else None)
            kills = row.get("player_kills")
            deaths = row.get("player_deaths")
            assists = row.get("player_assists")
            net_worth = row.get("net_worth")
            duration_s = row.get("match_duration_s")
            card_recent_matches.append(
                RecentMatch(
                    hero_name=card_hero_name,
                    won=won,
                    kills=kills if _is_int(kills) and kills >= 0 else None,
                    deaths=deaths if _is_int(deaths) and deaths >= 0 else None,
                    assists=assists if _is_int(assists) and assists >= 0 else None,
                    net_worth=net_worth if _is_int(net_worth) and net_worth >= 0 else None,
                    duration_s=duration_s if _is_int(duration_s) and duration_s >= 0 else None,
                )
            )

        card_data = ProfileCardData(
            player_name=author_name,
            account_id=account_id,
            season_name=_plain_author_name(active_season.name) if active_season is not None else None,
            tier=card_tier,
            subrank=card_subrank,
            rank_label=card_rank_label,
            top_percent=top_pct,
            ranked_wins=card_ranked_wins,
            ranked_losses=card_ranked_losses,
            ranked_coverage=card_ranked_coverage,
            ranked_delta=delta if _is_int(delta) else None,
            subrank_current_xp=progress[0] if progress is not None else None,
            subrank_cap_xp=progress[1] if progress is not None else None,
            normal_wins=history_stats.normal[0],
            normal_losses=history_stats.normal[1],
            street_brawl_wins=history_stats.street_brawl[0],
            street_brawl_losses=history_stats.street_brawl[1],
            chart_points=history_stats.chart_points,
            tier_labels=MappingProxyType(card_tier_labels),
            recent_matches=tuple(card_recent_matches),
            matches_last_30d=(
                matches_30d if _is_int(matches_30d) and matches_30d >= 0 else None
            ),
        )

        card_png: bytes | None = None
        try:
            card_png = await self._get_profile_card_png(
                account_id=account_id,
                season_id=active_season.interval if active_season is not None else None,
                card_data=card_data,
                avatar_url=avatar_url,
                emblem_url=badge_image,
                recent_hero_ids=tuple(recent_hero_ids),
                recent_hero_icon_urls=tuple(recent_hero_icon_urls),
            )
        except Exception as exc:
            logger.warning(
                "deadlock_profile_card_failed account_id=%s error_class=%s",
                account_id,
                type(exc).__name__,
            )

        if card_png:
            try:
                await interaction.followup.send(
                    file=discord.File(io.BytesIO(card_png), filename="profile.png"),
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return
            except discord.DiscordServerError as exc:
                logger.warning(
                    "deadlock_profile_card_upload_failed account_id=%s error_class=%s",
                    account_id,
                    type(exc).__name__,
                )
                await self._recover_ambiguous_card_upload(
                    interaction,
                    embed,
                    account_id,
                    log_prefix="deadlock_profile_card_upload",
                )
                return
            except (discord.HTTPException, aiohttp.ClientConnectorError) as exc:
                logger.warning(
                    "deadlock_profile_card_upload_failed account_id=%s error_class=%s",
                    account_id,
                    type(exc).__name__,
                )
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                logger.warning(
                    "deadlock_profile_card_upload_failed account_id=%s error_class=%s",
                    account_id,
                    type(exc).__name__,
                )
                await self._recover_ambiguous_card_upload(
                    interaction,
                    embed,
                    account_id,
                    log_prefix="deadlock_profile_card_upload",
                )
                return

        await interaction.followup.send(
            embed=embed,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    @dl.command(name="last", description="Show a player's newest Deadlock match result")
    @app_commands.describe(player="Steam name, 1-10 digit account ID, or 17-digit SteamID64")
    async def last(
        self,
        interaction: discord.Interaction,
        player: app_commands.Range[str, 1, 64] | None = None,
    ) -> None:
        await interaction.response.defer(thinking=True)

        try:
            resolved = await self._resolve_player_query(
                interaction,
                player,
                usage_command="last",
            )
            if resolved is None:
                return

            account_id = resolved.account_id
            history_res, heroes_res, items_res, ranks_res, npc_units_res = await asyncio.gather(
                self._fetch_match_history(account_id),
                self._get_heroes(),
                self._get_items(),
                self._get_ranks(),
                self._get_npc_units(),
                return_exceptions=True,
            )
            for res in (history_res, heroes_res):
                if isinstance(res, BaseException):
                    raise res

            if isinstance(items_res, DeadlockAPIError):
                logger.warning("deadlock_items_fetch_failed status=%s", items_res.status)
                items_by_id: dict[int, dict[str, Any]] = {}
            elif isinstance(items_res, BaseException):
                raise items_res
            else:
                items_by_id = items_res

            if isinstance(ranks_res, DeadlockAPIError):
                logger.warning("deadlock_ranks_fetch_failed status=%s", ranks_res.status)
                ranks_map: dict[int, dict[str, Any]] = {}
            elif isinstance(ranks_res, BaseException):
                raise ranks_res
            else:
                ranks_map = ranks_res

            if isinstance(npc_units_res, DeadlockAPIError):
                logger.warning("deadlock_npc_units_fetch_failed status=%s", npc_units_res.status)
                patron_urls: tuple[str | None, str | None] = (None, None)
            elif isinstance(npc_units_res, BaseException):
                if not isinstance(npc_units_res, Exception):
                    raise npc_units_res
                logger.warning(
                    "deadlock_npc_units_fetch_failed error=%s",
                    type(npc_units_res).__name__,
                )
                patron_urls = (None, None)
            else:
                patron_urls = patron_icon_urls(npc_units_res)

            match_history = history_res
            heroes_list = heroes_res
            sorted_history = sort_match_history(match_history)
            newest_row = next(
                (
                    row
                    for row in sorted_history
                    if _is_int(row.get("match_id")) and row["match_id"] > 0
                ),
                None,
            )
            if newest_row is None:
                display_name = (
                    sanitize_display_text(resolved.persona_name, max_len=64)
                    if resolved.persona_name
                    else f"account {account_id}"
                )
                await interaction.followup.send(
                    f"No matches found for {display_name}.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            match_id = newest_row["match_id"]
            try:
                metadata = await self._get_match_metadata(match_id)
            except DeadlockNotFoundError:
                logger.info(
                    "deadlock_match_metadata_not_found account_id=%s match_id=%s",
                    account_id,
                    match_id,
                )
                hero_names_by_id = {
                    h["id"]: h["name"]
                    for h in heroes_list
                    if isinstance(h, dict)
                    and _is_int(h.get("id"))
                    and isinstance(h.get("name"), str)
                }
                newest_hid = (
                    newest_row.get("hero_id") if _is_int(newest_row.get("hero_id")) else None
                )
                fallback_hero_raw = hero_names_by_id.get(
                    newest_hid,
                    f"Hero #{newest_hid}" if newest_hid is not None else None,
                )
                player_team = (
                    newest_row.get("player_team")
                    if _is_int(newest_row.get("player_team"))
                    else None
                )
                fallback_embed = _build_last_match_fallback_embed(
                    player_name=_plain_author_name(resolved.persona_name) or f"account {account_id}",
                    hero_name=_plain_author_name(fallback_hero_raw),
                    victory=_player_won_from_row(newest_row),
                    kills=_nonneg_int(newest_row.get("player_kills")),
                    deaths=_nonneg_int(newest_row.get("player_deaths")),
                    assists=_nonneg_int(newest_row.get("player_assists")),
                    net_worth=_nonneg_int(newest_row.get("net_worth")),
                    duration_s=_nonneg_int(newest_row.get("match_duration_s")),
                    your_team_souls=None,
                    enemy_team_souls=None,
                    match_id=match_id,
                    game_mode=(
                        newest_row.get("game_mode")
                        if _is_int(newest_row.get("game_mode"))
                        else None
                    ),
                    match_mode=(
                        newest_row.get("match_mode")
                        if _is_int(newest_row.get("match_mode"))
                        else None
                    ),
                    player_team=player_team,
                )
                await interaction.followup.send(
                    embed=fallback_embed,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return
        except DeadlockAPIError as exc:
            await interaction.followup.send(
                exc.user_message,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        match_info = metadata["match_info"]
        raw_players = match_info.get("players")
        valid_players = (
            [p for p in raw_players if isinstance(p, dict)]
            if isinstance(raw_players, list)
            else []
        )

        hero_names_by_id = {
            h["id"]: h["name"]
            for h in heroes_list
            if isinstance(h, dict)
            and _is_int(h.get("id"))
            and isinstance(h.get("name"), str)
        }
        hero_icons_by_id: dict[int, str] = {}
        for h in heroes_list:
            if isinstance(h, dict) and _is_int(h.get("id")):
                icon_url = hero_icon_url(h)
                if icon_url is not None:
                    hero_icons_by_id[h["id"]] = icon_url

        queried_raw_player = next(
            (p for p in valid_players if p.get("account_id") == account_id),
            None,
        )
        queried_stats = extract_queried_player_stats(queried_raw_player)
        final_build_items = extract_final_build_items(
            queried_raw_player.get("items") if isinstance(queried_raw_player, dict) else None,
            items_by_id,
        )
        unique_item_urls: list[tuple[int, str | None]] = []
        seen_item_ids: set[int] = set()
        for build_item in final_build_items:
            if build_item.item_id not in seen_item_ids:
                seen_item_ids.add(build_item.item_id)
                unique_item_urls.append(
                    (build_item.item_id, item_icon_url(items_by_id.get(build_item.item_id)))
                )

        unique_account_ids = list(
            dict.fromkeys(
                aid
                for aid in (
                    *(p.get("account_id") for p in valid_players),
                    account_id,
                )
                if _is_int(aid) and 0 < aid <= MAX_ACCOUNT_ID
            )
        )
        unique_hero_ids = list(
            dict.fromkeys(
                hid
                for hid in (
                    *(p.get("hero_id") for p in valid_players),
                    newest_row.get("hero_id"),
                )
                if _is_int(hid)
            )
        )

        async def _fetch_steam_and_avatar() -> tuple[dict[int, str], bytes | None]:
            names, avatars = await self._fetch_steam_profiles(unique_account_ids)
            avatar_url = avatars.get(account_id) or resolved.avatar_url
            avatar_raw: bytes | None = None
            if avatar_url:
                avatar_raw = await self._fetch_image_bytes(
                    avatar_url,
                    allow_steam_avatar=True,
                )
            return names, avatar_raw

        prep_results = await asyncio.gather(
            _fetch_steam_and_avatar(),
            self._get_patron_icon(0, patron_urls[0]),
            self._get_patron_icon(1, patron_urls[1]),
            *(self._get_hero_icon(hid, hero_icons_by_id.get(hid)) for hid in unique_hero_ids),
            *(self._get_item_icon(iid, url) for iid, url in unique_item_urls),
            return_exceptions=True,
        )
        for res in prep_results:
            if isinstance(res, BaseException) and not isinstance(res, Exception):
                raise res

        steam_names: dict[int, str] = {}
        avatar_bytes: bytes | None = None
        if isinstance(prep_results[0], tuple) and len(prep_results[0]) == 2:
            raw_names, raw_avatar = prep_results[0]
            if isinstance(raw_names, dict):
                steam_names = raw_names
            if isinstance(raw_avatar, bytes):
                avatar_bytes = raw_avatar

        team0_icon_bytes = prep_results[1] if isinstance(prep_results[1], bytes) else None
        team1_icon_bytes = prep_results[2] if isinstance(prep_results[2], bytes) else None

        hero_offset = 3
        item_offset = hero_offset + len(unique_hero_ids)
        hero_icon_bytes: dict[int, bytes | None] = {
            hid: (res if isinstance(res, bytes) else None)
            for hid, res in zip(unique_hero_ids, prep_results[hero_offset:item_offset])
        }
        item_icon_bytes: dict[int, bytes | None] = {
            iid: (res if isinstance(res, bytes) else None)
            for (iid, _), res in zip(unique_item_urls, prep_results[item_offset:])
        }

        winning_team = (
            match_info.get("winning_team")
            if _is_int(match_info.get("winning_team"))
            else None
        )
        plain_resolved_name = _plain_author_name(resolved.persona_name)

        card_players: list[MatchPlayer] = []
        queried_card_player: MatchPlayer | None = None
        for row in valid_players:
            p_aid = row.get("account_id") if _is_int(row.get("account_id")) else None
            p_team = row.get("team") if _is_int(row.get("team")) else None
            p_hid = row.get("hero_id") if _is_int(row.get("hero_id")) else None
            raw_hero = hero_names_by_id.get(
                p_hid,
                f"Hero #{p_hid}" if p_hid is not None else None,
            )
            p_hero_name = _plain_author_name(raw_hero)
            is_queried = p_aid == account_id
            p_name = steam_names.get(p_aid) if p_aid is not None else None
            if p_name is None and is_queried and plain_resolved_name:
                p_name = plain_resolved_name

            raw_mvp = row.get("mvp_rank")
            p_mvp = raw_mvp if _is_int(raw_mvp) and raw_mvp in (1, 2, 3) else None
            p_player_damage, p_boss_damage, p_player_healing = extract_player_combat_stats(row)

            mp = MatchPlayer(
                account_id=p_aid,
                team=p_team,
                hero_name=p_hero_name,
                player_name=p_name,
                kills=_nonneg_int(row.get("kills")),
                deaths=_nonneg_int(row.get("deaths")),
                assists=_nonneg_int(row.get("assists")),
                net_worth=_nonneg_int(row.get("net_worth")),
                level=_nonneg_int(row.get("level")),
                won=_player_won_from_row(row, winning_team),
                is_queried=is_queried,
                icon_png=hero_icon_bytes.get(p_hid) if p_hid is not None else None,
                assigned_lane=_nonneg_int(row.get("assigned_lane")),
                player_slot=_nonneg_int(row.get("player_slot")),
                mvp_rank=p_mvp,
                player_damage=p_player_damage,
                boss_damage=p_boss_damage,
                player_healing=p_player_healing,
            )
            card_players.append(mp)
            if is_queried and queried_card_player is None:
                queried_card_player = mp

        queried_team: int | None = None
        if queried_card_player is not None and _is_int(queried_card_player.team):
            queried_team = queried_card_player.team
        elif _is_int(newest_row.get("player_team")):
            queried_team = newest_row["player_team"]

        victory: bool | None = (
            queried_card_player.won
            if queried_card_player is not None and isinstance(queried_card_player.won, bool)
            else _player_won_from_row(newest_row, winning_team)
        )

        duration_s = _nonneg_int(match_info.get("duration_s"))
        if duration_s is None:
            duration_s = _nonneg_int(newest_row.get("match_duration_s"))

        raw_start_time = match_info.get("start_time")
        if not (_is_int(raw_start_time) and raw_start_time > 0):
            raw_start_time = newest_row.get("start_time")
        start_time = raw_start_time if _is_int(raw_start_time) and raw_start_time > 0 else None

        game_mode = (
            match_info.get("game_mode")
            if _is_int(match_info.get("game_mode"))
            else (
                newest_row.get("game_mode")
                if _is_int(newest_row.get("game_mode"))
                else None
            )
        )
        match_mode = (
            match_info.get("match_mode")
            if _is_int(match_info.get("match_mode"))
            else (
                newest_row.get("match_mode")
                if _is_int(newest_row.get("match_mode"))
                else None
            )
        )

        newest_hid = newest_row.get("hero_id") if _is_int(newest_row.get("hero_id")) else None
        fallback_hero_raw = hero_names_by_id.get(
            newest_hid,
            f"Hero #{newest_hid}" if newest_hid is not None else None,
        )
        queried_hero_name = (
            queried_card_player.hero_name
            if queried_card_player is not None and queried_card_player.hero_name
            else _plain_author_name(fallback_hero_raw)
        )
        queried_player_name = (
            (queried_card_player.player_name if queried_card_player is not None else None)
            or steam_names.get(account_id)
            or plain_resolved_name
            or f"account {account_id}"
        )

        raw_rank_data = (
            queried_raw_player.get("player_rank_data")
            if isinstance(queried_raw_player, dict)
            else None
        )
        rank_change = extract_rank_change(raw_rank_data)
        initial_rank_label: str | None = None
        if isinstance(raw_rank_data, Mapping):
            init_badge = raw_rank_data.get("initial_display_rank")
            if _is_int(init_badge) and init_badge > 0:
                init_tier, init_subrank = decompose_badge(init_badge)
                tier_info = ranks_map.get(init_tier, {}) if isinstance(ranks_map, Mapping) else {}
                raw_tier_name = str(tier_info.get("name") or f"Tier {init_tier}")
                plain_tier_name = _plain_author_name(raw_tier_name) or f"Tier {init_tier}"
                roman = roman_subrank(init_subrank)
                initial_rank_label = f"{plain_tier_name} {roman}".strip()
            elif _is_int(init_badge) and init_badge == 0:
                initial_rank_label = "Unranked"

        soul_lead_series = compute_soul_lead_series(valid_players)
        death_times = extract_death_times(queried_raw_player)
        card_items = tuple(
            MatchItem(
                item_id=build_item.item_id,
                name=build_item.name,
                slot_type=build_item.slot_type,
                icon_png=item_icon_bytes.get(build_item.item_id),
            )
            for build_item in final_build_items
        )

        q_kills = (
            queried_card_player.kills
            if queried_card_player is not None and queried_card_player.kills is not None
            else _nonneg_int(newest_row.get("player_kills"))
        )
        q_deaths = (
            queried_card_player.deaths
            if queried_card_player is not None and queried_card_player.deaths is not None
            else _nonneg_int(newest_row.get("player_deaths"))
        )
        q_assists = (
            queried_card_player.assists
            if queried_card_player is not None and queried_card_player.assists is not None
            else _nonneg_int(newest_row.get("player_assists"))
        )
        q_souls = (
            queried_card_player.net_worth
            if queried_card_player is not None and queried_card_player.net_worth is not None
            else _nonneg_int(newest_row.get("net_worth"))
        )

        if queried_team is not None:
            your_team_nw = [
                p.net_worth
                for p in card_players
                if p.team == queried_team and _nonneg_int(p.net_worth) is not None
            ]
            enemy_team_nw = [
                p.net_worth
                for p in card_players
                if p.team != queried_team and _nonneg_int(p.net_worth) is not None
            ]
            your_team_souls = sum(your_team_nw) if your_team_nw else None
            enemy_team_souls = sum(enemy_team_nw) if enemy_team_nw else None
        else:
            your_team_souls = None
            enemy_team_souls = None

        card_data = MatchCardData(
            match_id=match_id,
            duration_s=duration_s,
            start_time=start_time,
            now=self._utc_now(),
            match_mode=match_mode,
            queried_team=queried_team,
            victory=victory,
            players=tuple(card_players),
            hero_name=queried_hero_name,
            queried_account_id=account_id,
            queried_player_name=queried_player_name,
            avatar_png=avatar_bytes,
            rank_change=rank_change,
            initial_rank_label=initial_rank_label,
            soul_lead_series=soul_lead_series,
            death_times=death_times,
            queried_stats=queried_stats,
            items=card_items,
            team0_icon_png=team0_icon_bytes,
            team1_icon_png=team1_icon_bytes,
        )

        caption = _format_last_match_caption(
            player_name=queried_player_name,
            victory=victory,
            kills=q_kills,
            deaths=q_deaths,
            assists=q_assists,
            net_worth=q_souls,
            duration_s=duration_s,
        )
        fallback_embed = _build_last_match_fallback_embed(
            player_name=queried_player_name,
            hero_name=queried_hero_name,
            victory=victory,
            kills=q_kills,
            deaths=q_deaths,
            assists=q_assists,
            net_worth=q_souls,
            duration_s=duration_s,
            your_team_souls=your_team_souls,
            enemy_team_souls=enemy_team_souls,
            match_id=match_id,
            game_mode=game_mode,
            match_mode=match_mode,
            player_team=queried_team,
        )

        card_png: bytes | None = None
        try:
            card_png = await asyncio.to_thread(render_match_card, card_data)
        except Exception as exc:
            logger.warning(
                "deadlock_match_card_failed account_id=%s match_id=%s error_class=%s",
                account_id,
                match_id,
                type(exc).__name__,
            )

        if card_png:
            try:
                await interaction.followup.send(
                    content=caption,
                    file=discord.File(io.BytesIO(card_png), filename=f"match_{match_id}.png"),
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return
            except discord.DiscordServerError as exc:
                logger.warning(
                    "deadlock_match_card_upload_failed account_id=%s match_id=%s error_class=%s",
                    account_id,
                    match_id,
                    type(exc).__name__,
                )
                await self._recover_ambiguous_card_upload(
                    interaction,
                    fallback_embed,
                    account_id,
                    log_prefix="deadlock_match_card_upload",
                )
                return
            except (discord.HTTPException, aiohttp.ClientConnectorError) as exc:
                logger.warning(
                    "deadlock_match_card_upload_failed account_id=%s match_id=%s error_class=%s",
                    account_id,
                    match_id,
                    type(exc).__name__,
                )
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                logger.warning(
                    "deadlock_match_card_upload_failed account_id=%s match_id=%s error_class=%s",
                    account_id,
                    match_id,
                    type(exc).__name__,
                )
                await self._recover_ambiguous_card_upload(
                    interaction,
                    fallback_embed,
                    account_id,
                    log_prefix="deadlock_match_card_upload",
                )
                return

        await interaction.followup.send(
            embed=fallback_embed,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    @dl.command(name="counter", description="Show hero matchup counters from Deadlock analytics")
    @app_commands.describe(hero="Deadlock hero name")
    async def counter(
        self,
        interaction: discord.Interaction,
        hero: app_commands.Range[str, 1, 32],
    ) -> None:
        await interaction.response.defer(thinking=True)

        query = hero.strip()
        if not query:
            await interaction.followup.send(
                "Please provide a hero name, e.g. `/dl counter Infernus`.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        try:
            resolved = await self._resolve_hero_query(interaction, query)
            if resolved is None:
                return
            target_hero, _heroes_list, hero_names_by_id = resolved
            counter_rows = await self._get_counter_stats()
        except DeadlockAPIError as exc:
            await interaction.followup.send(
                exc.user_message,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        target_id: int = target_hero["id"]
        target_name = sanitize_display_text(target_hero["name"])

        qualifying: list[dict[str, Any]] = []
        for row in counter_rows:
            if not isinstance(row, dict):
                continue
            if row.get("hero_id") != target_id or row.get("enemy_hero_id") == target_id:
                continue
            matches = row.get("matches_played")
            wins = row.get("wins")
            if (
                isinstance(matches, int)
                and not isinstance(matches, bool)
                and isinstance(wins, int)
                and not isinstance(wins, bool)
                and matches >= MIN_COUNTER_MATCHES
            ):
                qualifying.append(row)

        if not qualifying:
            await interaction.followup.send(
                f"No matchup data with at least {MIN_COUNTER_MATCHES} matches found for **{target_name}**.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        strong_rows, weak_rows = select_counter_matchups(qualifying)

        def _format_counter_row(row: dict[str, Any]) -> str:
            enemy_id = row.get("enemy_hero_id")
            raw_enemy = hero_names_by_id.get(
                enemy_id,
                f"Hero #{enemy_id}" if enemy_id is not None else "Unknown",
            )
            enemy_name = sanitize_display_text(raw_enemy)
            wr = format_winrate(row["wins"], row["matches_played"])
            matches_str = f"{row['matches_played']:,}"
            kills = row.get("kills")
            deaths = row.get("deaths")
            if (
                isinstance(kills, (int, float))
                and not isinstance(kills, bool)
                and isinstance(deaths, (int, float))
                and not isinstance(deaths, bool)
            ):
                kd = kills / deaths if deaths > 0 else float(kills)
                kd_str = f"{kd:.1f} K/D"
            else:
                kd_str = "N/A K/D"
            return f"{enemy_name}  {wr} WR  ({matches_str} matches)  {kd_str}"

        description = (
            f"Sample is thin (only {len(qualifying)} qualifying matchup"
            f"{'' if len(qualifying) == 1 else 's'} with {MIN_COUNTER_MATCHES}+ matches)."
            if len(qualifying) <= 5
            else None
        )

        embed = discord.Embed(
            title=f"{target_name} counters",
            description=description,
            color=discord.Color.orange(),
        )
        if strong_rows:
            embed.add_field(
                name="Strong against",
                value="\n".join(_format_counter_row(r) for r in strong_rows),
                inline=False,
            )
        if weak_rows:
            embed.add_field(
                name="Weak against",
                value="\n".join(_format_counter_row(r) for r in weak_rows),
                inline=False,
            )
        embed.set_footer(text="deadlock-api.com")
        _clamp_embed(embed)
        await interaction.followup.send(
            embed=embed,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    @dl.command(name="patch", description="Show the latest Deadlock patch notes")
    @app_commands.describe(count="Number of recent patches to show (1 to 5)")
    async def patch(
        self,
        interaction: discord.Interaction,
        count: app_commands.Range[int, 1, 5] = 1,
    ) -> None:
        await interaction.response.defer(thinking=True)

        try:
            patches = await self._get_patches()
        except DeadlockAPIError as exc:
            await interaction.followup.send(
                exc.user_message,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        valid_patches = [p for p in patches if isinstance(p, dict)]
        if not valid_patches:
            await interaction.followup.send(
                "No Deadlock patch notes are available right now.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        for entry in valid_patches[:count]:
            raw_title = str(entry.get("title") or "Deadlock Patch").strip() or "Deadlock Patch"
            title = sanitize_display_text(raw_title)
            link = entry.get("link")
            url = link.strip() if isinstance(link, str) and link.strip().startswith(("http://", "https://")) else None
            raw_html = entry.get("content")
            body = html_to_text(raw_html) if isinstance(raw_html, str) else ""
            if not body:
                body = "No patch notes text provided."
            else:
                body = discord.utils.escape_mentions(body)

            source = _truncate(str(entry.get("source") or "").strip(), 128)
            pub_date = _truncate(_format_patch_date(entry.get("pub_date")), 64)
            footer_parts = [part for part in (source, pub_date) if part]
            footer_text = " · ".join(footer_parts) if footer_parts else "deadlock-api.com"

            embed = discord.Embed(
                title=title,
                url=url,
                description=body,
                color=discord.Color.teal(),
            )
            embed.set_footer(text=footer_text)
            _clamp_embed(embed, description_suffix="... (truncated)")
            await interaction.followup.send(
                embed=embed,
                allowed_mentions=discord.AllowedMentions.none(),
            )

    @dl.command(name="voice", description="Post a Deadlock hero voice line")
    @app_commands.describe(
        hero="Deadlock hero name",
        search="Words to match in the voice line text or clip name (up to 5 words)",
        clip="Exact clip name to replay (up to 128 characters)",
    )
    async def voice(
        self,
        interaction: discord.Interaction,
        hero: app_commands.Range[str, 1, 32] | None = None,
        search: app_commands.Range[str, 1, 100] | None = None,
        clip: app_commands.Range[str, 1, 128] | None = None,
    ) -> None:
        await interaction.response.defer(thinking=True)

        cleaned_hero = hero.strip() if isinstance(hero, str) and hero.strip() else None
        cleaned_search = search.strip() if isinstance(search, str) and search.strip() else None
        cleaned_clip = clip.strip() if isinstance(clip, str) and clip.strip() else None

        clip_text: str | None = None
        if cleaned_clip is not None:
            try:
                heroes_list = await self._get_heroes()
                voice_index, transcript_index = await asyncio.gather(
                    self._get_voice_index(heroes_list),
                    self._get_voice_transcripts(),
                )
            except DeadlockAPIError as exc:
                await interaction.followup.send(
                    exc.user_message,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            found = find_clip(voice_index, cleaned_clip)
            if found is None:
                safe_clip_query = sanitize_display_text(cleaned_clip, max_len=128)
                await interaction.followup.send(
                    f'No voice line named "{safe_clip_query}".',
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            hero_slug, clip_name, clip_url = found
            hero_display = self._hero_display_name_for_slug(heroes_list, hero_slug)
            safe_hero = sanitize_display_text(hero_display, max_len=VOICE_CAPTION_HERO_LIMIT)
            clip_text = lookup_transcript(transcript_index.get(hero_slug), clip_name)
        elif cleaned_hero is None:
            if cleaned_search is None:
                await interaction.followup.send(
                    "Usage: `/dl voice <hero>`, `/dl voice <hero> <words>`, or `/dl voice clip:<name>`.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            else:
                await interaction.followup.send(
                    "Please provide a hero name to search, e.g. `/dl voice <hero> <words>`, or use `/dl voice clip:<name>`.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            return
        else:
            if cleaned_search is not None:
                try:
                    parse_voice_search(cleaned_search)
                except TooManySearchWordsError:
                    await interaction.followup.send(
                        f"Search is limited to {MAX_VOICE_SEARCH_WORDS} words.",
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
                    return

            try:
                resolved = await self._resolve_hero_query(interaction, cleaned_hero)
                if resolved is None:
                    return
                target_hero, heroes_list, _hero_names_by_id = resolved
                voice_index, transcript_index = await asyncio.gather(
                    self._get_voice_index(heroes_list),
                    self._get_voice_transcripts(),
                )
            except DeadlockAPIError as exc:
                await interaction.followup.send(
                    exc.user_message,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            hero_display = target_hero["name"]
            safe_hero = sanitize_display_text(hero_display, max_len=VOICE_CAPTION_HERO_LIMIT)
            slug = hero_slug_from_class_name(target_hero.get("class_name"))
            clips = voice_index.get(slug) if slug is not None else None
            if not clips:
                await interaction.followup.send(
                    f"No voice lines available for {safe_hero}.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            hero_transcripts = transcript_index.get(slug) if slug is not None else None
            picked = pick_voice_clip(clips, cleaned_search, hero_transcripts)
            if picked is None:
                safe_search = sanitize_display_text(cleaned_search or "", max_len=100)
                await interaction.followup.send(
                    f'No voice line for {safe_hero} matches "{safe_search}".',
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            clip_name, clip_url, clip_text = picked

        mp3 = await self._fetch_image_bytes(clip_url, allowed_hosts=_RANK_IMAGE_HOSTS)
        if not mp3:
            await interaction.followup.send(
                "Could not fetch that voice line. Try again shortly.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        safe_clip = sanitize_display_text(clip_name, max_len=VOICE_CAPTION_CLIP_LIMIT)
        safe_text = (
            sanitize_display_text(clip_text, max_len=VOICE_CAPTION_TEXT_LIMIT)
            if isinstance(clip_text, str) and clip_text.strip()
            else None
        )
        content = _truncate(voice_caption(safe_hero, safe_clip, safe_text), MESSAGE_CONTENT_LIMIT)
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", clip_name)[:120].strip("._") or "voice"
        await interaction.followup.send(
            content=content,
            file=discord.File(io.BytesIO(mp3), filename=f"{safe_stem}.mp3"),
            allowed_mentions=discord.AllowedMentions.none(),
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(Deadlock(bot))
