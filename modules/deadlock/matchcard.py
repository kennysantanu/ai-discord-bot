"""Pure Pillow renderer for Deadlock post-match result cards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import datetime
import io
import math
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from PIL import Image, ImageDraw, ImageOps

from modules.deadlock.card import (
    CARD_WIDTH,
    COLOR_BG,
    COLOR_CHART_BG,
    COLOR_GOLD,
    COLOR_GRID,
    COLOR_NEGATIVE,
    COLOR_PANEL,
    COLOR_PANEL_BORDER,
    COLOR_POSITIVE,
    COLOR_SURFACE,
    COLOR_SURFACE_BORDER,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_TRACK,
    _clean_single_line,
    _decode_image,
    _draw_avatar,
    _draw_hero_portrait,
    _format_duration,
    _is_int,
    _load_font,
    _truncate_text,
)
from modules.deadlock.theme import DEFAULT_THEME, Theme

MATCH_CARD_WIDTH = CARD_WIDTH
MATCH_CARD_HEIGHT = 1622

COLOR_ROW_QUERIED_BG = "#2A261C"
COLOR_MVP_BG = "#332A16"
COLOR_TEAM_HIDDEN_KING = "#E7B659"
COLOR_TEAM_ARCHMOTHER = "#5B79E6"

_MATCH_MODE_LABELS = {
    1: "Unranked",
    4: "Ranked",
}

_PANEL_MARGIN = 24
_CONTENT_X0 = 48
_CONTENT_X1 = MATCH_CARD_WIDTH - 48  # 852
_CONTENT_W = _CONTENT_X1 - _CONTENT_X0  # 804

# Header (128 px avatar, left identity block, right result/mode/rank block)
_AVATAR_X = 48
_AVATAR_Y = 48
_AVATAR_SIZE = 128
_HEADER_TEXT_X = 200

# Compact 4-box player stats strip
_STRIP_Y = 204
_STRIP_H = 72
_STRIP_W = 192
_STRIP_GAP = 12

# Final build item row (no heading)
_ITEMS_Y = 296
_ITEM_SIZE = 44
_ITEM_GAP = 14
_MAX_ITEMS = 12

# Soul lead chart
_CHART_HEADING_Y = 368
_CHART_Y = 398
_CHART_H = 180
_CHART_PLOT_LEFT_INSET = 64
_CHART_PLOT_RIGHT_INSET = 20

# Death timeline strip
_DEATH_STRIP_Y = 590
_DEATH_STRIP_H = 44
_SKULL_ICON_SIZE = 18

# Team blocks
_YOUR_TEAM_HEADING_Y = 662
_YOUR_TEAM_ROWS_Y0 = 692
_ENEMY_TEAM_HEADING_Y = 1132
_ENEMY_TEAM_ROWS_Y0 = 1162

_PATRON_ICON_SIZE = 28
_PATRON_ICON_GAP = 10
# The API only defines Team0/Team1; this mapping follows the team colour order
# in the generic data (team 1 amber = Hidden King, team 2 blue = Archmother).
_PATRON_TEAM_NAMES: dict[int, str] = {
    0: "HIDDEN KING",
    1: "ARCHMOTHER",
}

_PORTRAIT_SIZE = 36
_PORTRAIT_X = 64
_NAME_X = 114
_COL_KDA_X = 516
_COL_SOULS_X = 584
_COL_PLYR_DMG_X = 674
_COL_OBJ_DMG_X = 756
_COL_HEALING_X = 836
_COL_KDA_MAX_W = 82
_NAME_RIGHT_LIMIT = _COL_KDA_X - _COL_KDA_MAX_W - 16  # 418
_NAME_MAX_W = _NAME_RIGHT_LIMIT - _NAME_X  # 304
_ROW_HEIGHT = 62
_ROW_GAP = 8
_ROW_STRIDE = _ROW_HEIGHT + _ROW_GAP
_MAX_TEAM_ROWS = 6


@dataclass(frozen=True)
class FinalBuildItem:
    """Resolved final-build item entry prior to icon fetching."""

    item_id: int
    name: str
    slot_type: str


@dataclass(frozen=True)
class MatchItem:
    """Validated summary of one final-build item icon for the match card."""

    item_id: int | None = None
    name: str | None = None
    slot_type: str | None = None
    icon_png: bytes | None = None


@dataclass(frozen=True)
class QueriedPlayerStats:
    """Compact combat summary from the queried player's final stats sample."""

    level: int | None = None
    player_damage: int | None = None
    player_damage_taken: int | None = None
    player_healing: int | None = None


@dataclass(frozen=True)
class MatchPlayer:
    """Validated summary of one player row in a Deadlock post-match card."""

    account_id: int | None = None
    team: int | None = None
    hero_name: str | None = None
    player_name: str | None = None
    kills: int | None = None
    deaths: int | None = None
    assists: int | None = None
    net_worth: int | None = None
    level: int | None = None
    won: bool | None = None
    is_queried: bool = False
    icon_png: bytes | None = None
    assigned_lane: int | None = None
    player_slot: int | None = None
    mvp_rank: int | None = None
    player_damage: int | None = None
    boss_damage: int | None = None
    player_healing: int | None = None


@dataclass(frozen=True)
class MatchCardData:
    """Validated values needed to render a Deadlock post-match card PNG."""

    match_id: int | None = None
    duration_s: int | None = None
    start_time: int | None = None
    now: int | None = None
    match_mode: int | None = None
    queried_team: int | None = None
    victory: bool | None = None
    players: tuple[MatchPlayer, ...] = ()
    hero_name: str | None = None
    queried_account_id: int | None = None
    queried_player_name: str | None = None
    avatar_png: bytes | None = None
    rank_change: int | None = None
    initial_rank_label: str | None = None
    soul_lead_series: tuple[tuple[int, int, int], ...] = ()
    death_times: tuple[int, ...] = ()
    queried_stats: QueriedPlayerStats | None = None
    items: tuple[MatchItem, ...] = ()
    team0_icon_png: bytes | None = None
    team1_icon_png: bytes | None = None


def _nonneg_int(value: Any) -> int | None:
    if _is_int(value) and value >= 0:
        return value
    return None


def _format_kda(
    kills: int | None,
    deaths: int | None,
    assists: int | None,
) -> str:
    k = str(kills) if _nonneg_int(kills) is not None else "?"
    d = str(deaths) if _nonneg_int(deaths) is not None else "?"
    a = str(assists) if _nonneg_int(assists) is not None else "?"
    return f"{k}/{d}/{a}"


def format_compact_k(value: int | None) -> str:
    """Format values >= 1000 as '<value // 1000>k', smaller values plainly, or '?'."""
    v = _nonneg_int(value)
    if v is None:
        return "?"
    if v >= 1000:
        return f"{v // 1000}k"
    return str(v)


def _format_souls(net_worth: int | None) -> str:
    return format_compact_k(net_worth)


def _format_level(level: int | None) -> str:
    lvl = _nonneg_int(level)
    return str(lvl) if lvl is not None else "?"


def _format_count(value: int | None) -> str:
    v = _nonneg_int(value)
    return f"{v:,}" if v is not None else "?"


def _format_mmss(seconds: int) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


_DEFAULT_MATCH_TIMEZONE_NAME = "America/Los_Angeles"


def _default_match_tz() -> datetime.tzinfo:
    try:
        return ZoneInfo(_DEFAULT_MATCH_TIMEZONE_NAME)
    except ZoneInfoNotFoundError:
        return datetime.timezone.utc


def format_match_date(
    start_time: int | None,
    *,
    tz: datetime.tzinfo | None = None,
) -> str:
    """Format a match start timestamp as mm/dd/yy in America/Los_Angeles (or explicit tz)."""
    if not (_is_int(start_time) and start_time > 0):
        return ""
    target_tz = tz if tz is not None else _default_match_tz()
    try:
        dt = datetime.datetime.fromtimestamp(start_time, tz=target_tz)
    except (OSError, OverflowError, ValueError):
        return ""
    return dt.strftime("%m/%d/%y")


def extract_rank_change(player_rank_data: Any) -> int | None:
    """Extract numeric rank progress change from a player's player_rank_data mapping."""
    if not isinstance(player_rank_data, Mapping):
        return None
    initial = player_rank_data.get("initial_flat_progress")
    final = player_rank_data.get("final_flat_progress")
    if _is_int(initial) and _is_int(final):
        return final - initial
    desired = player_rank_data.get("desired_progress_change")
    if _is_int(desired):
        return desired
    return None


def format_rank_change(delta: int | None) -> str:
    """Format a rank progress delta as '+350', '-350', '0', or '-' when absent."""
    if not _is_int(delta):
        return "-"
    if delta > 0:
        return f"+{delta}"
    if delta < 0:
        return str(delta)
    return "0"


def _rank_change_color(delta: int | None) -> str:
    if not _is_int(delta):
        return COLOR_TEXT_MUTED
    if delta > 0:
        return COLOR_POSITIVE
    if delta < 0:
        return COLOR_NEGATIVE
    return COLOR_TEXT_MUTED


def compute_soul_lead_series(
    raw_players: Sequence[Any],
) -> tuple[tuple[int, int, int], ...]:
    """Compute (time_stamp_s, team0_souls, team1_souls) from per-player stats.

    Team 0 is Hidden King and team 1 is Archmother, independent of the queried player.
    Tolerates players missing stats or missing individual timestamp samples by carrying
    forward each player's most recent known net worth at or before each timestamp.
    """
    if not isinstance(raw_players, Sequence) or isinstance(raw_players, (str, bytes)):
        return ()

    valid_players = [p for p in raw_players if isinstance(p, Mapping)]
    if not valid_players:
        return ()

    per_player_series: list[tuple[int, list[tuple[int, int]]]] = []
    all_timestamps: set[int] = set()

    for player in valid_players:
        team = player.get("team")
        if not (_is_int(team) and team in (0, 1)):
            continue
        raw_stats = player.get("stats")
        samples_by_ts: dict[int, int] = {}
        if isinstance(raw_stats, Sequence) and not isinstance(raw_stats, (str, bytes)):
            for sample in raw_stats:
                if not isinstance(sample, Mapping):
                    continue
                ts = _nonneg_int(sample.get("time_stamp_s"))
                nw = _nonneg_int(sample.get("net_worth"))
                if ts is not None and nw is not None:
                    samples_by_ts[ts] = nw
                    all_timestamps.add(ts)
        sorted_samples = sorted(samples_by_ts.items(), key=lambda pair: pair[0])
        per_player_series.append((team, sorted_samples))

    if not all_timestamps:
        return ()

    sorted_ts = sorted(all_timestamps)
    cursors = [0] * len(per_player_series)
    last_nw = [0] * len(per_player_series)
    result: list[tuple[int, int, int]] = []

    for ts in sorted_ts:
        team0_total = 0
        team1_total = 0
        for idx, (team, samples) in enumerate(per_player_series):
            cursor = cursors[idx]
            while cursor < len(samples) and samples[cursor][0] <= ts:
                last_nw[idx] = samples[cursor][1]
                cursor += 1
            cursors[idx] = cursor
            if team == 0:
                team0_total += last_nw[idx]
            elif team == 1:
                team1_total += last_nw[idx]
        result.append((ts, team0_total, team1_total))

    return tuple(result)


def _last_stats_sample(raw_player: Any) -> Mapping[str, Any] | None:
    if not isinstance(raw_player, Mapping):
        return None
    raw_stats = raw_player.get("stats")
    last_sample: Mapping[str, Any] | None = None
    best_key: tuple[int, int, int] | None = None

    if isinstance(raw_stats, Sequence) and not isinstance(raw_stats, (str, bytes)):
        for idx, sample in enumerate(raw_stats):
            if not isinstance(sample, Mapping):
                continue
            ts = _nonneg_int(sample.get("time_stamp_s"))
            key = (1, ts, idx) if ts is not None else (0, 0, idx)
            if best_key is None or key > best_key:
                best_key = key
                last_sample = sample
    return last_sample


def extract_player_combat_stats(
    raw_player: Any,
) -> tuple[int | None, int | None, int | None]:
    """Extract (player_damage, boss_damage, player_healing) from a player's last stats sample."""
    last_sample = _last_stats_sample(raw_player)
    if last_sample is None:
        return (None, None, None)
    return (
        _nonneg_int(last_sample.get("player_damage")),
        _nonneg_int(last_sample.get("boss_damage")),
        _nonneg_int(last_sample.get("player_healing")),
    )


def extract_death_times(raw_player: Any) -> tuple[int, ...]:
    """Extract sorted non-negative death timestamps (game_time_s) from death_details."""
    if not isinstance(raw_player, Mapping):
        return ()
    raw_details = raw_player.get("death_details")
    if not isinstance(raw_details, Sequence) or isinstance(raw_details, (str, bytes)):
        return ()
    times: list[int] = []
    for entry in raw_details:
        if not isinstance(entry, Mapping):
            continue
        raw_t = entry.get("game_time_s")
        if _is_int(raw_t) and raw_t >= 0:
            times.append(raw_t)
        elif isinstance(raw_t, float) and math.isfinite(raw_t) and raw_t >= 0:
            times.append(int(round(raw_t)))
    times.sort()
    return tuple(times)


def extract_queried_player_stats(raw_player: Any) -> QueriedPlayerStats | None:
    """Extract level, player damage, damage taken, and healing from the last stats sample."""
    if not isinstance(raw_player, Mapping):
        return None
    last_sample = _last_stats_sample(raw_player)

    if last_sample is None:
        fallback_level = _nonneg_int(raw_player.get("level"))
        if fallback_level is None:
            return None
        return QueriedPlayerStats(level=fallback_level)

    level = _nonneg_int(last_sample.get("level"))
    if level is None:
        level = _nonneg_int(raw_player.get("level"))
    damage = _nonneg_int(last_sample.get("player_damage"))
    taken = _nonneg_int(last_sample.get("player_damage_taken"))
    healing = _nonneg_int(last_sample.get("player_healing"))

    if level is None and damage is None and taken is None and healing is None:
        return None
    return QueriedPlayerStats(
        level=level,
        player_damage=damage,
        player_damage_taken=taken,
        player_healing=healing,
    )


def extract_final_build_items(
    raw_items: Any,
    items_by_id: Mapping[int, Mapping[str, Any]],
    *,
    max_items: int = _MAX_ITEMS,
) -> list[FinalBuildItem]:
    """Filter match items to the newest max_items unsold slotted items in purchase order."""
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    if not isinstance(items_by_id, Mapping) or max_items <= 0:
        return []

    candidates: list[tuple[tuple[int, int, int], FinalBuildItem]] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, Mapping):
            continue
        sold_time = entry.get("sold_time_s")
        if not (_is_int(sold_time) and sold_time == 0):
            continue
        item_id = entry.get("item_id")
        if not _is_int(item_id):
            continue
        asset = items_by_id.get(item_id)
        if not isinstance(asset, Mapping):
            continue
        slot_type = asset.get("item_slot_type")
        if not isinstance(slot_type, str) or not slot_type.strip():
            continue
        raw_name = asset.get("name")
        name = _clean_single_line(raw_name) if isinstance(raw_name, str) else ""

        game_time = _nonneg_int(entry.get("game_time_s"))
        sort_key = (1, game_time, idx) if game_time is not None else (0, 0, idx)
        candidates.append(
            (
                sort_key,
                FinalBuildItem(
                    item_id=item_id,
                    name=name,
                    slot_type=slot_type.strip(),
                ),
            )
        )

    candidates.sort(key=lambda pair: pair[0])
    return [item for _, item in candidates[-max_items:]]


def sort_team_players(players: Sequence[MatchPlayer]) -> list[MatchPlayer]:
    """Sort team players by assigned_lane ascending, then player_slot ascending."""
    def _sort_key(player: MatchPlayer) -> tuple[int, int, int, int]:
        lane_key = (
            (0, player.assigned_lane)
            if _is_int(player.assigned_lane) and player.assigned_lane >= 0
            else (1, 0)
        )
        slot_key = (
            (0, player.player_slot)
            if _is_int(player.player_slot) and player.player_slot >= 0
            else (1, 0)
        )
        return (lane_key[0], lane_key[1], slot_key[0], slot_key[1])

    return sorted(players, key=_sort_key)


def _partition_teams(
    data: MatchCardData,
) -> tuple[list[MatchPlayer], list[MatchPlayer], MatchPlayer | None]:
    valid_players = [p for p in data.players if isinstance(p, MatchPlayer)]
    queried_player = next((p for p in valid_players if p.is_queried), None)

    queried_team: int | None = None
    if _is_int(data.queried_team):
        queried_team = data.queried_team
    elif queried_player is not None and _is_int(queried_player.team):
        queried_team = queried_player.team
    else:
        first_team_player = next((p for p in valid_players if _is_int(p.team)), None)
        if first_team_player is not None:
            queried_team = first_team_player.team

    if queried_team is not None:
        your_team = [p for p in valid_players if p.team == queried_team]
        enemy_team = [p for p in valid_players if p.team != queried_team]
    else:
        your_team = [p for p in valid_players if p.is_queried]
        enemy_team = [p for p in valid_players if not p.is_queried]

    return (
        sort_team_players(your_team)[:_MAX_TEAM_ROWS],
        sort_team_players(enemy_team)[:_MAX_TEAM_ROWS],
        queried_player,
    )


def _resolve_mode_label(value: Any, mapping: dict[int, str]) -> str:
    if _is_int(value):
        return mapping.get(value, "")
    return _clean_single_line(value)


def _nice_soul_ticks(max_val: int) -> tuple[int, list[int]]:
    if max_val <= 0:
        return 1000, [0, 500, 1000]
    raw_step = max_val / 5.0
    magnitude = 10 ** int(math.floor(math.log10(max(1.0, raw_step))))
    step = magnitude
    for mult in (1, 2, 2.5, 5, 10):
        candidate = int(round(mult * magnitude))
        if candidate >= raw_step:
            step = max(1, candidate)
            break
    y_max = int(math.ceil(max_val / step) * step)
    ticks = list(range(0, y_max + 1, step))
    return y_max, ticks


def _format_soul_axis(value: int) -> str:
    if value <= 0:
        return "0"
    if value >= 1000:
        if value % 1000 == 0:
            return f"{value // 1000}k"
        return f"{value / 1000:.1f}k"
    return str(value)


def _resolve_time_span(
    duration_s: int | None,
    series: tuple[tuple[int, int, int], ...],
) -> int:
    series_max = max(
        (
            _nonneg_int(pt[0]) or 0
            for pt in series
            if isinstance(pt, (tuple, list)) and len(pt) == 3
        ),
        default=0,
    )
    dur = _nonneg_int(duration_s) or 0
    return max(dur, series_max)


def _draw_soul_lead_chart(
    draw: ImageDraw.ImageDraw,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    heading_y: int,
    series: tuple[tuple[int, int, int], ...],
    duration_s: int | None = None,
    font_heading: Any,
    font_legend: Any,
    font_axis: Any,
) -> None:
    draw.text(
        (x, heading_y),
        "SOUL LEAD",
        font=font_heading,
        fill=COLOR_TEXT_MUTED,
        anchor="lt",
    )

    # Right-aligned legend on heading row (team 0 = Hidden King, team 1 = Archmother)
    legend_cy = heading_y + 10
    archmother_label = "Archmother"
    hidden_king_label = "Hidden King"
    archmother_w = draw.textlength(archmother_label, font=font_legend)
    hidden_king_w = draw.textlength(hidden_king_label, font=font_legend)
    swatch_w = 14
    swatch_gap = 7
    item_gap = 20

    archmother_text_x = x + width
    archmother_swatch_x1 = archmother_text_x - archmother_w - swatch_gap
    archmother_swatch_x0 = archmother_swatch_x1 - swatch_w

    hidden_king_text_x = archmother_swatch_x0 - item_gap
    hidden_king_swatch_x1 = hidden_king_text_x - hidden_king_w - swatch_gap
    hidden_king_swatch_x0 = hidden_king_swatch_x1 - swatch_w

    draw.line(
        [(hidden_king_swatch_x0, legend_cy), (hidden_king_swatch_x1, legend_cy)],
        fill=COLOR_TEAM_HIDDEN_KING,
        width=3,
    )
    draw.text(
        (hidden_king_text_x, legend_cy),
        hidden_king_label,
        font=font_legend,
        fill=COLOR_TEXT_MUTED,
        anchor="rm",
    )

    draw.line(
        [(archmother_swatch_x0, legend_cy), (archmother_swatch_x1, legend_cy)],
        fill=COLOR_TEAM_ARCHMOTHER,
        width=3,
    )
    draw.text(
        (archmother_text_x, legend_cy),
        archmother_label,
        font=font_legend,
        fill=COLOR_TEXT_MUTED,
        anchor="rm",
    )

    # Chart panel
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=12,
        fill=COLOR_CHART_BG,
        outline=COLOR_PANEL_BORDER,
        width=1,
    )

    by_ts: dict[int, tuple[int, int]] = {}
    for entry in series:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            continue
        ts = _nonneg_int(entry[0])
        your_s = _nonneg_int(entry[1])
        enemy_s = _nonneg_int(entry[2])
        if ts is not None and your_s is not None and enemy_s is not None:
            by_ts[ts] = (your_s, enemy_s)

    valid_points = [(ts, vals[0], vals[1]) for ts, vals in sorted(by_ts.items())]
    if not valid_points:
        empty_font = _load_font("regular", 18)
        draw.text(
            (x + width / 2, y + height / 2),
            "No soul data",
            font=empty_font,
            fill=COLOR_TEXT_MUTED,
            anchor="mm",
        )
        return

    plot_points = list(valid_points)
    if plot_points[0][0] > 0:
        plot_points.insert(0, (0, 0, 0))

    if len(plot_points) < 2:
        empty_font = _load_font("regular", 18)
        draw.text(
            (x + width / 2, y + height / 2),
            "No soul data",
            font=empty_font,
            fill=COLOR_TEXT_MUTED,
            anchor="mm",
        )
        return

    plot_x0 = x + _CHART_PLOT_LEFT_INSET
    plot_x1 = x + width - _CHART_PLOT_RIGHT_INSET
    plot_y0 = y + 16
    plot_y1 = y + height - 30
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    max_val = max(max(ys, es) for _, ys, es in plot_points)
    y_max, y_ticks = _nice_soul_ticks(max_val)

    def _map_y(val: float) -> float:
        frac = val / float(y_max) if y_max > 0 else 0.0
        return plot_y1 - frac * plot_h

    for tick_val in y_ticks:
        gy = _map_y(float(tick_val))
        draw.line([(plot_x0, gy), (plot_x1, gy)], fill=COLOR_GRID, width=1)
        draw.text(
            (plot_x0 - 10, gy),
            _format_soul_axis(tick_val),
            font=font_axis,
            fill=COLOR_TEXT_MUTED,
            anchor="rm",
        )

    min_t = 0
    time_span = _resolve_time_span(duration_s, series)

    team0_coords: list[tuple[float, float]] = []
    team1_coords: list[tuple[float, float]] = []
    count = len(plot_points)
    for idx, (ts, team0_s, team1_s) in enumerate(plot_points):
        if time_span > 0:
            px = plot_x0 + ((ts - min_t) / time_span) * plot_w
        else:
            px = plot_x0 + (idx / max(1, count - 1)) * plot_w
        team0_coords.append((px, _map_y(float(team0_s))))
        team1_coords.append((px, _map_y(float(team1_s))))

    draw.line(team1_coords, fill=COLOR_TEAM_ARCHMOTHER, width=3, joint="curve")
    draw.line(team0_coords, fill=COLOR_TEAM_HIDDEN_KING, width=3, joint="curve")

    for coords, color in (
        (team1_coords, COLOR_TEAM_ARCHMOTHER),
        (team0_coords, COLOR_TEAM_HIDDEN_KING),
    ):
        markers = coords if len(coords) <= 24 else [coords[0], coords[-1]]
        for px, py in markers:
            r = 3
            draw.ellipse(
                (px - r, py - r, px + r, py + r),
                fill=color,
                outline=COLOR_CHART_BG,
                width=1,
            )

    # 5 evenly spaced time ticks formatted as mm:ss
    for idx in range(5):
        frac = idx / 4.0
        tx = plot_x0 + frac * plot_w
        tick_s = int(round(min_t + frac * time_span))
        if idx == 0:
            anchor = "lt"
        elif idx == 4:
            anchor = "rt"
        else:
            anchor = "mt"
        draw.line([(tx, plot_y1), (tx, plot_y1 + 4)], fill=COLOR_TEXT_MUTED, width=1)
        draw.text(
            (tx, plot_y1 + 8),
            _format_mmss(tick_s),
            font=font_axis,
            fill=COLOR_TEXT_MUTED,
            anchor=anchor,
        )


def _draw_skull_icon(
    canvas: Image.Image,
    *,
    cx: float,
    cy: float,
    size: int = _SKULL_ICON_SIZE,
    fill: str = COLOR_TEXT_PRIMARY,
    cutout: str = COLOR_CHART_BG,
) -> None:
    scale = 4
    dim = size * scale
    unit = dim / 18.0
    hi_res = Image.new("RGBA", (dim, dim), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(hi_res)

    # Rounded cranium and tapered jaw
    sdraw.ellipse((1.5 * unit, 0.8 * unit, 16.5 * unit, 12.6 * unit), fill=fill)
    sdraw.rounded_rectangle(
        (4.2 * unit, 9.6 * unit, 13.8 * unit, 17.2 * unit),
        radius=2.0 * unit,
        fill=fill,
    )

    # Eye sockets and nasal notch
    sdraw.ellipse((3.8 * unit, 5.4 * unit, 7.9 * unit, 9.8 * unit), fill=cutout)
    sdraw.ellipse((10.1 * unit, 5.4 * unit, 14.2 * unit, 9.8 * unit), fill=cutout)
    sdraw.polygon(
        [
            (9.0 * unit, 9.7 * unit),
            (8.0 * unit, 11.7 * unit),
            (10.0 * unit, 11.7 * unit),
        ],
        fill=cutout,
    )

    # Teeth notches along bottom of jaw
    sdraw.rectangle((6.6 * unit, 14.2 * unit, 7.8 * unit, 17.6 * unit), fill=cutout)
    sdraw.rectangle((10.2 * unit, 14.2 * unit, 11.4 * unit, 17.6 * unit), fill=cutout)

    skull_img = hi_res.resize((size, size), resample=Image.Resampling.LANCZOS)
    ox = int(round(cx - size / 2.0))
    oy = int(round(cy - size / 2.0))
    canvas.paste(skull_img, (ox, oy), skull_img)


def _draw_death_timeline(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    death_times: Sequence[Any],
    duration_s: int | None,
    soul_lead_series: tuple[tuple[int, int, int], ...],
) -> None:
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=12,
        fill=COLOR_CHART_BG,
        outline=COLOR_PANEL_BORDER,
        width=1,
    )

    valid_deaths: list[int] = []
    for raw_t in death_times:
        t = _nonneg_int(raw_t)
        if t is not None:
            valid_deaths.append(t)
    valid_deaths.sort()

    cy = y + height / 2.0
    _draw_skull_icon(
        canvas,
        cx=x + _CHART_PLOT_LEFT_INSET / 2.0,
        cy=cy,
        size=_SKULL_ICON_SIZE,
        fill=COLOR_TEXT_PRIMARY,
        cutout=COLOR_CHART_BG,
    )

    track_x0 = x + _CHART_PLOT_LEFT_INSET
    track_x1 = x + width - _CHART_PLOT_RIGHT_INSET
    track_w = track_x1 - track_x0
    draw.rounded_rectangle(
        (track_x0, cy - 2, track_x1, cy + 2),
        radius=2,
        fill=COLOR_TRACK,
    )

    if not valid_deaths:
        return

    span = _resolve_time_span(duration_s, soul_lead_series)
    if span <= 0:
        span = max(valid_deaths)

    r = 3
    for t in valid_deaths:
        frac = max(0.0, min(1.0, t / float(span))) if span > 0 else 0.0
        dx = track_x0 + frac * track_w
        draw.ellipse(
            (dx - r, cy - r, dx + r, cy + r),
            fill=COLOR_TEXT_PRIMARY,
            outline=COLOR_CHART_BG,
            width=1,
        )


def _rounded_square_mask(size: int, radius: int) -> Image.Image:
    scale = 4
    hi_res = Image.new("L", (size * scale, size * scale), 0)
    mask_draw = ImageDraw.Draw(hi_res)
    mask_draw.rounded_rectangle(
        (0, 0, size * scale - 1, size * scale - 1),
        radius=radius * scale,
        fill=255,
    )
    return hi_res.resize((size, size), resample=Image.Resampling.LANCZOS)


def _draw_item_row(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    items: tuple[MatchItem, ...],
    row_y: int,
    font_placeholder: Any,
    font_empty: Any,
) -> None:
    valid_items = [it for it in items if isinstance(it, MatchItem)][:_MAX_ITEMS]
    if not valid_items:
        draw.text(
            (_CONTENT_X0, row_y + _ITEM_SIZE / 2),
            "No items recorded",
            font=font_empty,
            fill=COLOR_TEXT_MUTED,
            anchor="lm",
        )
        return

    tile_radius = 8
    tile_mask = _rounded_square_mask(_ITEM_SIZE, tile_radius)
    for idx, item in enumerate(valid_items):
        ix = _CONTENT_X0 + idx * (_ITEM_SIZE + _ITEM_GAP)
        iy = row_y
        box = (ix, iy, ix + _ITEM_SIZE - 1, iy + _ITEM_SIZE - 1)

        icon_img = _decode_image(item.icon_png)
        if icon_img is not None:
            fitted = ImageOps.fit(
                icon_img,
                (_ITEM_SIZE, _ITEM_SIZE),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            backing = Image.new("RGBA", (_ITEM_SIZE, _ITEM_SIZE), COLOR_SURFACE)
            composited = Image.alpha_composite(backing, fitted)
            canvas.paste(composited, (ix, iy), tile_mask)
            draw.rounded_rectangle(
                box,
                radius=tile_radius,
                outline=COLOR_SURFACE_BORDER,
                width=1,
            )
        else:
            draw.rounded_rectangle(
                box,
                radius=tile_radius,
                fill=COLOR_SURFACE,
                outline=COLOR_SURFACE_BORDER,
                width=1,
            )
            cleaned_name = _clean_single_line(item.name)
            initial = next((ch.upper() for ch in cleaned_name if not ch.isspace()), "?")
            draw.text(
                (ix + _ITEM_SIZE / 2, iy + _ITEM_SIZE / 2),
                initial,
                font=font_placeholder,
                fill=COLOR_TEXT_MUTED,
                anchor="mm",
            )


def _resolve_team_heading_and_icon(
    team_id: int | None,
    data: MatchCardData,
) -> tuple[str, bytes | None]:
    if team_id == 0:
        return _PATRON_TEAM_NAMES[0], data.team0_icon_png
    if team_id == 1:
        return _PATRON_TEAM_NAMES[1], data.team1_icon_png
    return (f"TEAM {team_id}" if _is_int(team_id) else "TEAM"), None


def _resolve_team_victory_color(team_id: int | None) -> str:
    if team_id == 0:
        return COLOR_TEAM_HIDDEN_KING
    if team_id == 1:
        return COLOR_TEAM_ARCHMOTHER
    return COLOR_POSITIVE


def _draw_team_block(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    heading: str,
    won: bool | None = None,
    victory_color: str = COLOR_POSITIVE,
    patron_icon_png: bytes | None = None,
    players: list[MatchPlayer],
    heading_y: int,
    rows_y0: int,
    font_heading: Any,
    font_col: Any,
    font_player_primary: Any,
    font_hero_sub: Any,
    font_stat: Any,
    font_mvp: Any,
) -> None:
    if won is True:
        result_word: str | None = "VICTORIOUS"
        result_color: str | None = victory_color
    elif won is False:
        result_word = "DEFEAT"
        result_color = COLOR_NEGATIVE
    else:
        result_word = None
        result_color = None

    heading_measure_text = f"{heading} \u00b7 {result_word}" if result_word else heading
    patron_img = _decode_image(patron_icon_png)
    if patron_img is not None:
        text_x = _CONTENT_X0 + _PATRON_ICON_SIZE + _PATRON_ICON_GAP
        bbox = draw.textbbox(
            (text_x, heading_y),
            heading_measure_text,
            font=font_heading,
            anchor="lt",
        )
        heading_cy = (bbox[1] + bbox[3]) / 2.0
        icon_y = int(round(heading_cy - _PATRON_ICON_SIZE / 2.0))
        contained = ImageOps.contain(
            patron_img,
            (_PATRON_ICON_SIZE, _PATRON_ICON_SIZE),
            method=Image.Resampling.LANCZOS,
        )
        ox = _CONTENT_X0 + (_PATRON_ICON_SIZE - contained.width) // 2
        oy = icon_y + (_PATRON_ICON_SIZE - contained.height) // 2
        canvas.paste(contained, (ox, oy), contained)
    else:
        text_x = _CONTENT_X0

    if result_word is not None and result_color is not None:
        prefix_text = f"{heading} \u00b7"
        draw.text(
            (text_x, heading_y),
            prefix_text,
            font=font_heading,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )
        result_x = text_x + draw.textlength(f"{prefix_text} ", font=font_heading)
        draw.text(
            (result_x, heading_y),
            result_word,
            font=font_heading,
            fill=result_color,
            anchor="lt",
        )
    else:
        draw.text(
            (text_x, heading_y),
            heading,
            font=font_heading,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )

    if not players:
        draw.rounded_rectangle(
            (_CONTENT_X0, rows_y0, _CONTENT_X1, rows_y0 + _ROW_HEIGHT),
            radius=12,
            fill=COLOR_SURFACE,
            outline=COLOR_SURFACE_BORDER,
            width=1,
        )
        draw.text(
            (_CONTENT_X0 + 20, rows_y0 + _ROW_HEIGHT / 2),
            "No player data",
            font=font_stat,
            fill=COLOR_TEXT_MUTED,
            anchor="lm",
        )
        return

    for col_x, col_label in (
        (_COL_KDA_X, "K/D/A"),
        (_COL_SOULS_X, "SOULS"),
        (_COL_PLYR_DMG_X, "PLYR DMG"),
        (_COL_OBJ_DMG_X, "OBJ DMG"),
        (_COL_HEALING_X, "HEALING"),
    ):
        draw.text(
            (col_x, heading_y + 4),
            col_label,
            font=font_col,
            fill=COLOR_TEXT_MUTED,
            anchor="rt",
        )

    for idx, player in enumerate(players):
        ry = rows_y0 + idx * _ROW_STRIDE
        cy = ry + _ROW_HEIGHT / 2
        is_queried = bool(player.is_queried)

        row_fill = COLOR_ROW_QUERIED_BG if is_queried else COLOR_SURFACE
        row_outline = COLOR_GOLD if is_queried else COLOR_SURFACE_BORDER
        row_outline_w = 2 if is_queried else 1

        draw.rounded_rectangle(
            (_CONTENT_X0, ry, _CONTENT_X1, ry + _ROW_HEIGHT),
            radius=12,
            fill=row_fill,
            outline=row_outline,
            width=row_outline_w,
        )

        cleaned_hero = _clean_single_line(player.hero_name)
        hero_display = cleaned_hero if cleaned_hero else "unknown"
        portrait_y = ry + (_ROW_HEIGHT - _PORTRAIT_SIZE) // 2
        _draw_hero_portrait(
            canvas,
            draw,
            portrait_png=player.icon_png,
            hero_name=cleaned_hero,
            x=_PORTRAIT_X,
            y=portrait_y,
            size=_PORTRAIT_SIZE,
        )

        cleaned_player = _clean_single_line(player.player_name)
        player_display = cleaned_player if cleaned_player else "unknown"
        player_color = COLOR_GOLD if is_queried else COLOR_TEXT_PRIMARY

        mvp_label: str | None = (
            f"MVP #{player.mvp_rank}"
            if _is_int(player.mvp_rank) and player.mvp_rank in (1, 2, 3)
            else None
        )
        pill_gap = 10
        pill_pad_x = 8
        pill_h = 20
        pill_w = 0.0
        if mvp_label is not None:
            pill_w = draw.textlength(mvp_label, font=font_mvp) + pill_pad_x * 2
            name_max_w = max(80.0, _NAME_MAX_W - pill_w - pill_gap)
        else:
            name_max_w = float(_NAME_MAX_W)

        player_fitted = _truncate_text(draw, player_display, font_player_primary, name_max_w)
        draw.text(
            (_NAME_X, ry + 11),
            player_fitted,
            font=font_player_primary,
            fill=player_color,
            anchor="lt",
        )

        if mvp_label is not None:
            name_w = draw.textlength(player_fitted, font=font_player_primary)
            pill_x0 = _NAME_X + name_w + pill_gap
            pill_x1 = pill_x0 + pill_w
            pill_y0 = ry + 10
            pill_y1 = pill_y0 + pill_h
            draw.rounded_rectangle(
                (pill_x0, pill_y0, pill_x1, pill_y1),
                radius=pill_h // 2,
                fill=COLOR_MVP_BG,
                outline=COLOR_GOLD,
                width=1,
            )
            draw.text(
                ((pill_x0 + pill_x1) / 2.0, (pill_y0 + pill_y1) / 2.0),
                mvp_label,
                font=font_mvp,
                fill=COLOR_GOLD,
                anchor="mm",
            )

        hero_color = COLOR_TEXT_PRIMARY if is_queried else COLOR_TEXT_MUTED
        hero_fitted = _truncate_text(draw, hero_display, font_hero_sub, _NAME_MAX_W)
        draw.text(
            (_NAME_X, ry + 36),
            hero_fitted,
            font=font_hero_sub,
            fill=hero_color,
            anchor="lt",
        )

        stat_color = COLOR_TEXT_PRIMARY if is_queried else COLOR_TEXT_SECONDARY

        kda_text = _truncate_text(
            draw,
            _format_kda(player.kills, player.deaths, player.assists),
            font_stat,
            _COL_KDA_MAX_W,
        )
        draw.text(
            (_COL_KDA_X, cy),
            kda_text,
            font=font_stat,
            fill=stat_color,
            anchor="rm",
        )

        souls_text = _truncate_text(
            draw,
            _format_souls(player.net_worth),
            font_stat,
            54,
        )
        draw.text(
            (_COL_SOULS_X, cy),
            souls_text,
            font=font_stat,
            fill=stat_color,
            anchor="rm",
        )

        plyr_dmg_text = _truncate_text(
            draw,
            format_compact_k(player.player_damage),
            font_stat,
            74,
        )
        draw.text(
            (_COL_PLYR_DMG_X, cy),
            plyr_dmg_text,
            font=font_stat,
            fill=stat_color,
            anchor="rm",
        )

        obj_dmg_text = _truncate_text(
            draw,
            format_compact_k(player.boss_damage),
            font_stat,
            68,
        )
        draw.text(
            (_COL_OBJ_DMG_X, cy),
            obj_dmg_text,
            font=font_stat,
            fill=stat_color,
            anchor="rm",
        )

        healing_text = _truncate_text(
            draw,
            format_compact_k(player.player_healing),
            font_stat,
            64,
        )
        draw.text(
            (_COL_HEALING_X, cy),
            healing_text,
            font=font_stat,
            fill=stat_color,
            anchor="rm",
        )


def render_match_card(
    data: MatchCardData,
    *,
    theme: Theme = DEFAULT_THEME,
) -> bytes:
    """Render a Deadlock post-match result card as PNG bytes."""
    canvas = Image.new("RGBA", (MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT), COLOR_BG)
    draw = ImageDraw.Draw(canvas)

    # Outer rounded card panel with 24 px margin on all sides.
    draw.rounded_rectangle(
        (
            _PANEL_MARGIN,
            _PANEL_MARGIN,
            MATCH_CARD_WIDTH - _PANEL_MARGIN,
            MATCH_CARD_HEIGHT - _PANEL_MARGIN,
        ),
        radius=24,
        fill=COLOR_PANEL,
        outline=COLOR_PANEL_BORDER,
        width=1,
    )

    font_name = _load_font("semibold", 40)
    font_result = _load_font("semibold", 44)
    font_header_sub = _load_font("regular", 22)
    font_heading = _load_font("semibold", 18)
    font_legend = _load_font("regular", 15)
    font_axis = _load_font("regular", 13)
    font_mini_label = _load_font("regular", 13)
    font_mini_val = _load_font("semibold", 24)
    font_item_placeholder = _load_font("semibold", 18)
    font_col = _load_font("regular", 13)
    font_player_primary = _load_font("semibold", 20)
    font_hero_sub = _load_font("regular", 16)
    font_stat = _load_font("regular", 18)
    font_mvp = _load_font("semibold", 12)

    your_team, enemy_team, queried_player = _partition_teams(data)

    victory = data.victory if isinstance(data.victory, bool) else None
    if victory is None and queried_player is not None and isinstance(queried_player.won, bool):
        victory = queried_player.won

    # Resolve header identity safely (never "None").
    resolved_account_id: int | None = None
    if _is_int(data.queried_account_id):
        resolved_account_id = data.queried_account_id
    elif queried_player is not None and _is_int(queried_player.account_id):
        resolved_account_id = queried_player.account_id

    cleaned_name = _clean_single_line(data.queried_player_name)
    if not cleaned_name and queried_player is not None:
        cleaned_name = _clean_single_line(queried_player.player_name)
    if cleaned_name:
        display_name = cleaned_name
    elif resolved_account_id is not None:
        display_name = f"Account {resolved_account_id}"
    else:
        display_name = "Unknown"

    account_text = f"ID {resolved_account_id}" if resolved_account_id is not None else "ID unknown"
    match_id_base = (
        f"Match #{data.match_id}"
        if _is_int(data.match_id) and data.match_id > 0
        else "Match #?"
    )
    match_date_text = format_match_date(data.start_time)
    match_id_text = f"{match_id_base} ({match_date_text})" if match_date_text else match_id_base

    # Header: 128px circular avatar top-left
    _draw_avatar(
        canvas,
        draw,
        avatar_png=data.avatar_png,
        display_name=display_name,
        x=_AVATAR_X,
        y=_AVATAR_Y,
        size=_AVATAR_SIZE,
    )

    # Header: top-right result block
    if victory is True:
        result_word = "VICTORY"
        result_color = COLOR_POSITIVE
    elif victory is False:
        result_word = "DEFEAT"
        result_color = COLOR_NEGATIVE
    else:
        result_word = "MATCH RESULT"
        result_color = COLOR_TEXT_PRIMARY

    match_mode_text = _resolve_mode_label(data.match_mode, _MATCH_MODE_LABELS)
    duration_text = _format_duration(data.duration_s)
    right_sub_parts = [p for p in (match_mode_text, duration_text) if p and p != "?"]
    right_sub_text = " \u00b7 ".join(right_sub_parts) if right_sub_parts else "?"

    rank_label = _clean_single_line(data.initial_rank_label)
    has_rank_delta = _is_int(data.rank_change)
    has_rank_line = bool(rank_label) or has_rank_delta
    rank_delta_text = format_rank_change(data.rank_change) if has_rank_line else ""
    rank_delta_color = _rank_change_color(data.rank_change)

    rank_prefix = ""
    right_rank_w = 0.0
    if has_rank_line:
        rank_delta_w = draw.textlength(rank_delta_text, font=font_header_sub)
        if rank_label:
            fitted_rank_label = _truncate_text(draw, rank_label, font_header_sub, 260)
            rank_prefix = f"{fitted_rank_label} \u00b7"
            rank_prefix_advance = draw.textlength(f"{rank_prefix} ", font=font_header_sub)
            right_rank_w = rank_prefix_advance + rank_delta_w
        else:
            right_rank_w = rank_delta_w

    result_w = draw.textlength(result_word, font=font_result)
    right_sub_w = draw.textlength(right_sub_text, font=font_header_sub)
    right_block_w = max(result_w, right_sub_w, right_rank_w)

    draw.text(
        (_CONTENT_X1, 52),
        result_word,
        font=font_result,
        fill=result_color,
        anchor="rt",
    )
    draw.text(
        (_CONTENT_X1, 112),
        right_sub_text,
        font=font_header_sub,
        fill=COLOR_TEXT_MUTED,
        anchor="rt",
    )
    if has_rank_line:
        if rank_prefix:
            draw.text(
                (_CONTENT_X1 - right_rank_w, 148),
                rank_prefix,
                font=font_header_sub,
                fill=COLOR_TEXT_MUTED,
                anchor="lt",
            )
        draw.text(
            (_CONTENT_X1, 148),
            rank_delta_text,
            font=font_header_sub,
            fill=rank_delta_color,
            anchor="rt",
        )

    # Header: player name, account ID, and match number to right of avatar
    text_max_w = max(120.0, (_CONTENT_X1 - right_block_w - 24) - _HEADER_TEXT_X)
    name_fitted = _truncate_text(draw, display_name, font_name, text_max_w)
    draw.text(
        (_HEADER_TEXT_X, 54),
        name_fitted,
        font=font_name,
        fill=COLOR_TEXT_PRIMARY,
        anchor="lt",
    )

    account_fitted = _truncate_text(draw, account_text, font_header_sub, text_max_w)
    draw.text(
        (_HEADER_TEXT_X, 112),
        account_fitted,
        font=font_header_sub,
        fill=COLOR_TEXT_MUTED,
        anchor="lt",
    )

    match_id_fitted = _truncate_text(draw, match_id_text, font_header_sub, text_max_w)
    if match_id_fitted:
        draw.text(
            (_HEADER_TEXT_X, 148),
            match_id_fitted,
            font=font_header_sub,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )

    # Section 1: Compact 4-box player stats strip
    q_stats = data.queried_stats
    q_level = _nonneg_int(queried_player.level) if queried_player is not None else None
    strip_level = (
        _nonneg_int(q_stats.level)
        if q_stats is not None and _nonneg_int(q_stats.level) is not None
        else q_level
    )
    strip_items = [
        ("LEVEL", _format_level(strip_level)),
        ("DAMAGE DEALT", _format_count(q_stats.player_damage if q_stats is not None else None)),
        (
            "DAMAGE TAKEN",
            _format_count(q_stats.player_damage_taken if q_stats is not None else None),
        ),
        ("HEALING", _format_count(q_stats.player_healing if q_stats is not None else None)),
    ]
    for idx, (s_label, s_val) in enumerate(strip_items):
        sx = _CONTENT_X0 + idx * (_STRIP_W + _STRIP_GAP)
        draw.rounded_rectangle(
            (sx, _STRIP_Y, sx + _STRIP_W, _STRIP_Y + _STRIP_H),
            radius=12,
            fill=COLOR_SURFACE,
            outline=COLOR_SURFACE_BORDER,
            width=1,
        )
        draw.text(
            (sx + 14, _STRIP_Y + 12),
            s_label,
            font=font_mini_label,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )
        fitted_s_val = _truncate_text(draw, s_val, font_mini_val, _STRIP_W - 28)
        draw.text(
            (sx + 14, _STRIP_Y + 34),
            fitted_s_val,
            font=font_mini_val,
            fill=COLOR_TEXT_PRIMARY,
            anchor="lt",
        )

    # Section 2: Final build item icons (no heading)
    _draw_item_row(
        canvas,
        draw,
        items=data.items,
        row_y=_ITEMS_Y,
        font_placeholder=font_item_placeholder,
        font_empty=font_hero_sub,
    )

    # Section 3: SOUL LEAD chart
    _draw_soul_lead_chart(
        draw,
        x=_CONTENT_X0,
        y=_CHART_Y,
        width=_CONTENT_W,
        height=_CHART_H,
        heading_y=_CHART_HEADING_Y,
        series=data.soul_lead_series,
        duration_s=data.duration_s,
        font_heading=font_heading,
        font_legend=font_legend,
        font_axis=font_axis,
    )

    # Section 3b: Death timeline strip
    _draw_death_timeline(
        canvas,
        draw,
        x=_CONTENT_X0,
        y=_DEATH_STRIP_Y,
        width=_CONTENT_W,
        height=_DEATH_STRIP_H,
        death_times=data.death_times,
        duration_s=data.duration_s,
        soul_lead_series=data.soul_lead_series,
    )

    # Section 4: Stacked team blocks (ordered by lane ascending, then player_slot)
    if _is_int(data.queried_team):
        your_team_id: int = data.queried_team
    elif queried_player is not None and _is_int(queried_player.team):
        your_team_id = queried_player.team
    else:
        first_your_team = next((p.team for p in your_team if _is_int(p.team)), None)
        your_team_id = first_your_team if _is_int(first_your_team) else 0

    first_enemy_team = next((p.team for p in enemy_team if _is_int(p.team)), None)
    if _is_int(first_enemy_team):
        enemy_team_id: int = first_enemy_team
    else:
        enemy_team_id = 1 if your_team_id == 0 else 0

    your_heading, your_patron_icon = _resolve_team_heading_and_icon(your_team_id, data)
    enemy_heading, enemy_patron_icon = _resolve_team_heading_and_icon(enemy_team_id, data)

    your_won: bool | None = victory
    if your_won is None:
        your_won = next((p.won for p in your_team if isinstance(p.won, bool)), None)
    enemy_won: bool | None = (
        (not your_won)
        if isinstance(your_won, bool)
        else next((p.won for p in enemy_team if isinstance(p.won, bool)), None)
    )
    if your_won is None and isinstance(enemy_won, bool):
        your_won = not enemy_won

    _draw_team_block(
        canvas,
        draw,
        heading=your_heading,
        won=your_won,
        victory_color=_resolve_team_victory_color(your_team_id),
        patron_icon_png=your_patron_icon,
        players=your_team,
        heading_y=_YOUR_TEAM_HEADING_Y,
        rows_y0=_YOUR_TEAM_ROWS_Y0,
        font_heading=font_heading,
        font_col=font_col,
        font_player_primary=font_player_primary,
        font_hero_sub=font_hero_sub,
        font_stat=font_stat,
        font_mvp=font_mvp,
    )

    _draw_team_block(
        canvas,
        draw,
        heading=enemy_heading,
        won=enemy_won,
        victory_color=_resolve_team_victory_color(enemy_team_id),
        patron_icon_png=enemy_patron_icon,
        players=enemy_team,
        heading_y=_ENEMY_TEAM_HEADING_Y,
        rows_y0=_ENEMY_TEAM_ROWS_Y0,
        font_heading=font_heading,
        font_col=font_col,
        font_player_primary=font_player_primary,
        font_hero_sub=font_hero_sub,
        font_stat=font_stat,
        font_mvp=font_mvp,
    )

    if theme.paint is not None:
        theme.paint(
            canvas,
            (_AVATAR_X, _AVATAR_Y, _AVATAR_X + _AVATAR_SIZE, _AVATAR_Y + _AVATAR_SIZE),
        )

    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue()
