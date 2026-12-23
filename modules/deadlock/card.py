"""Pure Pillow renderer for Deadlock player profile cards.

The bundled Inter fonts cover Latin, Greek, and Cyrillic; Steam names in other
scripts (such as CJK, Thai, or Arabic) or with emoji draw as empty boxes on the
card while the text embed renders them normally.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import datetime
import functools
import io
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont, ImageOps, UnidentifiedImageError

from modules.deadlock.theme import DEFAULT_THEME, Theme

CARD_WIDTH = 900
CARD_HEIGHT = 1404
MAX_IMAGE_DIMENSION = 4096
MAX_IMAGE_PIXELS = 4_000_000

COLOR_BG = "#14161A"
COLOR_PANEL = "#1B1D22"
COLOR_PANEL_BORDER = "#2A2D35"
COLOR_SURFACE = "#23262E"
COLOR_SURFACE_BORDER = "#2E323C"
COLOR_CHART_BG = "#17191E"
COLOR_GRID = "#2A2D37"
COLOR_TEXT_PRIMARY = "#F2F3F5"
COLOR_TEXT_SECONDARY = "#D0D4DC"
COLOR_TEXT_MUTED = "#949BA4"
COLOR_GOLD = "#C8A44B"
COLOR_TRACK = "#2A2D36"
COLOR_POSITIVE = "#43B581"
COLOR_NEGATIVE = "#ED4245"
COLOR_MATCH_WIN_GRADIENT_TOP = "#2A4B40"
COLOR_MATCH_WIN_GRADIENT_BOTTOM = "#172A24"
COLOR_MATCH_WIN_BORDER = "#6BE0B8"
COLOR_MATCH_WIN_GLOW = "#43B581"
COLOR_MATCH_LOSS_GRADIENT_TOP = "#5B2930"
COLOR_MATCH_LOSS_GRADIENT_BOTTOM = "#2C161A"
COLOR_MATCH_LOSS_BORDER = "#FF6F75"
COLOR_MATCH_LOSS_GLOW = "#ED4245"
MATCH_ROW_CORNER_RADIUS = 12
MATCH_ROW_GLOW_ALPHA = 150
MATCH_ROW_GLOW_BLUR_RADIUS = 6
MATCH_ROW_GLOW_PADDING = 18
MATCH_ROW_GLOSS_ALPHA = 18
MATCH_ROW_GLOSS_HEIGHT_RATIO = 0.55

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_FONT_PATHS = {
    "regular": _ASSETS_DIR / "Inter-Regular.ttf",
    "semibold": _ASSETS_DIR / "Inter-SemiBold.ttf",
}

_TIER_NAMES = {
    1: "Initiate",
    2: "Seeker",
    3: "Alchemist",
    4: "Arcanist",
    5: "Ritualist",
    6: "Emissary",
    7: "Archon",
    8: "Oracle",
    9: "Phantom",
    10: "Ascendant",
    11: "Eternus",
}


@dataclass(frozen=True)
class RecentMatch:
    """Validated summary of one recent Deadlock match for the profile card."""

    hero_name: str = ""
    won: bool | None = None
    kills: int | None = None
    deaths: int | None = None
    assists: int | None = None
    net_worth: int | None = None
    duration_s: int | None = None
    hero_icon_png: bytes | None = None
    mode_initial: str = "?"


@dataclass(frozen=True)
class ProfileCardData:
    """Validated values needed to render a Deadlock profile card PNG."""

    player_name: str | None = None
    account_id: int | None = None
    season_name: str | None = None
    tier: int | None = None
    subrank: int | None = None
    rank_label: str | None = None
    top_percent: int | None = None
    ranked_wins: int | None = None
    ranked_losses: int | None = None
    ranked_coverage: str | None = None
    ranked_delta: int | None = None
    subrank_current_xp: int | None = None
    subrank_cap_xp: int | None = None
    normal_wins: int | None = None
    normal_losses: int | None = None
    street_brawl_wins: int | None = None
    street_brawl_losses: int | None = None
    chart_points: tuple[tuple[int, int], ...] = ()
    tier_labels: Mapping[int, str] = field(default_factory=lambda: MappingProxyType({}))
    recent_matches: tuple[RecentMatch, ...] = ()
    matches_last_30d: int | None = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@functools.lru_cache(maxsize=32)
def _load_font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    font_path = Path(_FONT_PATHS[weight])
    if not font_path.is_file():
        raise FileNotFoundError(f"Bundled font not found: {font_path}")
    return ImageFont.truetype(str(font_path), size=size)


def _clean_single_line(text: str | None) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = "".join(" " if ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F else ch for ch in text)
    return " ".join(cleaned.split())


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: float,
) -> str:
    cleaned = _clean_single_line(text)
    if not cleaned:
        return ""
    if draw.textlength(cleaned, font=font) <= max_width:
        return cleaned

    ellipsis = "\u2026"
    if draw.textlength(ellipsis, font=font) > max_width:
        return ""

    lo = 0
    hi = len(cleaned)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = cleaned[:mid].rstrip() + ellipsis
        if draw.textlength(candidate, font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1

    prefix = cleaned[:lo].rstrip()
    return (prefix + ellipsis) if prefix else ellipsis


def _format_spaced_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _format_winrate(wins: int, losses: int) -> str:
    total = wins + losses
    if total <= 0:
        return "N/A"
    return f"{(wins / total) * 100:.1f}%"


def _format_duration(seconds: int | None) -> str:
    if not (_is_int(seconds) and seconds >= 0):
        return "?"
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _badge_to_tier_index(badge: int) -> float:
    tier = badge // 10
    subrank = badge % 10
    if 1 <= subrank <= 6:
        return tier + (subrank - 1) / 6.0
    return float(tier)


def _resolve_tier_labels(tier_labels: Mapping[int, str] | None) -> dict[int, str]:
    if isinstance(tier_labels, Mapping):
        resolved: dict[int, str] = {}
        for tier, raw_label in tier_labels.items():
            if not _is_int(tier):
                continue
            cleaned = _clean_single_line(raw_label)
            if cleaned:
                resolved[tier] = cleaned
        if resolved:
            return resolved
    return dict(_TIER_NAMES)


def _tier_boundary_label(tier: int, tier_labels: Mapping[int, str] | None = None) -> str | None:
    labels = tier_labels if tier_labels is not None else _TIER_NAMES
    return labels.get(tier)


def _decode_image(raw_bytes: bytes | None) -> Image.Image | None:
    if not raw_bytes or not isinstance(raw_bytes, (bytes, bytearray)):
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if (
                width <= 0
                or height <= 0
                or width > MAX_IMAGE_DIMENSION
                or height > MAX_IMAGE_DIMENSION
                or width * height > MAX_IMAGE_PIXELS
            ):
                return None
            img.load()
            return img.convert("RGBA")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        return None


def _circle_mask(size: int) -> Image.Image:
    scale = 4
    hi_res = Image.new("L", (size * scale, size * scale), 0)
    mask_draw = ImageDraw.Draw(hi_res)
    mask_draw.ellipse((0, 0, size * scale - 1, size * scale - 1), fill=255)
    return hi_res.resize((size, size), resample=Image.Resampling.LANCZOS)


def _draw_avatar(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    avatar_png: bytes | None,
    display_name: str,
    x: int,
    y: int,
    size: int,
) -> None:
    avatar_img = _decode_image(avatar_png)
    if avatar_img is not None:
        fitted = ImageOps.fit(avatar_img, (size, size), method=Image.Resampling.LANCZOS)
        mask = _circle_mask(size)
        canvas.paste(fitted, (x, y), mask)
        draw.ellipse((x, y, x + size - 1, y + size - 1), outline="#383C47", width=2)
        return

    draw.ellipse(
        (x, y, x + size - 1, y + size - 1),
        fill=COLOR_SURFACE,
        outline="#383C47",
        width=2,
    )
    initial = next((ch.upper() for ch in display_name if not ch.isspace()), "?")
    font = _load_font("semibold", 54)
    draw.text(
        (x + size / 2, y + size / 2),
        initial,
        font=font,
        fill=COLOR_TEXT_PRIMARY,
        anchor="mm",
    )


def _draw_emblem(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    emblem_png: bytes | None,
    x: int,
    y: int,
    size: int,
) -> None:
    emblem_img = _decode_image(emblem_png)
    if emblem_img is not None:
        contained = ImageOps.contain(emblem_img, (size, size), method=Image.Resampling.LANCZOS)
        ox = x + (size - contained.width) // 2
        oy = y + (size - contained.height) // 2
        canvas.paste(contained, (ox, oy), contained)
        return

    draw.rounded_rectangle(
        (x, y, x + size - 1, y + size - 1),
        radius=20,
        fill=COLOR_SURFACE,
        outline=COLOR_SURFACE_BORDER,
        width=2,
    )


def _draw_hero_portrait(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    portrait_png: bytes | None,
    hero_name: str,
    x: int,
    y: int,
    size: int,
) -> None:
    mask = _circle_mask(size)
    portrait_img = _decode_image(portrait_png)
    if portrait_img is not None:
        fitted = ImageOps.fit(portrait_img, (size, size), method=Image.Resampling.LANCZOS)
        backing = Image.new("RGBA", (size, size), COLOR_SURFACE_BORDER)
        composited = Image.alpha_composite(backing, fitted)
        canvas.paste(composited, (x, y), mask)
        return

    circle = Image.new("RGBA", (size, size), COLOR_SURFACE_BORDER)
    canvas.paste(circle, (x, y), mask)
    initial = next((ch.upper() for ch in hero_name if not ch.isspace()), "?")
    font = _load_font("semibold", 16)
    draw.text(
        (x + size / 2, y + size / 2),
        initial,
        font=font,
        fill=COLOR_TEXT_MUTED,
        anchor="mm",
    )


def _draw_match_row_glow(
    canvas: Image.Image,
    *,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    glow_color: str,
) -> None:
    row_w = x1 - x0 + 1
    row_h = y1 - y0 + 1
    pad = MATCH_ROW_GLOW_PADDING
    glow_w = row_w + 2 * pad
    glow_h = row_h + 2 * pad

    alpha_mask = Image.new("L", (glow_w, glow_h), 0)
    ImageDraw.Draw(alpha_mask).rounded_rectangle(
        (pad, pad, pad + row_w - 1, pad + row_h - 1),
        radius=MATCH_ROW_CORNER_RADIUS,
        fill=MATCH_ROW_GLOW_ALPHA,
    )
    blurred_alpha = alpha_mask.filter(
        ImageFilter.GaussianBlur(radius=MATCH_ROW_GLOW_BLUR_RADIUS)
    )
    r, g, b = ImageColor.getrgb(glow_color)
    glow_layer = Image.new("RGBA", (glow_w, glow_h), (r, g, b, 255))
    glow_layer.putalpha(blurred_alpha)
    canvas.alpha_composite(glow_layer, dest=(x0 - pad, y0 - pad))


def _draw_match_row_background(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    top_color: str,
    bottom_color: str,
    border_color: str,
) -> None:
    row_w = x1 - x0 + 1
    row_h = y1 - y0 + 1
    top_r, top_g, top_b = ImageColor.getrgb(top_color)
    bot_r, bot_g, bot_b = ImageColor.getrgb(bottom_color)

    gradient_strip = Image.new("RGBA", (1, row_h))
    gloss_strip = Image.new("RGBA", (1, row_h))
    denom = max(1, row_h - 1)
    gloss_span = row_h * MATCH_ROW_GLOSS_HEIGHT_RATIO

    for ly in range(row_h):
        t = ly / denom
        r = round(top_r + (bot_r - top_r) * t)
        g = round(top_g + (bot_g - top_g) * t)
        b = round(top_b + (bot_b - top_b) * t)
        gradient_strip.putpixel((0, ly), (r, g, b, 255))

        gloss_alpha = (
            round(MATCH_ROW_GLOSS_ALPHA * (1.0 - ly / gloss_span))
            if ly < gloss_span
            else 0
        )
        gloss_strip.putpixel((0, ly), (255, 255, 255, gloss_alpha))

    composited_strip = Image.alpha_composite(gradient_strip, gloss_strip)
    row_layer = composited_strip.resize((row_w, row_h), resample=Image.Resampling.NEAREST)

    rounded_mask = Image.new("L", (row_w, row_h), 0)
    ImageDraw.Draw(rounded_mask).rounded_rectangle(
        (0, 0, row_w - 1, row_h - 1),
        radius=MATCH_ROW_CORNER_RADIUS,
        fill=255,
    )
    row_layer.putalpha(rounded_mask)
    canvas.alpha_composite(row_layer, dest=(x0, y0))

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=MATCH_ROW_CORNER_RADIUS,
        outline=border_color,
        width=1,
    )


def _draw_progress_bar(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    current_xp: int | None,
    cap_xp: int | None,
) -> None:
    radius = height // 2
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=radius,
        fill=COLOR_TRACK,
    )
    if not (_is_int(current_xp) and current_xp >= 0 and _is_int(cap_xp) and cap_xp > 0):
        return

    ratio = max(0.0, min(1.0, current_xp / cap_xp))
    fill_width = int(round(width * ratio))
    if fill_width <= 0:
        return

    # Clip the filled bar against the rounded track mask so narrow fills stay clean.
    track_mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(track_mask).rounded_rectangle(
        (0, 0, width - 1, height - 1),
        radius=radius,
        fill=255,
    )
    fill_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fill_draw = ImageDraw.Draw(fill_layer)
    fill_radius = min(radius, max(1, fill_width // 2))
    fill_draw.rounded_rectangle(
        (0, 0, fill_width - 1, height - 1),
        radius=fill_radius,
        fill=COLOR_GOLD,
    )
    fill_layer.putalpha(
        Image.composite(
            fill_layer.getchannel("A"),
            Image.new("L", (width, height), 0),
            track_mask,
        )
    )
    canvas.paste(fill_layer, (x, y), fill_layer)


def _format_utc_short_date(ts: int) -> str:
    try:
        dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        return dt.strftime("%b %d")
    except (OSError, OverflowError, ValueError):
        return ""


def _draw_chart(
    draw: ImageDraw.ImageDraw,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    chart_points: tuple[tuple[int, int], ...],
    tier_labels: Mapping[int, str] | None = None,
) -> None:
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=12,
        fill=COLOR_CHART_BG,
        outline=COLOR_PANEL_BORDER,
        width=1,
    )

    valid_points = [
        (ts, badge)
        for ts, badge in chart_points
        if _is_int(ts) and _is_int(badge) and badge > 0
    ]
    valid_points.sort(key=lambda item: item[0])

    if len(valid_points) < 2:
        empty_font = _load_font("regular", 22)
        draw.text(
            (x + width / 2, y + height / 2),
            "Not enough ranked matches this season",
            font=empty_font,
            fill=COLOR_TEXT_MUTED,
            anchor="mm",
        )
        return

    axis_font = _load_font("regular", 14)

    plot_x0 = x + 104
    plot_x1 = x + width - 24
    plot_y0 = y + 20
    plot_y1 = y + height - 34
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    resolved_tier_labels = _resolve_tier_labels(tier_labels)
    max_named_tier = max(resolved_tier_labels)

    tier_values = [_badge_to_tier_index(badge) for _, badge in valid_points]
    min_val = min(tier_values)
    max_val = max(tier_values)

    tier_lo = max(0, math.floor(min_val))
    raw_tier_hi = max(tier_lo + 1, math.floor(max_val) + 1)
    if tier_lo <= max_named_tier:
        tier_hi = min(raw_tier_hi, max_named_tier)
    else:
        tier_hi = raw_tier_hi

    if tier_hi == tier_lo and max_val <= float(tier_hi) and tier_lo > 0:
        tier_lo -= 1

    y_lo = float(tier_lo)
    if max_val > float(tier_hi):
        y_hi = max(max_val, float(tier_hi) + 5.0 / 6.0)
    else:
        y_hi = float(tier_hi)
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0

    span_tiers = tier_hi - tier_lo
    step = math.ceil(span_tiers / 5) if span_tiers > 5 else 1

    grid_tiers = list(range(tier_lo, tier_hi + 1, step))
    if grid_tiers[-1] != tier_hi:
        grid_tiers.append(tier_hi)

    def _map_y(val: float) -> float:
        frac = (val - y_lo) / (y_hi - y_lo)
        return plot_y1 - frac * plot_h

    for tier_boundary in grid_tiers:
        gy = _map_y(float(tier_boundary))
        draw.line([(plot_x0, gy), (plot_x1, gy)], fill=COLOR_GRID, width=1)
        raw_label = _tier_boundary_label(tier_boundary, resolved_tier_labels)
        if not raw_label:
            continue
        label = _truncate_text(
            draw,
            raw_label,
            axis_font,
            90,
        )
        if label:
            draw.text(
                (plot_x0 - 10, gy),
                label,
                font=axis_font,
                fill=COLOR_TEXT_MUTED,
                anchor="rm",
            )

    min_t = valid_points[0][0]
    max_t = valid_points[-1][0]

    coords: list[tuple[float, float]] = []
    if max_t == min_t:
        count = len(valid_points)
        for idx, (_, badge) in enumerate(valid_points):
            px = plot_x0 + (idx / max(1, count - 1)) * plot_w
            py = _map_y(_badge_to_tier_index(badge))
            coords.append((px, py))
    else:
        time_span = max_t - min_t
        for ts, badge in valid_points:
            px = plot_x0 + ((ts - min_t) / time_span) * plot_w
            py = _map_y(_badge_to_tier_index(badge))
            coords.append((px, py))

    draw.line(coords, fill=COLOR_GOLD, width=3, joint="curve")

    marker_points = coords if len(coords) <= 40 else [coords[0], coords[-1]]
    for px, py in marker_points:
        r = 4
        draw.ellipse(
            (px - r, py - r, px + r, py + r),
            fill=COLOR_GOLD,
            outline=COLOR_CHART_BG,
            width=1,
        )

    tick_specs: list[tuple[float, str, str]] = []
    if max_t > min_t:
        for tick_count in (5, 4, 3, 2):
            candidates: list[tuple[float, str, str]] = []
            for idx in range(tick_count):
                frac = idx / (tick_count - 1)
                tx = plot_x0 + frac * plot_w
                if idx == 0:
                    ts = min_t
                    anchor = "lt"
                elif idx == tick_count - 1:
                    ts = max_t
                    anchor = "rt"
                else:
                    ts = int(round(min_t + frac * (max_t - min_t)))
                    anchor = "mt"
                candidates.append((tx, _format_utc_short_date(ts), anchor))
            labels = [label for _, label, _ in candidates]
            if all(labels) and len(set(labels)) == tick_count:
                tick_specs = candidates
                break

    if not tick_specs:
        left_label = _format_utc_short_date(min_t) or "Start"
        right_label = _format_utc_short_date(max_t) or "Latest"
        tick_specs = [
            (plot_x0, left_label, "lt"),
            (plot_x1, right_label, "rt"),
        ]

    for tx, label, anchor in tick_specs:
        draw.line([(tx, plot_y1), (tx, plot_y1 + 5)], fill=COLOR_TEXT_MUTED, width=1)
        draw.text(
            (tx, plot_y1 + 10),
            label,
            font=axis_font,
            fill=COLOR_TEXT_MUTED,
            anchor=anchor,
        )


def render_profile_card(
    data: ProfileCardData,
    *,
    avatar_png: bytes | None = None,
    emblem_png: bytes | None = None,
    theme: Theme = DEFAULT_THEME,
) -> bytes:
    """Render a Deadlock player profile card as PNG bytes."""
    canvas = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), COLOR_BG)
    draw = ImageDraw.Draw(canvas)

    # Main rounded panel
    draw.rounded_rectangle(
        (24, 24, CARD_WIDTH - 24, CARD_HEIGHT - 24),
        radius=24,
        fill=COLOR_PANEL,
        outline=COLOR_PANEL_BORDER,
        width=1,
    )

    font_name = _load_font("semibold", 40)
    font_rank = _load_font("semibold", 28)
    font_stat_value = _load_font("semibold", 30)
    font_mode_name = _load_font("semibold", 26)
    font_match_hero = _load_font("semibold", 22)
    font_season = _load_font("regular", 24)
    font_xp = _load_font("regular", 24)
    font_mode_value = _load_font("regular", 24)
    font_account = _load_font("regular", 22)
    font_match_value = _load_font("regular", 22)
    font_label = _load_font("regular", 18)

    # Resolve header strings safely (never "None")
    cleaned_name = _clean_single_line(data.player_name)
    if cleaned_name:
        display_name = cleaned_name
    elif _is_int(data.account_id):
        display_name = f"Account {data.account_id}"
    else:
        display_name = "Unknown"

    account_text = f"ID {data.account_id}" if _is_int(data.account_id) else "ID unknown"

    cleaned_season = _clean_single_line(data.season_name)
    season_text = cleaned_season if cleaned_season else "Season unknown"

    cleaned_rank = _clean_single_line(data.rank_label)
    if cleaned_rank:
        rank_label = cleaned_rank
    elif data.tier == 0:
        rank_label = "Unranked"
    else:
        rank_label = "Unknown"

    # Header: Avatar (128x128 at 48, 48)
    _draw_avatar(
        canvas,
        draw,
        avatar_png=avatar_png,
        display_name=display_name,
        x=48,
        y=48,
        size=128,
    )

    # Header: Rank emblem (160x160 at top right) + label below
    emblem_size = 160
    emblem_x = CARD_WIDTH - 48 - emblem_size  # 692
    emblem_y = 48
    _draw_emblem(
        canvas,
        draw,
        emblem_png=emblem_png,
        x=emblem_x,
        y=emblem_y,
        size=emblem_size,
    )

    rank_label_fitted = _truncate_text(draw, rank_label, font_rank, 210)
    draw.text(
        (emblem_x + emblem_size / 2, emblem_y + emblem_size + 12),
        rank_label_fitted,
        font=font_rank,
        fill=COLOR_TEXT_PRIMARY,
        anchor="mt",
    )

    # Header: Name, account ID, season name to the right of avatar
    text_x = 200
    text_max_w = emblem_x - text_x - 20  # 472

    name_fitted = _truncate_text(draw, display_name, font_name, text_max_w)
    draw.text((text_x, 54), name_fitted, font=font_name, fill=COLOR_TEXT_PRIMARY, anchor="lt")

    account_fitted = _truncate_text(draw, account_text, font_account, text_max_w)
    draw.text((text_x, 112), account_fitted, font=font_account, fill=COLOR_TEXT_MUTED, anchor="lt")

    season_fitted = _truncate_text(draw, season_text, font_season, text_max_w)
    draw.text((text_x, 148), season_fitted, font=font_season, fill=COLOR_TEXT_MUTED, anchor="lt")

    if _is_int(data.matches_last_30d) and data.matches_last_30d >= 0:
        noun = "match" if data.matches_last_30d == 1 else "matches"
        matches_30d_text = f"{data.matches_last_30d:,} {noun} in the last 30 days"
        matches_30d_fitted = _truncate_text(draw, matches_30d_text, font_account, text_max_w)
        draw.text(
            (text_x, 184),
            matches_30d_fitted,
            font=font_account,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )

    # Three stat blocks in a row
    block_y = 272
    block_h = 112
    block_w = 256
    block_gap = 18

    if _is_int(data.top_percent):
        top_value = "Top <1%" if data.top_percent <= 0 else f"Top {data.top_percent}%"
        top_sub = "of ranked players"
    else:
        top_value = "unknown"
        top_sub = ""

    is_partial_ranked = _clean_single_line(data.ranked_coverage).casefold() == "partial"
    if _is_int(data.ranked_wins) and _is_int(data.ranked_losses):
        ranked_value = f"{data.ranked_wins} W / {data.ranked_losses} L"
        winrate = _format_winrate(data.ranked_wins, data.ranked_losses)
        ranked_sub = (
            f"{winrate} \u00b7 partial history"
            if is_partial_ranked
            else f"{winrate} win rate"
        )
    else:
        ranked_value = "unknown"
        ranked_sub = "partial history" if is_partial_ranked else ""

    if _is_int(data.ranked_delta):
        if data.ranked_delta > 0:
            delta_value = f"+{data.ranked_delta}"
            delta_color = COLOR_POSITIVE
        elif data.ranked_delta < 0:
            delta_value = str(data.ranked_delta)
            delta_color = COLOR_NEGATIVE
        else:
            delta_value = "0"
            delta_color = COLOR_TEXT_PRIMARY
        delta_sub = "last match"
    else:
        delta_value = "-"
        delta_color = COLOR_TEXT_MUTED
        delta_sub = ""

    stat_blocks = [
        ("STANDING", top_value, COLOR_GOLD, top_sub),
        ("RANKED RECORD", ranked_value, COLOR_TEXT_PRIMARY, ranked_sub),
        ("RANKED DELTA", delta_value, delta_color, delta_sub),
    ]

    for idx, (label, value, value_color, subtext) in enumerate(stat_blocks):
        bx = 48 + idx * (block_w + block_gap)
        draw.rounded_rectangle(
            (bx, block_y, bx + block_w, block_y + block_h),
            radius=14,
            fill=COLOR_SURFACE,
            outline=COLOR_SURFACE_BORDER,
            width=1,
        )
        draw.text(
            (bx + 18, block_y + 16),
            label,
            font=font_label,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )
        fitted_val = _truncate_text(draw, value, font_stat_value, block_w - 36)
        draw.text(
            (bx + 18, block_y + 44),
            fitted_val,
            font=font_stat_value,
            fill=value_color,
            anchor="lt",
        )
        if subtext:
            fitted_sub = _truncate_text(draw, subtext, font_label, block_w - 36)
            draw.text(
                (bx + 18, block_y + 82),
                fitted_sub,
                font=font_label,
                fill=COLOR_TEXT_MUTED,
                anchor="lt",
            )

    # Subrank progress bar (omitted when XP values are unavailable)
    has_subrank_progress = (
        _is_int(data.subrank_current_xp)
        and data.subrank_current_xp >= 0
        and _is_int(data.subrank_cap_xp)
        and data.subrank_cap_xp > 0
    )
    if has_subrank_progress:
        progress_y = 408
        draw.text(
            (48, progress_y + 4),
            "SUBRANK PROGRESS",
            font=font_label,
            fill=COLOR_TEXT_MUTED,
            anchor="lt",
        )
        xp_text = (
            f"{_format_spaced_int(data.subrank_current_xp)} / "
            f"{_format_spaced_int(data.subrank_cap_xp)} XP"
        )
        draw.text(
            (CARD_WIDTH - 48, progress_y),
            xp_text,
            font=font_xp,
            fill=COLOR_TEXT_SECONDARY,
            anchor="rt",
        )
        _draw_progress_bar(
            canvas,
            draw,
            x=48,
            y=446,
            width=CARD_WIDTH - 96,  # 804
            height=24,
            current_xp=data.subrank_current_xp,
            cap_xp=data.subrank_cap_xp,
        )
        chart_heading_y = 502
        chart_y = 536
        chart_h = 220
    else:
        chart_heading_y = 414
        chart_y = 448
        chart_h = 308

    # Badge-over-time chart
    draw.text(
        (48, chart_heading_y),
        "RANK PROGRESSION",
        font=font_label,
        fill=COLOR_TEXT_MUTED,
        anchor="lt",
    )
    _draw_chart(
        draw,
        x=60,
        y=chart_y,
        width=780,
        height=chart_h,
        chart_points=data.chart_points,
        tier_labels=data.tier_labels,
    )

    # Two mode rows: Normal and Street Brawl
    draw.text(
        (48, 786),
        "MODES (RECORDED HISTORY)",
        font=font_label,
        fill=COLOR_TEXT_MUTED,
        anchor="lt",
    )

    def _mode_record_text(wins: int | None, losses: int | None) -> str:
        if not (_is_int(wins) and _is_int(losses)):
            return "unknown"
        return f"{wins} W / {losses} L  \u00b7  {_format_winrate(wins, losses)}"

    mode_rows = [
        ("Normal", _mode_record_text(data.normal_wins, data.normal_losses)),
        ("Street Brawl", _mode_record_text(data.street_brawl_wins, data.street_brawl_losses)),
    ]
    for idx, (mode_label, record_text) in enumerate(mode_rows):
        ry = 820 + idx * 82
        rh = 68
        draw.rounded_rectangle(
            (48, ry, CARD_WIDTH - 48, ry + rh),
            radius=12,
            fill=COLOR_SURFACE,
            outline=COLOR_SURFACE_BORDER,
            width=1,
        )
        draw.text(
            (72, ry + rh / 2),
            mode_label,
            font=font_mode_name,
            fill=COLOR_TEXT_PRIMARY,
            anchor="lm",
        )
        fitted_record = _truncate_text(draw, record_text, font_mode_value, 480)
        draw.text(
            (CARD_WIDTH - 72, ry + rh / 2),
            fitted_record,
            font=font_mode_value,
            fill=COLOR_TEXT_SECONDARY,
            anchor="rm",
        )

    # Recent matches section
    recent_heading_y = 1002
    draw.text(
        (48, recent_heading_y),
        "RECENT MATCHES",
        font=font_label,
        fill=COLOR_TEXT_MUTED,
        anchor="lt",
    )

    match_row_y0 = 1036
    match_row_h = 56
    match_row_gap = 10
    match_row_stride = match_row_h + match_row_gap
    recent_rows = tuple(data.recent_matches[:5])

    if not recent_rows:
        draw.rounded_rectangle(
            (48, match_row_y0, CARD_WIDTH - 48, match_row_y0 + match_row_h),
            radius=MATCH_ROW_CORNER_RADIUS,
            fill=COLOR_SURFACE,
            outline=COLOR_SURFACE_BORDER,
            width=1,
        )
        draw.text(
            (72, match_row_y0 + match_row_h / 2),
            "No recent matches",
            font=font_match_value,
            fill=COLOR_TEXT_MUTED,
            anchor="lm",
        )
    else:
        for col_x, col_label in (
            (528, "K/D/A"),
            (690, "SOULS"),
            (CARD_WIDTH - 72, "TIME"),
        ):
            draw.text(
                (col_x, recent_heading_y),
                col_label,
                font=font_label,
                fill=COLOR_TEXT_MUTED,
                anchor="rt",
            )
        row_x0 = 48
        row_x1 = CARD_WIDTH - 48
        for idx, match in enumerate(recent_rows):
            ry = match_row_y0 + idx * match_row_stride
            if match.won is True:
                _draw_match_row_glow(
                    canvas,
                    x0=row_x0,
                    y0=ry,
                    x1=row_x1,
                    y1=ry + match_row_h,
                    glow_color=COLOR_MATCH_WIN_GLOW,
                )
            elif match.won is False:
                _draw_match_row_glow(
                    canvas,
                    x0=row_x0,
                    y0=ry,
                    x1=row_x1,
                    y1=ry + match_row_h,
                    glow_color=COLOR_MATCH_LOSS_GLOW,
                )
        for idx, match in enumerate(recent_rows):
            ry = match_row_y0 + idx * match_row_stride
            cy = ry + match_row_h / 2
            if match.won is True:
                _draw_match_row_background(
                    canvas,
                    draw,
                    x0=row_x0,
                    y0=ry,
                    x1=row_x1,
                    y1=ry + match_row_h,
                    top_color=COLOR_MATCH_WIN_GRADIENT_TOP,
                    bottom_color=COLOR_MATCH_WIN_GRADIENT_BOTTOM,
                    border_color=COLOR_MATCH_WIN_BORDER,
                )
            elif match.won is False:
                _draw_match_row_background(
                    canvas,
                    draw,
                    x0=row_x0,
                    y0=ry,
                    x1=row_x1,
                    y1=ry + match_row_h,
                    top_color=COLOR_MATCH_LOSS_GRADIENT_TOP,
                    bottom_color=COLOR_MATCH_LOSS_GRADIENT_BOTTOM,
                    border_color=COLOR_MATCH_LOSS_BORDER,
                )
            else:
                draw.rounded_rectangle(
                    (row_x0, ry, row_x1, ry + match_row_h),
                    radius=MATCH_ROW_CORNER_RADIUS,
                    fill=COLOR_SURFACE,
                    outline=COLOR_SURFACE_BORDER,
                    width=1,
                )

            cleaned_hero = _clean_single_line(match.hero_name)
            hero_text = cleaned_hero if cleaned_hero else "unknown"
            portrait_size = 36
            portrait_x = 68
            portrait_y = ry + (match_row_h - portrait_size) // 2
            _draw_hero_portrait(
                canvas,
                draw,
                portrait_png=match.hero_icon_png,
                hero_name=hero_text,
                x=portrait_x,
                y=portrait_y,
                size=portrait_size,
            )
            hero_fitted = _truncate_text(draw, hero_text, font_match_hero, 206)
            draw.text(
                (116, cy),
                hero_fitted,
                font=font_match_hero,
                fill=COLOR_TEXT_PRIMARY,
                anchor="lm",
            )

            mode_text = (
                match.mode_initial
                if isinstance(match.mode_initial, str) and match.mode_initial in ("S", "R", "B")
                else "?"
            )
            draw.text(
                (360, cy),
                mode_text,
                font=font_match_hero,
                fill=COLOR_TEXT_PRIMARY,
                anchor="mm",
            )

            k_text = str(match.kills) if _is_int(match.kills) and match.kills >= 0 else "?"
            d_text = str(match.deaths) if _is_int(match.deaths) and match.deaths >= 0 else "?"
            a_text = str(match.assists) if _is_int(match.assists) and match.assists >= 0 else "?"
            kda_fitted = _truncate_text(
                draw,
                f"{k_text}/{d_text}/{a_text}",
                font_match_value,
                135,
            )
            draw.text(
                (528, cy),
                kda_fitted,
                font=font_match_value,
                fill=COLOR_TEXT_SECONDARY,
                anchor="rm",
            )

            nw_text = (
                f"{match.net_worth:,}"
                if _is_int(match.net_worth) and match.net_worth >= 0
                else "?"
            )
            nw_fitted = _truncate_text(draw, nw_text, font_match_value, 135)
            draw.text(
                (690, cy),
                nw_fitted,
                font=font_match_value,
                fill=COLOR_TEXT_SECONDARY,
                anchor="rm",
            )

            dur_fitted = _truncate_text(
                draw,
                _format_duration(match.duration_s),
                font_match_value,
                110,
            )
            draw.text(
                (CARD_WIDTH - 72, cy),
                dur_fitted,
                font=font_match_value,
                fill=COLOR_TEXT_SECONDARY,
                anchor="rm",
            )

    if theme.paint is not None:
        theme.paint(canvas, (48, 48, 176, 176))

    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue()
