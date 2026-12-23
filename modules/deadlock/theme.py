"""Theme registry, SQLite theme resolver, and seasonal painters for Deadlock cards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import random
import sqlite3
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from PIL import Image

CardPainter = Callable[["Image.Image", tuple[int, int, int, int] | None], None]

CARD_THEME_CONFIG_KEY = "dl.card_theme"

# Christmas theme palette
COLOR_CHRISTMAS_FRAME = "#F0C96A"
COLOR_CHRISTMAS_RED = "#D3494F"
COLOR_CHRISTMAS_GREEN = "#4AA879"
COLOR_CHRISTMAS_CREAM = "#F5EADD"
COLOR_CHRISTMAS_SNOW = "#818D9C"

# Shared Christmas painter geometry constants
CHRISTMAS_MARGIN = 24
CHRISTMAS_SNOW_RIGHT_INSET = 23
CHRISTMAS_FRAME_INSET = 7
CHRISTMAS_FRAME_RADIUS = 4
CHRISTMAS_FRAME_WIDTH = 1
CHRISTMAS_CORNER_BOX_OUTER = 12
CHRISTMAS_CORNER_BOX_INNER = 24
CHRISTMAS_SNOW_COUNT = 96
CHRISTMAS_SNOW_SEED = 1225
CHRISTMAS_SNOW_DIAMETERS: tuple[int, ...] = (1, 2)
CHRISTMAS_HAT_OFFSETS: tuple[int, int, int, int] = (36, -20, 92, 12)


@dataclass(frozen=True)
class Theme:
    """Visual theme definition for Deadlock picture cards."""

    slug: str
    label: str
    paint: CardPainter | None = None


def christmas_corner_boxes(
    width: int,
    height: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return the four half-open corner holly/ornament boxes for a W x H canvas."""
    outer = CHRISTMAS_CORNER_BOX_OUTER
    inner = CHRISTMAS_CORNER_BOX_INNER
    return (
        (outer, outer, inner, inner),
        (width - inner, outer, width - outer, inner),
        (outer, height - inner, inner, height - outer),
        (width - inner, height - inner, width - outer, height - outer),
    )


def christmas_hat_box(
    avatar_box: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """Return the half-open Santa hat box derived from an avatar box, or None."""
    if avatar_box is None:
        return None
    left, top, _right, _bottom = avatar_box
    dx0, dy0, dx1, dy1 = CHRISTMAS_HAT_OFFSETS
    return (left + dx0, top + dy0, left + dx1, top + dy1)


def is_in_christmas_margin(x: int, y: int, width: int, height: int) -> bool:
    """Return True if pixel (x, y) lies in the 24 px outer margins."""
    return (
        x < CHRISTMAS_MARGIN
        or x >= width - CHRISTMAS_MARGIN
        or y < CHRISTMAS_MARGIN
        or y >= height - CHRISTMAS_MARGIN
    )


def is_in_christmas_snow_margin(x: int, y: int, width: int, height: int) -> bool:
    """Return True if pixel (x, y) lies wholly clear of the panel border."""
    return (
        x < CHRISTMAS_MARGIN
        or x >= width - CHRISTMAS_SNOW_RIGHT_INSET
        or y < CHRISTMAS_MARGIN
        or y >= height - CHRISTMAS_SNOW_RIGHT_INSET
    )


def _point_in_box(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _render_holly_corner(box_w: int, box_h: int, *, flip_x: bool, flip_y: bool) -> Image.Image:
    from PIL import Image, ImageDraw

    scale = 4
    sw, sh = box_w * scale, box_h * scale
    tile = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)

    # Top-left canonical orientation: two holly leaves fanning right and down
    # from the inner corner with a 3-berry cluster and gold glint.
    draw.polygon(
        [
            (int(sw * 0.28), int(sh * 0.24)),
            (int(sw * 0.56), int(sh * 0.08)),
            (int(sw * 0.94), int(sh * 0.22)),
            (int(sw * 0.66), int(sh * 0.44)),
        ],
        fill=COLOR_CHRISTMAS_GREEN,
    )
    draw.polygon(
        [
            (int(sw * 0.24), int(sh * 0.28)),
            (int(sw * 0.08), int(sh * 0.56)),
            (int(sw * 0.22), int(sh * 0.94)),
            (int(sw * 0.44), int(sh * 0.66)),
        ],
        fill=COLOR_CHRISTMAS_GREEN,
    )
    # Leaf center veins in subtle gold highlight
    draw.line(
        [(int(sw * 0.34), int(sh * 0.25)), (int(sw * 0.78), int(sh * 0.23))],
        fill=COLOR_CHRISTMAS_FRAME,
        width=max(1, scale // 2),
    )
    draw.line(
        [(int(sw * 0.25), int(sh * 0.34)), (int(sw * 0.23), int(sh * 0.78))],
        fill=COLOR_CHRISTMAS_FRAME,
        width=max(1, scale // 2),
    )

    # Three berries clustered at the corner stem
    berry_r = sw * 0.14
    for cx, cy in (
        (sw * 0.24, sh * 0.24),
        (sw * 0.42, sh * 0.34),
        (sw * 0.34, sh * 0.44),
    ):
        draw.ellipse(
            (cx - berry_r, cy - berry_r, cx + berry_r, cy + berry_r),
            fill=COLOR_CHRISTMAS_RED,
        )

    # Crisp gold highlight glint on the main berry
    glint_r = max(1.0, sw * 0.05)
    gx, gy = sw * 0.21, sh * 0.20
    draw.ellipse(
        (gx - glint_r, gy - glint_r, gx + glint_r, gy + glint_r),
        fill=COLOR_CHRISTMAS_FRAME,
    )

    if flip_x:
        tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if flip_y:
        tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    return tile.resize((box_w, box_h), resample=Image.Resampling.LANCZOS)


def _render_santa_hat(hat_w: int, hat_h: int) -> Image.Image:
    from PIL import Image, ImageDraw

    scale = 4
    sw, sh = hat_w * scale, hat_h * scale
    layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Red cap crown curving from left side of brim up and drooping toward right pom-pom.
    crown_points = [
        (int(sw * 0.12), int(sh * 0.78)),
        (int(sw * 0.18), int(sh * 0.40)),
        (int(sw * 0.32), int(sh * 0.12)),
        (int(sw * 0.50), int(sh * 0.04)),
        (int(sw * 0.68), int(sh * 0.12)),
        (int(sw * 0.84), int(sh * 0.34)),
        (int(sw * 0.90), int(sh * 0.52)),
        (int(sw * 0.78), int(sh * 0.56)),
        (int(sw * 0.72), int(sh * 0.42)),
        (int(sw * 0.66), int(sh * 0.78)),
    ]
    draw.polygon(crown_points, fill=COLOR_CHRISTMAS_RED)

    # Soft highlight rib along the upper crown curve
    draw.line(
        [
            (int(sw * 0.26), int(sh * 0.34)),
            (int(sw * 0.44), int(sh * 0.16)),
            (int(sw * 0.64), int(sh * 0.20)),
        ],
        fill=COLOR_CHRISTMAS_FRAME,
        width=max(2, scale // 2),
        joint="curve",
    )

    # Plush cream brim spanning the lower 8 px (local y = 24..32 on a 32 px hat box)
    brim_y0 = int(sh * 0.75)
    brim_y1 = sh - 1
    draw.rounded_rectangle(
        (int(sw * 0.05), brim_y0, int(sw * 0.79), brim_y1),
        radius=max(4, (brim_y1 - brim_y0) // 2),
        fill=COLOR_CHRISTMAS_CREAM,
    )

    # Gold stitch accent line just above the brim
    draw.line(
        [(int(sw * 0.11), brim_y0), (int(sw * 0.73), brim_y0)],
        fill=COLOR_CHRISTMAS_FRAME,
        width=max(1, scale // 2),
    )

    # Fluffy cream pom-pom at the drooping tip on the right
    pom_cx = sw * 0.88
    pom_cy = sh * 0.54
    pom_r = min(sw * 0.105, sh * 0.19)
    draw.ellipse(
        (pom_cx - pom_r, pom_cy - pom_r, pom_cx + pom_r, pom_cy + pom_r),
        fill=COLOR_CHRISTMAS_CREAM,
    )
    # Subtle highlight on pom-pom
    hg_r = pom_r * 0.28
    draw.ellipse(
        (
            pom_cx - pom_r * 0.32 - hg_r,
            pom_cy - pom_r * 0.32 - hg_r,
            pom_cx - pom_r * 0.32 + hg_r,
            pom_cy - pom_r * 0.32 + hg_r,
        ),
        fill=COLOR_CHRISTMAS_FRAME,
    )

    return layer.resize((hat_w, hat_h), resample=Image.Resampling.LANCZOS)


def _paint_christmas(
    canvas: Image.Image,
    avatar_box: tuple[int, int, int, int] | None,
) -> None:
    """Paint Christmas margin snow, gold frame, corner holly, and optional avatar hat."""
    from PIL import Image, ImageDraw

    width, height = canvas.size
    corner_boxes = christmas_corner_boxes(width, height)

    # 1. Build the exact frame pixel mask so snow stays completely clear of the frame.
    frame_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    frame_draw = ImageDraw.Draw(frame_layer)
    inset = CHRISTMAS_FRAME_INSET
    frame_draw.rounded_rectangle(
        (inset, inset, width - inset - 1, height - inset - 1),
        radius=CHRISTMAS_FRAME_RADIUS,
        outline=COLOR_CHRISTMAS_FRAME,
        width=CHRISTMAS_FRAME_WIDTH,
    )
    frame_alpha = frame_layer.getchannel("A").load()

    # 2. Place deterministic snow dots wholly inside the snow-safe margins,
    #    clear of the frame and the four corner boxes.
    rng = random.Random(CHRISTMAS_SNOW_SEED)
    snow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    snow_draw = ImageDraw.Draw(snow_layer)
    occupied: set[tuple[int, int]] = set()

    # Weight candidate edge selection by perimeter length for even distribution.
    edges = ("top", "bottom", "left", "right")
    edge_weights = (width, width, height, height)
    placed = 0
    attempts = 0
    max_attempts = CHRISTMAS_SNOW_COUNT * 200

    while placed < CHRISTMAS_SNOW_COUNT and attempts < max_attempts:
        attempts += 1
        diameter = rng.choice(CHRISTMAS_SNOW_DIAMETERS)
        edge = rng.choices(edges, weights=edge_weights, k=1)[0]
        if edge == "top":
            x = rng.randrange(0, width - diameter + 1)
            y = rng.randrange(0, CHRISTMAS_MARGIN - diameter + 1)
        elif edge == "bottom":
            x = rng.randrange(0, width - diameter + 1)
            y = rng.randrange(height - CHRISTMAS_SNOW_RIGHT_INSET, height - diameter + 1)
        elif edge == "left":
            x = rng.randrange(0, CHRISTMAS_MARGIN - diameter + 1)
            y = rng.randrange(0, height - diameter + 1)
        else:
            x = rng.randrange(width - CHRISTMAS_SNOW_RIGHT_INSET, width - diameter + 1)
            y = rng.randrange(0, height - diameter + 1)

        pixels = [
            (px, py)
            for px in range(x, x + diameter)
            for py in range(y, y + diameter)
        ]

        valid = True
        for px, py in pixels:
            if not is_in_christmas_snow_margin(px, py, width, height):
                valid = False
                break
            if frame_alpha[px, py] > 0:
                valid = False
                break
            if any(_point_in_box(px, py, box) for box in corner_boxes):
                valid = False
                break
            if (px, py) in occupied:
                valid = False
                break

        if not valid:
            continue

        for px, py in pixels:
            occupied.add((px, py))
        if diameter == 1:
            snow_draw.point((x, y), fill=COLOR_CHRISTMAS_SNOW)
        else:
            snow_draw.rectangle(
                (x, y, x + diameter - 1, y + diameter - 1),
                fill=COLOR_CHRISTMAS_SNOW,
            )
        placed += 1

    canvas.alpha_composite(snow_layer)
    canvas.alpha_composite(frame_layer)

    # 3. Four corner holly/ornament marks
    corner_flips = (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    )
    for (bx0, by0, bx1, by1), (flip_x, flip_y) in zip(corner_boxes, corner_flips):
        tile = _render_holly_corner(bx1 - bx0, by1 - by0, flip_x=flip_x, flip_y=flip_y)
        canvas.alpha_composite(tile, dest=(bx0, by0))

    # 4. Santa hat perched on top of the avatar circle when avatar_box is supplied
    hat_box = christmas_hat_box(avatar_box)
    if hat_box is not None:
        hx0, hy0, hx1, hy1 = hat_box
        hat_w = hx1 - hx0
        hat_h = hy1 - hy0
        if hat_w > 0 and hat_h > 0:
            hat_img = _render_santa_hat(hat_w, hat_h)
            src_x0 = max(0, -hx0)
            src_y0 = max(0, -hy0)
            src_x1 = min(hat_w, width - hx0)
            src_y1 = min(hat_h, height - hy0)
            if src_x0 < src_x1 and src_y0 < src_y1:
                dest_x = max(0, hx0)
                dest_y = max(0, hy0)
                if (src_x0, src_y0, src_x1, src_y1) != (0, 0, hat_w, hat_h):
                    hat_img = hat_img.crop((src_x0, src_y0, src_x1, src_y1))
                canvas.alpha_composite(hat_img, dest=(dest_x, dest_y))


DEFAULT_THEME = Theme(slug="default", label="Default", paint=None)
CHRISTMAS_THEME = Theme(slug="christmas", label="Christmas", paint=_paint_christmas)

THEMES: Mapping[str, Theme] = MappingProxyType(
    {
        DEFAULT_THEME.slug: DEFAULT_THEME,
        CHRISTMAS_THEME.slug: CHRISTMAS_THEME,
    }
)


def resolve_card_theme(conn: Any) -> Theme:
    """Resolve the active Deadlock card theme from SQLite config, defaulting safely."""
    if conn is None:
        return DEFAULT_THEME
    try:
        row = conn.execute(
            "SELECT value_json FROM config WHERE key = ?",
            (CARD_THEME_CONFIG_KEY,),
        ).fetchone()
        if row is None:
            return DEFAULT_THEME
        slug = json.loads(row[0])
    except (sqlite3.Error, ValueError, TypeError):
        return DEFAULT_THEME
    if not isinstance(slug, str):
        return DEFAULT_THEME
    return THEMES.get(slug, DEFAULT_THEME)
