"""Tests for Deadlock holiday card themes, resolver, and Christmas painter."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import asyncio
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageColor, ImageDraw

import modules.deadlock.cog as deadlock_cog
from modules.deadlock.card import (
    CARD_HEIGHT,
    CARD_WIDTH,
    COLOR_BG,
    COLOR_PANEL,
    COLOR_PANEL_BORDER,
    COLOR_SURFACE,
    ProfileCardData,
    RecentMatch,
    render_profile_card,
)
from modules.deadlock.matchcard import (
    MATCH_CARD_HEIGHT,
    MATCH_CARD_WIDTH,
    MatchCardData,
    MatchItem,
    MatchPlayer,
    QueriedPlayerStats,
    render_match_card,
)
from modules.deadlock.theme import (
    CARD_THEME_CONFIG_KEY,
    CHRISTMAS_FRAME_INSET,
    CHRISTMAS_FRAME_RADIUS,
    CHRISTMAS_FRAME_WIDTH,
    CHRISTMAS_MARGIN,
    CHRISTMAS_SNOW_COUNT,
    CHRISTMAS_SNOW_DIAMETERS,
    CHRISTMAS_SNOW_RIGHT_INSET,
    CHRISTMAS_SNOW_SEED,
    CHRISTMAS_THEME,
    COLOR_CHRISTMAS_FRAME,
    DEFAULT_THEME,
    THEMES,
    Theme,
    christmas_corner_boxes,
    christmas_hat_box,
    is_in_christmas_margin,
    is_in_christmas_snow_margin,
    resolve_card_theme,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
AVATAR_BOX = (48, 48, 176, 176)


def _make_sample_png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _profile_fixture() -> ProfileCardData:
    base_ts = 1_793_908_800
    hero_icon = _make_sample_png((64, 64), (90, 140, 210, 255))
    return ProfileCardData(
        player_name="xX_Sniper_Xx",
        account_id=408107262,
        season_name="Beta Season 2",
        tier=8,
        subrank=1,
        rank_label="Oracle I",
        top_percent=24,
        ranked_wins=14,
        ranked_losses=9,
        ranked_delta=120,
        subrank_current_xp=1240,
        subrank_cap_xp=2000,
        normal_wins=42,
        normal_losses=31,
        street_brawl_wins=8,
        street_brawl_losses=5,
        matches_last_30d=27,
        chart_points=(
            (base_ts + 3_600, 74),
            (base_ts + 86_400, 76),
            (base_ts + 172_800, 81),
            (base_ts + 259_200, 83),
            (base_ts + 345_600, 82),
            (base_ts + 432_000, 85),
        ),
        recent_matches=(
            RecentMatch(
                hero_name="Haze",
                won=True,
                kills=11,
                deaths=3,
                assists=8,
                net_worth=38_400,
                duration_s=1942,
                hero_icon_png=hero_icon,
                mode_initial="R",
            ),
            RecentMatch(
                hero_name="Abrams",
                won=False,
                kills=4,
                deaths=7,
                assists=12,
                net_worth=29_100,
                duration_s=2105,
                hero_icon_png=hero_icon,
                mode_initial="S",
            ),
        ),
    )


def _match_fixture(*, include_avatar: bool = True) -> MatchCardData:
    icon_blue = _make_sample_png((64, 64), (70, 130, 220, 255))
    icon_red = _make_sample_png((64, 64), (210, 75, 75, 255))
    avatar_png = _make_sample_png((128, 128), (180, 140, 80, 255)) if include_avatar else None
    item_png = _make_sample_png((64, 64), (220, 220, 220, 255))
    team0_patron = _make_sample_png((64, 64), (215, 165, 55, 255))
    team1_patron = _make_sample_png((64, 64), (75, 175, 225, 255))
    your_team = (
        MatchPlayer(
            account_id=193776855,
            team=0,
            hero_name="Calico",
            player_name="Zoidus",
            kills=12,
            deaths=4,
            assists=9,
            net_worth=41_200,
            level=30,
            won=True,
            is_queried=True,
            icon_png=icon_blue,
            assigned_lane=1,
            player_slot=1,
            player_damage=38_400,
            boss_damage=9_200,
            player_healing=6_815,
        ),
        MatchPlayer(
            account_id=101,
            team=0,
            hero_name="Abrams",
            player_name="TankMain",
            kills=5,
            deaths=5,
            assists=14,
            net_worth=34_668,
            level=29,
            won=True,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=4,
            player_slot=2,
            player_damage=24_100,
            boss_damage=4_300,
            player_healing=9_120,
        ),
    )
    enemy_team = (
        MatchPlayer(
            account_id=201,
            team=1,
            hero_name="Infernus",
            player_name="Blaze",
            kills=8,
            deaths=7,
            assists=6,
            net_worth=36_900,
            level=28,
            won=False,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=1,
            player_slot=7,
            player_damage=31_500,
            boss_damage=3_100,
            player_healing=4_200,
        ),
        MatchPlayer(
            account_id=202,
            team=1,
            hero_name="Seven",
            player_name="Volt",
            kills=6,
            deaths=9,
            assists=7,
            net_worth=33_100,
            level=27,
            won=False,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=4,
            player_slot=8,
            player_damage=28_700,
            boss_damage=5_050,
            player_healing=1_800,
        ),
    )
    return MatchCardData(
        match_id=98765432,
        start_time=1_794_000_000,
        duration_s=2145,
        match_mode=4,
        victory=True,
        queried_account_id=193776855,
        queried_player_name="Zoidus",
        queried_team=0,
        avatar_png=avatar_png,
        initial_rank_label="Oracle I",
        rank_change=140,
        queried_stats=QueriedPlayerStats(
            level=30,
            player_damage=38_400,
            player_damage_taken=22_100,
            player_healing=6_815,
        ),
        items=(
            MatchItem(item_id=1, name="Glass Cannon", icon_png=item_png),
            MatchItem(item_id=2, name="Leech", icon_png=item_png),
        ),
        soul_lead_series=(
            (0, 0, 0),
            (600, 14_800, 13_000),
            (1200, 31_200, 32_400),
            (1800, 58_400, 54_200),
            (2145, 76_800, 69_200),
        ),
        death_times=(420, 980, 1510, 1890),
        players=your_team + enemy_team,
        team0_icon_png=team0_patron,
        team1_icon_png=team1_patron,
    )


def _decode_rgb(png_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(png_bytes)) as img:
        img.load()
        return img.convert("RGB")


def _frame_pixel_set(width: int, height: int) -> set[tuple[int, int]]:
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    inset = CHRISTMAS_FRAME_INSET
    draw.rounded_rectangle(
        (inset, inset, width - inset - 1, height - inset - 1),
        radius=CHRISTMAS_FRAME_RADIUS,
        outline=COLOR_CHRISTMAS_FRAME,
        width=CHRISTMAS_FRAME_WIDTH,
    )
    alpha = layer.getchannel("A").load()
    return {
        (x, y)
        for y in range(height)
        for x in range(width)
        if alpha[x, y] > 0
    }


def _changed_pixels(base: Image.Image, themed: Image.Image) -> list[tuple[int, int]]:
    assert base.size == themed.size
    w, h = base.size
    bp = base.load()
    tp = themed.load()
    return [
        (x, y)
        for y in range(h)
        for x in range(w)
        if bp[x, y] != tp[x, y]
    ]


def _in_box(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _fallback_initial_pixels(img: Image.Image) -> list[tuple[int, int]]:
    surface_rgb = ImageColor.getrgb(COLOR_SURFACE)
    left, top, right, bottom = AVATAR_BOX
    cx = (left + right - 1) / 2.0
    cy = (top + bottom - 1) / 2.0
    # Stay strictly inside the 64 px radius / 2 px avatar outline.
    max_r_sq = 58.0 * 58.0
    px = img.load()
    return [
        (x, y)
        for y in range(top, bottom)
        for x in range(left, right)
        if (x - cx) ** 2 + (y - cy) ** 2 <= max_r_sq and px[x, y] != surface_rgb
    ]


def _make_config_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE config (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
    return conn


class ThemeRegistryAndImportTests(unittest.TestCase):
    def test_theme_module_imports_without_pil_or_discord(self) -> None:
        script = (
            "import sys\n"
            "class _Block:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        root = fullname.split('.', 1)[0]\n"
            "        if root in ('PIL', 'discord'):\n"
            "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import modules.deadlock.theme as t\n"
            "assert t.DEFAULT_THEME.slug == 'default'\n"
            "assert t.DEFAULT_THEME.paint is None\n"
            "assert t.CHRISTMAS_THEME.slug == 'christmas'\n"
            "assert t.CHRISTMAS_THEME.paint is not None\n"
            "assert list(t.THEMES.keys()) == ['default', 'christmas']\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")

    def test_theme_dataclass_is_frozen_and_registry_entries_match_contract(self) -> None:
        self.assertEqual(DEFAULT_THEME, Theme(slug="default", label="Default", paint=None))
        self.assertEqual(CHRISTMAS_THEME.slug, "christmas")
        self.assertEqual(CHRISTMAS_THEME.label, "Christmas")
        self.assertIsNotNone(CHRISTMAS_THEME.paint)
        self.assertEqual(tuple(THEMES.keys()), ("default", "christmas"))
        self.assertIs(THEMES["default"], DEFAULT_THEME)
        self.assertIs(THEMES["christmas"], CHRISTMAS_THEME)
        with self.assertRaises(FrozenInstanceError):
            DEFAULT_THEME.slug = "mutated"  # type: ignore[misc]


class ResolveCardThemeTests(unittest.TestCase):
    def test_resolves_registered_slugs(self) -> None:
        conn = _make_config_db()
        try:
            for slug, expected in (("default", DEFAULT_THEME), ("christmas", CHRISTMAS_THEME)):
                conn.execute(
                    "INSERT INTO config (key, value_json) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (CARD_THEME_CONFIG_KEY, json.dumps(slug)),
                )
                self.assertIs(resolve_card_theme(conn), expected)
        finally:
            conn.close()

    def test_missing_conn_or_row_falls_back_to_default(self) -> None:
        self.assertIs(resolve_card_theme(None), DEFAULT_THEME)
        conn = _make_config_db()
        try:
            self.assertIs(resolve_card_theme(conn), DEFAULT_THEME)
        finally:
            conn.close()

    def test_malformed_json_non_string_and_unknown_slug_fall_back_to_default(self) -> None:
        conn = _make_config_db()
        try:
            bad_values = (
                "{not-valid-json",
                "123",
                "null",
                "true",
                '["christmas"]',
                '{"slug": "christmas"}',
                json.dumps("easter"),
                json.dumps(""),
            )
            for raw in bad_values:
                with self.subTest(raw=raw):
                    conn.execute(
                        "INSERT INTO config (key, value_json) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                        (CARD_THEME_CONFIG_KEY, raw),
                    )
                    self.assertIs(resolve_card_theme(conn), DEFAULT_THEME)
        finally:
            conn.close()

    def test_closed_connection_missing_table_and_magic_mock_fall_back_to_default(self) -> None:
        closed_conn = _make_config_db()
        closed_conn.close()
        self.assertIs(resolve_card_theme(closed_conn), DEFAULT_THEME)

        no_table_conn = sqlite3.connect(":memory:")
        try:
            self.assertIs(resolve_card_theme(no_table_conn), DEFAULT_THEME)
        finally:
            no_table_conn.close()

        mock_conn = mock.MagicMock()
        # MagicMock row[0] is a MagicMock, causing TypeError in json.loads.
        self.assertIs(resolve_card_theme(mock_conn), DEFAULT_THEME)


class ChristmasPainterAndRendererTests(unittest.TestCase):
    def test_christmas_geometry_constants_and_boxes(self) -> None:
        self.assertEqual(CHRISTMAS_MARGIN, 24)
        self.assertEqual(CHRISTMAS_SNOW_RIGHT_INSET, 23)
        self.assertEqual(CHRISTMAS_SNOW_COUNT, 132)
        self.assertEqual(CHRISTMAS_SNOW_SEED, 1225)
        self.assertEqual(CHRISTMAS_SNOW_DIAMETERS, (2, 3, 4, 5, 6, 8))
        self.assertEqual(CHRISTMAS_FRAME_WIDTH, 2)
        self.assertEqual(CHRISTMAS_FRAME_INSET, 6)
        self.assertEqual(CHRISTMAS_FRAME_RADIUS, 6)
        self.assertEqual(christmas_hat_box((48, 48, 176, 176)), (78, 26, 146, 66))

        for w, h in (
            (CARD_WIDTH, CARD_HEIGHT),
            (MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT),
        ):
            with self.subTest(size=(w, h)):
                self.assertEqual(
                    christmas_corner_boxes(w, h),
                    (
                        (0, 0, 60, 60),
                        (w - 60, 0, w, 60),
                        (0, h - 60, 60, h),
                        (w - 60, h - 60, w, h),
                    ),
                )

    def test_renderers_invoke_theme_paint_hook_contract(self) -> None:
        profile_data = _profile_fixture()
        match_data = _match_fixture(include_avatar=True)

        profile_calls: list[tuple[tuple[int, int], str, tuple[int, int, int, int] | None]] = []

        def profile_spy(
            canvas: Image.Image,
            avatar_box: tuple[int, int, int, int] | None,
        ) -> None:
            self.assertIsInstance(canvas, Image.Image)
            profile_calls.append((canvas.size, canvas.mode, avatar_box))

        render_profile_card(profile_data, theme=Theme("x", "X", profile_spy))
        self.assertEqual(
            profile_calls,
            [((CARD_WIDTH, CARD_HEIGHT), "RGBA", (48, 48, 176, 176))],
        )

        match_calls: list[tuple[tuple[int, int], str, tuple[int, int, int, int] | None]] = []

        def match_spy(
            canvas: Image.Image,
            avatar_box: tuple[int, int, int, int] | None,
        ) -> None:
            self.assertIsInstance(canvas, Image.Image)
            match_calls.append((canvas.size, canvas.mode, avatar_box))

        render_match_card(match_data, theme=Theme("x", "X", match_spy))
        self.assertEqual(
            match_calls,
            [((MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT), "RGBA", (48, 48, 176, 176))],
        )

        # A theme with paint=None performs no extra painting on either card.
        noop_theme = Theme("noop", "Noop", None)
        self.assertIsNone(noop_theme.paint)
        self.assertEqual(
            _decode_rgb(render_profile_card(profile_data, theme=noop_theme)).tobytes(),
            _decode_rgb(render_profile_card(profile_data, theme=DEFAULT_THEME)).tobytes(),
        )
        self.assertEqual(
            _decode_rgb(render_match_card(match_data, theme=noop_theme)).tobytes(),
            _decode_rgb(render_match_card(match_data, theme=DEFAULT_THEME)).tobytes(),
        )

    def test_implicit_and_explicit_default_match_decoded_rgb_on_both_cards(self) -> None:
        avatar = _make_sample_png((128, 128), (180, 90, 90, 255))
        emblem = _make_sample_png((160, 160), (90, 110, 220, 255))
        profile_data = _profile_fixture()
        implicit_profile = render_profile_card(profile_data, avatar_png=avatar, emblem_png=emblem)
        explicit_profile = render_profile_card(
            profile_data,
            avatar_png=avatar,
            emblem_png=emblem,
            theme=DEFAULT_THEME,
        )
        self.assertEqual(
            _decode_rgb(implicit_profile).tobytes(),
            _decode_rgb(explicit_profile).tobytes(),
        )

        match_data = _match_fixture(include_avatar=True)
        implicit_match = render_match_card(match_data)
        explicit_match = render_match_card(match_data, theme=DEFAULT_THEME)
        self.assertEqual(
            _decode_rgb(implicit_match).tobytes(),
            _decode_rgb(explicit_match).tobytes(),
        )

    def _assert_christmas_diff(
        self,
        default_png: bytes,
        christmas_png: bytes,
        expected_size: tuple[int, int],
        *,
        check_fallback_initial: bool = False,
    ) -> None:
        base_img = _decode_rgb(default_png)
        themed_img = _decode_rgb(christmas_png)
        self.assertEqual(base_img.size, expected_size)
        self.assertEqual(themed_img.size, expected_size)

        w, h = expected_size
        corner_boxes = christmas_corner_boxes(w, h)
        hat_box = christmas_hat_box(AVATAR_BOX)
        assert hat_box is not None
        frame_pixels = _frame_pixel_set(w, h)

        # Hat stays strictly left of header text (x=200).
        self.assertLessEqual(hat_box[2], 200)

        changed = _changed_pixels(base_img, themed_img)
        self.assertTrue(changed)

        if check_fallback_initial:
            initial_pixels = _fallback_initial_pixels(base_img)
            self.assertTrue(initial_pixels, "Expected drawn fallback initial pixels inside avatar")
            initial_bbox = (
                min(x for x, _ in initial_pixels),
                min(y for _, y in initial_pixels),
                max(x for x, _ in initial_pixels) + 1,
                max(y for _, y in initial_pixels) + 1,
            )
            self.assertFalse(
                _boxes_overlap(hat_box, initial_bbox),
                msg=f"Hat box {hat_box} overlaps fallback initial {initial_bbox}",
            )
            self.assertTrue(
                set(changed).isdisjoint(initial_pixels),
                msg="Christmas overlay modified drawn fallback initial pixels",
            )

        snow_changes: list[tuple[int, int]] = []
        frame_changes: set[tuple[int, int]] = set()
        corner_hits = [0, 0, 0, 0]
        hat_hits = 0

        for x, y in changed:
            in_hat = _in_box(x, y, hat_box)
            in_margin = is_in_christmas_margin(x, y, w, h)
            in_corner = any(_in_box(x, y, box) for box in corner_boxes)
            self.assertTrue(
                in_margin or in_corner or in_hat,
                msg=(
                    "Unexpected changed pixel outside margins, corner boxes, "
                    f"and hat box: ({x}, {y})"
                ),
            )
            if in_hat:
                hat_hits += 1
                continue

            if (x, y) in frame_pixels:
                frame_changes.add((x, y))
                continue

            matched_corner = False
            for idx, box in enumerate(corner_boxes):
                if _in_box(x, y, box):
                    corner_hits[idx] += 1
                    matched_corner = True
                    break
            if matched_corner:
                continue

            # Every remaining margin pixel is snow and must never touch the panel border at W-24/H-24.
            self.assertTrue(
                is_in_christmas_snow_margin(x, y, w, h),
                msg=f"Snow pixel touches panel border zone: ({x}, {y}) on {w}x{h}",
            )
            snow_changes.append((x, y))

        # 132 non-overlapping snow dots with diameters (2, 3, 4, 5, 6, 8) (4 to 64 px each;
        # theoretical floor 528 px, actual ~2800-2911 px) safely exceed 2000 px.
        self.assertGreaterEqual(
            len(snow_changes),
            2000,
            "Expected at least 2000 snow pixels in margins",
        )
        self.assertGreater(hat_hits, 0, "Expected hat pixels in hat box")
        for idx, count in enumerate(corner_hits):
            self.assertGreater(count, 0, f"Expected holly pixels in corner box {idx}")

        # Verify straight frame segments (width 2) are drawn along all four sides,
        # and that every frame pixel outside the corner boxes remains pure frame gold
        # (corner holly intentionally overlaps the frame corners).
        inset = CHRISTMAS_FRAME_INSET
        radius = CHRISTMAS_FRAME_RADIUS
        for offset in range(CHRISTMAS_FRAME_WIDTH):
            for y in range(inset + radius, h - inset - radius):
                self.assertIn((inset + offset, y), frame_changes)
                self.assertIn((w - inset - 1 - offset, y), frame_changes)
            for x in range(inset + radius, w - inset - radius):
                self.assertIn((x, inset + offset), frame_changes)
                self.assertIn((x, h - inset - 1 - offset), frame_changes)
        frame_rgb = ImageColor.getrgb(COLOR_CHRISTMAS_FRAME)
        themed_px = themed_img.load()
        for fx, fy in frame_pixels:
            if any(_in_box(fx, fy, box) for box in corner_boxes):
                continue
            self.assertEqual(
                themed_px[fx, fy],
                frame_rgb,
                msg=f"Frame pixel ({fx}, {fy}) outside corner boxes was overwritten",
            )

    def test_christmas_profile_card_deterministic_and_confined_image_and_fallback_avatar(self) -> None:
        profile_data = _profile_fixture()
        emblem = _make_sample_png((160, 160), (90, 110, 220, 255))
        for label, avatar in (
            ("image", _make_sample_png((128, 128), (180, 90, 90, 255))),
            ("fallback", None),
        ):
            with self.subTest(avatar=label):
                default_png = render_profile_card(
                    profile_data,
                    avatar_png=avatar,
                    emblem_png=emblem,
                    theme=DEFAULT_THEME,
                )
                first = render_profile_card(
                    profile_data,
                    avatar_png=avatar,
                    emblem_png=emblem,
                    theme=CHRISTMAS_THEME,
                )
                second = render_profile_card(
                    profile_data,
                    avatar_png=avatar,
                    emblem_png=emblem,
                    theme=CHRISTMAS_THEME,
                )
                self.assertEqual(first, second)
                self._assert_christmas_diff(
                    default_png,
                    first,
                    (CARD_WIDTH, CARD_HEIGHT),
                    check_fallback_initial=(avatar is None),
                )

    def test_christmas_match_card_deterministic_and_confined_image_and_fallback_avatar(self) -> None:
        for include_avatar in (True, False):
            with self.subTest(include_avatar=include_avatar):
                match_data = _match_fixture(include_avatar=include_avatar)
                default_png = render_match_card(match_data, theme=DEFAULT_THEME)
                first = render_match_card(match_data, theme=CHRISTMAS_THEME)
                second = render_match_card(match_data, theme=CHRISTMAS_THEME)
                self.assertEqual(first, second)
                self._assert_christmas_diff(
                    default_png,
                    first,
                    (MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT),
                    check_fallback_initial=(not include_avatar),
                )

    def test_avatar_box_none_skips_only_hat_pixels(self) -> None:
        assert CHRISTMAS_THEME.paint is not None
        base = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), COLOR_BG)
        draw = ImageDraw.Draw(base)
        draw.rounded_rectangle(
            (CHRISTMAS_MARGIN, CHRISTMAS_MARGIN, CARD_WIDTH - CHRISTMAS_MARGIN, CARD_HEIGHT - CHRISTMAS_MARGIN),
            radius=24,
            fill=COLOR_PANEL,
            outline=COLOR_PANEL_BORDER,
            width=1,
        )

        with_hat = base.copy()
        without_hat = base.copy()
        CHRISTMAS_THEME.paint(with_hat, AVATAR_BOX)
        CHRISTMAS_THEME.paint(without_hat, None)

        hat_box = christmas_hat_box(AVATAR_BOX)
        assert hat_box is not None
        base_rgb = base.convert("RGB")
        with_hat_rgb = with_hat.convert("RGB")
        without_hat_rgb = without_hat.convert("RGB")

        diff_between_modes = _changed_pixels(without_hat_rgb, with_hat_rgb)
        self.assertGreater(len(diff_between_modes), 0)
        for x, y in diff_between_modes:
            self.assertTrue(
                _in_box(x, y, hat_box),
                msg=f"avatar_box=None changed pixel outside hat box: ({x}, {y})",
            )

        # Inside hat box, avatar_box=None must leave base pixels untouched.
        bp = base_rgb.load()
        np = without_hat_rgb.load()
        for y in range(hat_box[1], hat_box[3]):
            for x in range(hat_box[0], hat_box[2]):
                self.assertEqual(np[x, y], bp[x, y])


def _set_db_theme(conn: sqlite3.Connection, slug: str) -> None:
    conn.execute(
        "INSERT INTO config (key, value_json) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        (CARD_THEME_CONFIG_KEY, json.dumps(slug)),
    )
    conn.commit()


class CogLiveThemeResolutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        deadlock_cog._profile_card_cache.clear()
        deadlock_cog._profile_card_inflight.clear()
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "bot.db"
        self.bot_conn = sqlite3.connect(self._db_path)
        self.bot_conn.execute("PRAGMA journal_mode=WAL")
        self.bot_conn.execute(
            "CREATE TABLE config (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
        )
        self.bot_conn.commit()
        self.writer_conn = sqlite3.connect(self._db_path)

    def tearDown(self) -> None:
        deadlock_cog._profile_card_cache.clear()
        deadlock_cog._profile_card_inflight.clear()
        self.writer_conn.close()
        self.bot_conn.close()
        self._tmpdir.cleanup()

    def test_cog_card_theme_handles_missing_bot_magic_mock_and_closed_conn(self) -> None:
        bare = deadlock_cog.Deadlock.__new__(deadlock_cog.Deadlock)
        self.assertIs(bare._card_theme(), DEFAULT_THEME)

        mock_cog = deadlock_cog.Deadlock(bot=mock.MagicMock())
        self.assertIs(mock_cog._card_theme(), DEFAULT_THEME)

        closed_conn = _make_config_db()
        closed_conn.close()
        closed_bot = mock.MagicMock()
        closed_bot.conn = closed_conn
        closed_cog = deadlock_cog.Deadlock(bot=closed_bot)
        self.assertIs(closed_cog._card_theme(), DEFAULT_THEME)

    async def test_profile_card_live_theme_switch_with_warm_cache_and_second_connection(self) -> None:
        bot = mock.MagicMock()
        bot.conn = self.bot_conn
        cog = deadlock_cog.Deadlock(bot=bot)
        data = _profile_fixture()

        real_render = deadlock_cog.render_profile_card
        observed_themes: list[Theme] = []

        def spy_render(card_data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            observed_themes.append(theme)
            return real_render(
                card_data,
                avatar_png=avatar_png,
                emblem_png=emblem_png,
                theme=theme,
            )

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=spy_render):
            # 1. Initial unset DB -> Default (renders once, caches under "default").
            png_default_1 = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data,
                avatar_url=None,
                emblem_url=None,
            )
            png_default_warm = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data,
                avatar_url=None,
                emblem_url=None,
            )
            self.assertEqual(png_default_1, png_default_warm)
            self.assertEqual(observed_themes, [DEFAULT_THEME])

            # 2. Switch to Christmas via a second SQLite connection -> cache misses Default, renders Christmas.
            _set_db_theme(self.writer_conn, "christmas")
            png_xmas_1 = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data,
                avatar_url=None,
                emblem_url=None,
            )
            png_xmas_warm = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data,
                avatar_url=None,
                emblem_url=None,
            )
            self.assertEqual(png_xmas_1, png_xmas_warm)
            self.assertEqual(observed_themes, [DEFAULT_THEME, CHRISTMAS_THEME])
            self.assertNotEqual(
                _decode_rgb(png_default_1).tobytes(),
                _decode_rgb(png_xmas_1).tobytes(),
            )
            self.assertEqual(
                _decode_rgb(png_xmas_1).tobytes(),
                _decode_rgb(render_profile_card(data, theme=CHRISTMAS_THEME)).tobytes(),
            )

            # 3. Switch back to Default via second connection -> hits warm Default entry.
            _set_db_theme(self.writer_conn, "default")
            png_default_2 = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data,
                avatar_url=None,
                emblem_url=None,
            )
            self.assertEqual(png_default_2, png_default_1)
            self.assertEqual(observed_themes, [DEFAULT_THEME, CHRISTMAS_THEME])

        cached_slugs = {key[3] for key in deadlock_cog._profile_card_cache}
        self.assertEqual(cached_slugs, {"default", "christmas"})

    async def test_profile_card_theme_switch_during_inflight_render(self) -> None:
        bot = mock.MagicMock()
        bot.conn = self.bot_conn
        cog = deadlock_cog.Deadlock(bot=bot)
        data = _profile_fixture()

        first_fetch_started = asyncio.Event()
        release_first_fetch = asyncio.Event()
        fetch_calls = 0

        async def gated_fetch(url, **kwargs):
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls == 1:
                first_fetch_started.set()
                await release_first_fetch.wait()
            return None

        real_render = deadlock_cog.render_profile_card
        rendered_slugs: list[str] = []

        def spy_render(card_data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            rendered_slugs.append(theme.slug)
            return real_render(
                card_data,
                avatar_png=avatar_png,
                emblem_png=emblem_png,
                theme=theme,
            )

        with (
            mock.patch.object(cog, "_fetch_image_bytes", side_effect=gated_fetch),
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=spy_render),
        ):
            default_task = asyncio.create_task(
                cog._get_profile_card_png(
                    account_id=408107262,
                    season_id=2,
                    card_data=data,
                    avatar_url=None,
                    emblem_url=None,
                )
            )
            try:
                await asyncio.wait_for(first_fetch_started.wait(), timeout=2.0)

                # Switch DB theme while the Default render is in flight.
                _set_db_theme(self.writer_conn, "christmas")
                xmas_png = await asyncio.wait_for(
                    cog._get_profile_card_png(
                        account_id=408107262,
                        season_id=2,
                        card_data=data,
                        avatar_url=None,
                        emblem_url=None,
                    ),
                    timeout=5.0,
                )
            finally:
                release_first_fetch.set()
                if not default_task.done():
                    try:
                        await asyncio.wait_for(default_task, timeout=5.0)
                    except BaseException:
                        default_task.cancel()
                        raise

            default_png = await default_task

        self.assertEqual(set(rendered_slugs), {"default", "christmas"})
        self.assertEqual(
            _decode_rgb(default_png).tobytes(),
            _decode_rgb(render_profile_card(data, theme=DEFAULT_THEME)).tobytes(),
        )
        self.assertEqual(
            _decode_rgb(xmas_png).tobytes(),
            _decode_rgb(render_profile_card(data, theme=CHRISTMAS_THEME)).tobytes(),
        )
        cached_slugs = {key[3] for key in deadlock_cog._profile_card_cache}
        self.assertEqual(cached_slugs, {"default", "christmas"})

    async def test_last_command_live_theme_switch_and_render_failure_fallback(self) -> None:
        from tests.test_deadlock_last import _FakeInteraction, _make_cog

        cog, _, _ = _make_cog()
        cog.bot.conn = self.bot_conn

        real_render = deadlock_cog.render_match_card
        observed_themes: list[Theme] = []

        def spy_render(card_data: MatchCardData, *, theme: Theme = DEFAULT_THEME) -> bytes:
            observed_themes.append(theme)
            return real_render(card_data, theme=theme)

        def _extract_png(interaction: _FakeInteraction) -> bytes:
            self.assertEqual(len(interaction.followup.calls), 1)
            call = interaction.followup.calls[0]
            self.assertIn("file", call)
            self.assertNotIn("embed", call)
            call["file"].fp.seek(0)
            return call["file"].fp.read()

        with mock.patch.object(deadlock_cog, "render_match_card", side_effect=spy_render):
            i1 = _FakeInteraction()
            await cog.last.callback(cog, i1, "193776855")
            png_default_1 = _extract_png(i1)

            _set_db_theme(self.writer_conn, "christmas")
            i2 = _FakeInteraction()
            await cog.last.callback(cog, i2, "193776855")
            png_christmas = _extract_png(i2)

            _set_db_theme(self.writer_conn, "default")
            i3 = _FakeInteraction()
            await cog.last.callback(cog, i3, "193776855")
            png_default_2 = _extract_png(i3)

        self.assertEqual(observed_themes, [DEFAULT_THEME, CHRISTMAS_THEME, DEFAULT_THEME])
        self.assertEqual(
            _decode_rgb(png_default_1).tobytes(),
            _decode_rgb(png_default_2).tobytes(),
        )
        self.assertNotEqual(
            _decode_rgb(png_default_1).tobytes(),
            _decode_rgb(png_christmas).tobytes(),
        )

        # Render failure while Christmas is active still falls back to the text embed.
        _set_db_theme(self.writer_conn, "christmas")
        i_fail = _FakeInteraction()
        with (
            mock.patch.object(
                deadlock_cog,
                "render_match_card",
                side_effect=RuntimeError("boom"),
            ),
            self.assertLogs("modules.deadlock.cog", level="WARNING"),
        ):
            await cog.last.callback(cog, i_fail, "193776855")

        self.assertEqual(len(i_fail.followup.calls), 1)
        self.assertIn("embed", i_fail.followup.calls[0])
        self.assertNotIn("file", i_fail.followup.calls[0])


if __name__ == "__main__":
    unittest.main()
