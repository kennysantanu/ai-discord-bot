"""Tests for the pure Deadlock profile card PNG renderer."""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from PIL import Image, ImageColor, ImageDraw

import modules.deadlock.card as card_mod
from modules.deadlock.card import (
    CARD_HEIGHT,
    CARD_WIDTH,
    ProfileCardData,
    RecentMatch,
    render_profile_card,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_sample_png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _full_fixture() -> ProfileCardData:
    base_ts = 1_793_908_800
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
        chart_points=(
            (base_ts + 3_600, 74),
            (base_ts + 86_400, 76),
            (base_ts + 172_800, 81),
            (base_ts + 259_200, 83),
            (base_ts + 345_600, 82),
            (base_ts + 432_000, 85),
        ),
    )


def _capture_drawn_texts(
    data: ProfileCardData,
    *,
    avatar_png: bytes | None = None,
    emblem_png: bytes | None = None,
) -> tuple[bytes, list[tuple[tuple[float, float], str]]]:
    drawn: list[tuple[tuple[float, float], str]] = []
    orig_text = ImageDraw.ImageDraw.text

    def _recording_text(self, xy, text, *args, **kwargs):
        drawn.append((xy, text))
        return orig_text(self, xy, text, *args, **kwargs)

    with mock.patch.object(ImageDraw.ImageDraw, "text", _recording_text):
        png = render_profile_card(data, avatar_png=avatar_png, emblem_png=emblem_png)
    return png, drawn


class ProfileCardRendererTests(unittest.TestCase):
    def test_renders_valid_png_over_10kb(self) -> None:
        avatar = _make_sample_png((184, 184), (200, 70, 70, 255))
        emblem = _make_sample_png((200, 200), (88, 101, 242, 255))
        png = render_profile_card(_full_fixture(), avatar_png=avatar, emblem_png=emblem)

        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(png), 10_240)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.size, (CARD_WIDTH, CARD_HEIGHT))

    def test_renders_when_every_optional_value_is_missing(self) -> None:
        png = render_profile_card(ProfileCardData())
        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(png), 10_240)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.size, (CARD_WIDTH, CARD_HEIGHT))

    def test_missing_or_corrupt_images_fall_back_without_raising(self) -> None:
        data = _full_fixture()
        missing = render_profile_card(data, avatar_png=None, emblem_png=None)
        corrupt = render_profile_card(
            data,
            avatar_png=b"not-a-valid-image",
            emblem_png=b"\x00\x01\x02garbage",
        )
        for blob in (missing, corrupt):
            self.assertTrue(blob.startswith(PNG_SIGNATURE))
            self.assertGreater(len(blob), 10_240)
        self.assertEqual(missing, corrupt)

    def test_long_text_and_control_characters_render_cleanly(self) -> None:
        data = ProfileCardData(
            player_name="A" * 240 + "\n\tExtra",
            account_id=408107262,
            season_name="S" * 240,
            tier=11,
            subrank=6,
            rank_label="Eternus " + "X" * 120,
            top_percent=0,
            ranked_wins=0,
            ranked_losses=0,
            ranked_delta=-45,
            subrank_current_xp=0,
            subrank_cap_xp=1000,
            normal_wins=0,
            normal_losses=0,
            street_brawl_wins=0,
            street_brawl_losses=0,
        )
        png = render_profile_card(data)
        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(png), 10_240)

    def test_fewer_than_two_chart_points_uses_empty_state(self) -> None:
        base = _full_fixture()
        zero_pts = ProfileCardData(**{**base.__dict__, "chart_points": ()})
        one_pt = ProfileCardData(
            **{**base.__dict__, "chart_points": ((1_793_912_400, 81),)}
        )

        png_zero = render_profile_card(zero_pts)
        png_one = render_profile_card(one_pt)
        png_many = render_profile_card(base)

        self.assertEqual(png_zero, png_one)
        self.assertNotEqual(png_zero, png_many)

    def test_avatar_is_clipped_to_circle(self) -> None:
        solid_red = _make_sample_png((128, 128), (220, 40, 40, 255))
        png = render_profile_card(_full_fixture(), avatar_png=solid_red)
        with Image.open(io.BytesIO(png)) as img:
            center_pixel = img.getpixel((48 + 64, 48 + 64))
            corner_pixel = img.getpixel((48, 48))

        self.assertEqual(center_pixel, (220, 40, 40))
        self.assertNotEqual(corner_pixel, (220, 40, 40))

    def test_emblem_fallback_draws_empty_box_and_single_label_below(self) -> None:
        png, drawn = _capture_drawn_texts(_full_fixture(), emblem_png=None)
        rank_draws = [(xy, text) for xy, text in drawn if text == "Oracle I"]
        self.assertEqual(len(rank_draws), 1)
        self.assertGreater(rank_draws[0][0][1], 48 + 160)

        surface_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE)
        with Image.open(io.BytesIO(png)) as img:
            emblem_x = CARD_WIDTH - 48 - 160
            emblem_y = 48
            interior = img.crop((emblem_x + 8, emblem_y + 8, emblem_x + 152, emblem_y + 152))
            self.assertEqual(
                interior.getcolors(),
                [(interior.width * interior.height, surface_rgb)],
            )

    def test_decode_image_rejects_oversized_dimensions_before_load(self) -> None:
        def _solid_1bit_png(size: tuple[int, int]) -> bytes:
            buf = io.BytesIO()
            Image.new("1", size, 0).save(buf, format="PNG")
            return buf.getvalue()

        oversized_samples = (
            _solid_1bit_png((card_mod.MAX_IMAGE_DIMENSION + 1, 1)),
            _solid_1bit_png((1, card_mod.MAX_IMAGE_DIMENSION + 1)),
            _solid_1bit_png((2001, 2001)),  # > 4 megapixels while each side <= 4096
        )

        load_calls = 0
        orig_load = Image.Image.load

        def _spied_load(self):
            nonlocal load_calls
            load_calls += 1
            return orig_load(self)

        with mock.patch.object(Image.Image, "load", _spied_load):
            for blob in oversized_samples:
                self.assertIsNone(card_mod._decode_image(blob))
        self.assertEqual(load_calls, 0)

        data = _full_fixture()
        fallback = render_profile_card(data, avatar_png=None, emblem_png=None)
        rejected = render_profile_card(
            data,
            avatar_png=oversized_samples[0],
            emblem_png=oversized_samples[2],
        )
        self.assertEqual(fallback, rejected)

        # Boundary-valid sizes decode cleanly
        valid_wide = _solid_1bit_png((card_mod.MAX_IMAGE_DIMENSION, 1))
        decoded = card_mod._decode_image(valid_wide)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.size, (card_mod.MAX_IMAGE_DIMENSION, 1))

    def test_chart_uses_first_and_last_point_for_x_domain_and_labels(self) -> None:
        base = _full_fixture()
        first_ts = 1_796_256_000  # Dec 03 UTC
        last_ts = 1_796_774_400   # Dec 09 UTC
        late_points = ((first_ts, 62), (first_ts + 86_400, 64), (last_ts, 65))
        card_data = ProfileCardData(
            **{
                **base.__dict__,
                "chart_points": late_points,
            }
        )

        # Chart box geometry when subrank progress is shown: x=60, width=780, chart_y=536, chart_h=220
        plot_x0 = 60 + 104
        plot_x1 = 60 + 780 - 24
        plot_y1 = 536 + 220 - 34

        tick_lines: list[list[tuple[float, float]]] = []
        tick_texts: list[tuple[tuple[float, float], str, object, object]] = []
        orig_line = ImageDraw.ImageDraw.line
        orig_text = ImageDraw.ImageDraw.text

        def _rec_line(self, xy, *args, **kwargs):
            pts = list(xy)
            if len(pts) == 2 and pts[0][0] == pts[1][0] and pts[0][1] == plot_y1 and pts[1][1] > plot_y1:
                tick_lines.append(pts)
            return orig_line(self, xy, *args, **kwargs)

        def _rec_text(self, xy, text, *args, **kwargs):
            if xy[1] == plot_y1 + 10:
                tick_texts.append((xy, text, kwargs.get("fill"), kwargs.get("anchor")))
            return orig_text(self, xy, text, *args, **kwargs)

        with (
            mock.patch.object(ImageDraw.ImageDraw, "line", _rec_line),
            mock.patch.object(ImageDraw.ImageDraw, "text", _rec_text),
        ):
            render_profile_card(card_data)

        self.assertEqual(len(tick_lines), 5)
        self.assertEqual(len(tick_texts), 5)

        xs = [xy[0] for xy, _, _, _ in tick_texts]
        self.assertAlmostEqual(xs[0], plot_x0)
        self.assertAlmostEqual(xs[-1], plot_x1)
        steps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        for step in steps[1:]:
            self.assertAlmostEqual(step, steps[0])

        tick_line_xs = [pts[0][0] for pts in tick_lines]
        self.assertEqual(tick_line_xs, xs)

        labels = [text for _, text, _, _ in tick_texts]
        self.assertEqual(labels[0], card_mod._format_utc_short_date(first_ts))
        self.assertEqual(labels[-1], card_mod._format_utc_short_date(last_ts))
        self.assertEqual(len(set(labels)), 5)
        self.assertFalse(any("Season start" in text for text in labels))

        for _, _, fill, _ in tick_texts:
            self.assertEqual(fill, card_mod.COLOR_TEXT_MUTED)
        self.assertEqual([anchor for _, _, _, anchor in tick_texts], ["lt", "mt", "mt", "mt", "rt"])

        # Short 2-day span keeps evenly spaced distinct ticks without duplicating dates
        short_data = ProfileCardData(
            **{
                **base.__dict__,
                "chart_points": ((first_ts, 62), (first_ts + 2 * 86_400, 65)),
            }
        )
        short_ticks: list[str] = []

        def _rec_short_text(self, xy, text, *args, **kwargs):
            if xy[1] == plot_y1 + 10:
                short_ticks.append(text)
            return orig_text(self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", _rec_short_text):
            render_profile_card(short_data)
        self.assertEqual(len(short_ticks), 3)
        self.assertEqual(len(set(short_ticks)), 3)

    def test_accent_uses_gold_for_chart_and_progress_bar(self) -> None:
        self.assertEqual(card_mod.COLOR_GOLD, "#C8A44B")
        self.assertFalse(hasattr(card_mod, "COLOR_BLURPLE"))
        self.assertFalse(hasattr(card_mod, "COLOR_BLURPLE_LIGHT"))

        data = _full_fixture()
        series_fills: list[object] = []
        marker_fills: list[object] = []
        orig_line = ImageDraw.ImageDraw.line
        orig_ellipse = ImageDraw.ImageDraw.ellipse

        def _rec_line(self, xy, *args, **kwargs):
            pts = list(xy)
            if len(pts) > 2:
                series_fills.append(kwargs.get("fill"))
            return orig_line(self, xy, *args, **kwargs)

        def _rec_ellipse(self, xy, *args, **kwargs):
            if kwargs.get("outline") == card_mod.COLOR_CHART_BG:
                marker_fills.append(kwargs.get("fill"))
            return orig_ellipse(self, xy, *args, **kwargs)

        with (
            mock.patch.object(ImageDraw.ImageDraw, "line", _rec_line),
            mock.patch.object(ImageDraw.ImageDraw, "ellipse", _rec_ellipse),
        ):
            png = render_profile_card(data)

        self.assertEqual(series_fills, [card_mod.COLOR_GOLD])
        self.assertEqual(len(marker_fills), len(data.chart_points))
        self.assertTrue(all(fill == card_mod.COLOR_GOLD for fill in marker_fills))

        gold_rgb = ImageColor.getrgb(card_mod.COLOR_GOLD)
        track_rgb = ImageColor.getrgb(card_mod.COLOR_TRACK)
        with Image.open(io.BytesIO(png)) as img:
            # Progress bar is at x=48..852, y=446..470 with 1240/2000 (62%) filled
            filled_pixel = img.getpixel((48 + 100, 446 + 12))
            unfilled_pixel = img.getpixel((48 + 750, 446 + 12))
        self.assertEqual(filled_pixel, gold_rgb)
        self.assertEqual(unfilled_pixel, track_rgb)

    def test_chart_uses_provided_tier_labels_and_falls_back_when_empty(self) -> None:
        base = _full_fixture()
        # _full_fixture chart_points span badges 74..85 -> grid tiers 7, 8, 9
        custom_data = ProfileCardData(
            **{
                **base.__dict__,
                "tier_labels": {7: "ApiSeven", 8: "ApiEight", 9: "ApiNine"},
            }
        )
        _, drawn_custom = _capture_drawn_texts(custom_data)
        custom_texts = [text for _, text in drawn_custom]
        self.assertIn("ApiSeven", custom_texts)
        self.assertIn("ApiEight", custom_texts)
        self.assertIn("ApiNine", custom_texts)
        self.assertNotIn("Archon", custom_texts)
        self.assertNotIn("Oracle", custom_texts)
        self.assertNotIn("Phantom", custom_texts)

        # Non-empty API map caps at the highest named tier and leaves unlisted lines unlabeled
        partial_data = ProfileCardData(
            **{
                **base.__dict__,
                "tier_labels": {8: "ApiEight"},
            }
        )
        _, drawn_partial = _capture_drawn_texts(partial_data)
        partial_texts = [text for _, text in drawn_partial]
        self.assertIn("ApiEight", partial_texts)
        self.assertFalse(any(text.startswith("Tier ") for text in partial_texts))
        self.assertNotIn("Archon", partial_texts)
        self.assertNotIn("Phantom", partial_texts)

        # Empty map falls back to hard-coded tier names
        empty_data = ProfileCardData(**{**base.__dict__, "tier_labels": {}})
        _, drawn_empty = _capture_drawn_texts(empty_data)
        empty_texts = [text for _, text in drawn_empty]
        self.assertIn("Archon", empty_texts)
        self.assertIn("Oracle", empty_texts)
        self.assertIn("Phantom", empty_texts)

    def test_chart_caps_top_tier_axis_and_omits_unnamed_grid_labels(self) -> None:
        base = _full_fixture()
        base_ts = 1_793_908_800
        # Chart box geometry when subrank progress is shown: chart_y=536, chart_h=220
        plot_y0 = 536 + 20
        plot_y1 = 536 + 220 - 34

        def _capture_chart_draws(
            data: ProfileCardData,
        ) -> tuple[list[tuple[tuple[float, float], str]], list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
            texts: list[tuple[tuple[float, float], str]] = []
            grid_lines: list[list[tuple[float, float]]] = []
            series_lines: list[list[tuple[float, float]]] = []
            orig_text = ImageDraw.ImageDraw.text
            orig_line = ImageDraw.ImageDraw.line

            def _rec_text(self, xy, text, *args, **kwargs):
                texts.append((xy, text))
                return orig_text(self, xy, text, *args, **kwargs)

            def _rec_line(self, xy, *args, **kwargs):
                if kwargs.get("fill") == card_mod.COLOR_GRID:
                    grid_lines.append(list(xy))
                elif kwargs.get("fill") == card_mod.COLOR_GOLD:
                    series_lines.append(list(xy))
                return orig_line(self, xy, *args, **kwargs)

            with (
                mock.patch.object(ImageDraw.ImageDraw, "text", _rec_text),
                mock.patch.object(ImageDraw.ImageDraw, "line", _rec_line),
            ):
                render_profile_card(data)
            return texts, grid_lines, series_lines

        # 1. Climbing into Eternus VI: axis shows Ascendant and Eternus, never Tier 12,
        #    and all plotted points remain within the chart plot area.
        climb_data = ProfileCardData(
            **{
                **base.__dict__,
                "tier": 11,
                "subrank": 6,
                "rank_label": "Eternus VI",
                "chart_points": (
                    (base_ts, 102),
                    (base_ts + 86_400, 111),
                    (base_ts + 172_800, 114),
                    (base_ts + 259_200, 116),
                ),
            }
        )
        climb_texts, climb_grid, climb_series = _capture_chart_draws(climb_data)
        climb_labels = [text for _, text in climb_texts]
        self.assertIn("Ascendant", climb_labels)
        self.assertIn("Eternus", climb_labels)
        self.assertFalse(any(text.startswith("Tier ") for text in climb_labels))
        self.assertEqual(len(climb_grid), 2)
        self.assertEqual(len(climb_series), 1)
        ys = [py for _, py in climb_series[0]]
        self.assertTrue(all(plot_y0 <= py <= plot_y1 for py in ys), msg=f"out of bounds: {ys}")
        self.assertLess(ys[-1], ys[1])  # Eternus VI plots strictly above Eternus I

        # 2. All points inside Eternus (I -> VI) and flat Eternus I both name Eternus without Tier 12
        for pts in (
            ((base_ts, 111), (base_ts + 86_400, 114), (base_ts + 172_800, 116)),
            ((base_ts, 111), (base_ts + 86_400, 111)),
            ((base_ts, 11), (base_ts + 86_400, 116)),
        ):
            top_data = ProfileCardData(**{**base.__dict__, "chart_points": pts})
            top_texts, _, top_series = _capture_chart_draws(top_data)
            top_labels = [text for _, text in top_texts]
            self.assertIn("Eternus", top_labels, msg=f"pts={pts}")
            self.assertFalse(any(text.startswith("Tier ") for text in top_labels), msg=f"pts={pts}")
            self.assertEqual(len(top_series), 1)
            for _, py in top_series[0]:
                self.assertGreaterEqual(py, plot_y0)
                self.assertLessEqual(py, plot_y1)

        # 3. Gap in label map draws the unnamed grid line without inventing a label
        gap_data = ProfileCardData(
            **{
                **base.__dict__,
                "tier_labels": {7: "ApiSeven", 9: "ApiNine"},
            }
        )
        gap_texts, gap_grid, _ = _capture_chart_draws(gap_data)
        gap_labels = [text for _, text in gap_texts]
        self.assertEqual(len(gap_grid), 3)  # tiers 7, 8, 9
        self.assertIn("ApiSeven", gap_labels)
        self.assertIn("ApiNine", gap_labels)
        self.assertFalse(any(text.startswith("Tier ") for text in gap_labels))

        # 4. Points strictly above max named tier still render without invented labels
        above_data = ProfileCardData(
            **{
                **base.__dict__,
                "tier_labels": {1: "ApiOne"},
            }
        )
        above_texts, above_grid, above_series = _capture_chart_draws(above_data)
        above_labels = [text for _, text in above_texts]
        self.assertGreaterEqual(len(above_grid), 2)
        self.assertFalse(any(text.startswith("Tier ") for text in above_labels))
        self.assertEqual(len(above_series), 1)
        for _, py in above_series[0]:
            self.assertGreaterEqual(py, plot_y0)
            self.assertLessEqual(py, plot_y1)

    def test_missing_subrank_progress_omits_section(self) -> None:
        base = _full_fixture()
        no_progress = ProfileCardData(
            **{**base.__dict__, "subrank_current_xp": None, "subrank_cap_xp": None}
        )

        png_full, drawn_full = _capture_drawn_texts(base)
        png_omitted, drawn_omitted = _capture_drawn_texts(no_progress)

        self.assertNotEqual(png_full, png_omitted)
        self.assertIn("SUBRANK PROGRESS", [text for _, text in drawn_full])
        omitted_texts = [text for _, text in drawn_omitted]
        self.assertNotIn("SUBRANK PROGRESS", omitted_texts)
        self.assertNotIn("unknown", omitted_texts)

    def test_missing_ranked_delta_renders_dash_in_third_box(self) -> None:
        base = _full_fixture()
        no_delta = ProfileCardData(**{**base.__dict__, "ranked_delta": None})

        _, drawn = _capture_drawn_texts(no_delta)
        texts = [text for _, text in drawn]
        self.assertIn("RANKED DELTA", texts)
        self.assertIn("-", texts)
        self.assertNotIn("unknown", texts)

    def test_does_not_render_footer_text(self) -> None:
        png, drawn = _capture_drawn_texts(_full_fixture())
        texts = [text for _, text in drawn]
        self.assertNotIn("deadlock-api.com", texts)
        self.assertFalse(hasattr(card_mod, "COLOR_TEXT_FOOTER"))
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.size, (CARD_WIDTH, CARD_HEIGHT))

    def test_partial_ranked_coverage_renders_marker_under_ranked_record(self) -> None:
        base = _full_fixture()
        complete_data = ProfileCardData(**{**base.__dict__, "ranked_coverage": "complete"})
        partial_data = ProfileCardData(**{**base.__dict__, "ranked_coverage": "partial"})

        png_default, _ = _capture_drawn_texts(base)
        png_complete, drawn_complete = _capture_drawn_texts(complete_data)
        png_partial, drawn_partial = _capture_drawn_texts(partial_data)

        self.assertEqual(png_default, png_complete)
        self.assertNotEqual(png_complete, png_partial)

        complete_texts = [text for _, text in drawn_complete]
        partial_texts = [text for _, text in drawn_partial]
        self.assertIn("60.9% win rate", complete_texts)
        self.assertFalse(any("partial" in text.casefold() for text in complete_texts))
        self.assertIn("60.9% \u00b7 partial history", partial_texts)

        record_y = next(xy[1] for xy, text in drawn_partial if text == "14 W / 9 L")
        marker_y = next(xy[1] for xy, text in drawn_partial if text == "60.9% \u00b7 partial history")
        self.assertGreater(marker_y, record_y)

    def test_load_font_passes_bundled_asset_paths_to_truetype(self) -> None:
        captured_paths: list[object] = []
        real_truetype = card_mod.ImageFont.truetype

        def _recording_truetype(font, *args, **kwargs):
            captured_paths.append(font)
            return real_truetype(font, *args, **kwargs)

        expected_assets_dir = (Path(card_mod.__file__).resolve().parent / "assets").resolve()
        card_mod._load_font.cache_clear()
        try:
            with mock.patch.object(card_mod.ImageFont, "truetype", side_effect=_recording_truetype):
                render_profile_card(_full_fixture())
        finally:
            card_mod._load_font.cache_clear()

        self.assertTrue(captured_paths)
        resolved_names: set[str] = set()
        for font_arg in captured_paths:
            self.assertIsInstance(font_arg, (str, Path))
            resolved = Path(font_arg).resolve()
            self.assertTrue(
                resolved.is_relative_to(expected_assets_dir),
                msg=f"{resolved} is outside {expected_assets_dir}",
            )
            self.assertTrue(resolved.is_file(), msg=f"{resolved} does not exist")
            resolved_names.add(resolved.name)

        self.assertIn("Inter-Regular.ttf", resolved_names)
        self.assertIn("Inter-SemiBold.ttf", resolved_names)

    def test_missing_bundled_font_raises_instead_of_falling_back(self) -> None:
        missing_fonts = {
            "regular": card_mod._ASSETS_DIR / "NonExistent-Regular.ttf",
            "semibold": card_mod._ASSETS_DIR / "NonExistent-SemiBold.ttf",
        }

        card_mod._load_font.cache_clear()
        try:
            with mock.patch.dict(card_mod._FONT_PATHS, missing_fonts, clear=True):
                with self.assertRaises(FileNotFoundError):
                    render_profile_card(_full_fixture())

                # Even if ImageFont.truetype would resolve a system font of the same basename,
                # _load_font must fail before calling it.
                card_mod._load_font.cache_clear()
                with mock.patch.object(card_mod.ImageFont, "truetype") as mock_truetype:
                    with self.assertRaises(FileNotFoundError):
                        render_profile_card(_full_fixture())
                    mock_truetype.assert_not_called()
        finally:
            card_mod._load_font.cache_clear()

    def test_recent_matches_render_rows_colors_and_missing_values(self) -> None:
        base = _full_fixture()
        matches = (
            RecentMatch("Seven", True, 12, 1, 9, 41_500, 1_865, mode_initial="R"),
            RecentMatch("Infernus", False, 3, 7, 6, 28_000, 3_725, mode_initial="S"),
            RecentMatch("Mo & Krill", None, 5, None, 3, None, None, mode_initial="B"),
            RecentMatch("", False, None, None, None, 0, 0, mode_initial="X"),
            RecentMatch("Haze", True, 7, 4, 8, 30_100, 1_500),
            RecentMatch("ShouldNotAppear", True, 1, 1, 1, 10_000, 900, mode_initial="R"),
        )
        data = ProfileCardData(**{**base.__dict__, "recent_matches": matches})

        drawn_calls: list[tuple[tuple[float, float], str, object, object]] = []
        orig_text = ImageDraw.ImageDraw.text

        def _recording_text(self, xy, text, *args, **kwargs):
            drawn_calls.append((xy, text, kwargs.get("fill"), kwargs.get("anchor")))
            return orig_text(self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", _recording_text):
            png = render_profile_card(data)

        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(png), 10_240)
        self.assertFalse(hasattr(card_mod, "COLOR_MATCH_WIN_BG"))
        self.assertFalse(hasattr(card_mod, "COLOR_MATCH_LOSS_BG"))
        win_border_rgb = ImageColor.getrgb(card_mod.COLOR_MATCH_WIN_BORDER)
        loss_border_rgb = ImageColor.getrgb(card_mod.COLOR_MATCH_LOSS_BORDER)
        win_top_rgb = ImageColor.getrgb(card_mod.COLOR_MATCH_WIN_GRADIENT_TOP)
        loss_top_rgb = ImageColor.getrgb(card_mod.COLOR_MATCH_LOSS_GRADIENT_TOP)
        neutral_bg_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE)
        neutral_border_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE_BORDER)
        panel_rgb = ImageColor.getrgb(card_mod.COLOR_PANEL)
        panel_border_rgb = ImageColor.getrgb(card_mod.COLOR_PANEL_BORDER)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.size, (CARD_WIDTH, CARD_HEIGHT))
            row_kinds = ("win", "loss", "neutral", "loss", "win")
            for idx, kind in enumerate(row_kinds):
                ry = 1036 + idx * 66
                top_px = img.getpixel((836, ry + 2))
                mid_px = img.getpixel((836, ry + 28))
                bot_px = img.getpixel((836, ry + 54))
                left_glow = img.getpixel((44, ry + 28))
                right_glow = img.getpixel((856, ry + 28))
                self.assertEqual(img.getpixel((24, ry + 28)), panel_border_rgb, msg=f"row {idx} panel border")

                if kind == "win":
                    for border_pt in ((450, ry), (450, ry + 56), (48, ry + 28), (852, ry + 28)):
                        self.assertEqual(img.getpixel(border_pt), win_border_rgb, msg=f"row {idx} border {border_pt}")
                    self.assertGreater(top_px[1], top_px[0], msg=f"row {idx} top green")
                    self.assertGreater(top_px[1], top_px[2], msg=f"row {idx} top green")
                    self.assertGreater(bot_px[1], bot_px[0], msg=f"row {idx} bottom green")
                    self.assertGreater(bot_px[1], bot_px[2], msg=f"row {idx} bottom green")
                    self.assertNotEqual(top_px, bot_px, msg=f"row {idx} gradient")
                    self.assertGreater(sum(top_px), sum(bot_px), msg=f"row {idx} top brighter")
                    self.assertGreater(sum(img.getpixel((836, ry + 1))), sum(win_top_rgb), msg=f"row {idx} top gloss")
                    glow_samples = [left_glow, right_glow]
                    if idx == 0:
                        glow_samples.append(img.getpixel((450, ry - 4)))
                    if idx == 4:
                        glow_samples.append(img.getpixel((450, ry + 56 + 4)))
                    for glow_px in glow_samples:
                        self.assertNotEqual(glow_px, panel_rgb, msg=f"row {idx} win glow")
                        self.assertGreater(glow_px[1] - panel_rgb[1], 0, msg=f"row {idx} win glow green lift")
                        self.assertGreater(
                            glow_px[1] - panel_rgb[1],
                            glow_px[0] - panel_rgb[0],
                            msg=f"row {idx} win glow green dominant",
                        )
                elif kind == "loss":
                    for border_pt in ((450, ry), (450, ry + 56), (48, ry + 28), (852, ry + 28)):
                        self.assertEqual(img.getpixel(border_pt), loss_border_rgb, msg=f"row {idx} border {border_pt}")
                    self.assertGreater(top_px[0], top_px[1], msg=f"row {idx} top red")
                    self.assertGreater(top_px[0], top_px[2], msg=f"row {idx} top red")
                    self.assertGreater(bot_px[0], bot_px[1], msg=f"row {idx} bottom red")
                    self.assertGreater(bot_px[0], bot_px[2], msg=f"row {idx} bottom red")
                    self.assertNotEqual(top_px, bot_px, msg=f"row {idx} gradient")
                    self.assertGreater(sum(top_px), sum(bot_px), msg=f"row {idx} top brighter")
                    self.assertGreater(sum(img.getpixel((836, ry + 1))), sum(loss_top_rgb), msg=f"row {idx} top gloss")
                    for glow_px in (left_glow, right_glow):
                        self.assertNotEqual(glow_px, panel_rgb, msg=f"row {idx} loss glow")
                        self.assertGreater(glow_px[0] - panel_rgb[0], 0, msg=f"row {idx} loss glow red lift")
                        self.assertGreater(
                            glow_px[0] - panel_rgb[0],
                            glow_px[1] - panel_rgb[1],
                            msg=f"row {idx} loss glow red dominant",
                        )
                        self.assertGreater(
                            glow_px[0] - panel_rgb[0],
                            glow_px[2] - panel_rgb[2],
                            msg=f"row {idx} loss glow red dominant",
                        )
                else:
                    for border_pt in ((450, ry), (450, ry + 56), (48, ry + 28), (852, ry + 28)):
                        self.assertEqual(img.getpixel(border_pt), neutral_border_rgb, msg=f"row {idx} neutral border")
                    self.assertEqual(top_px, neutral_bg_rgb, msg=f"row {idx} neutral top")
                    self.assertEqual(mid_px, neutral_bg_rgb, msg=f"row {idx} neutral mid")
                    self.assertEqual(bot_px, neutral_bg_rgb, msg=f"row {idx} neutral bot")
                    self.assertEqual(left_glow, panel_rgb, msg=f"row {idx} neutral left")
                    self.assertEqual(right_glow, panel_rgb, msg=f"row {idx} neutral right")

        texts = [text for _, text, _, _ in drawn_calls]
        self.assertIn("RECENT MATCHES", texts)
        self.assertNotIn("No recent matches", texts)
        self.assertNotIn("ShouldNotAppear", texts)
        self.assertFalse(any("None" in text for text in texts))

        # Column header line aligns with each numeric column in muted style
        heading_y = next(xy[1] for xy, text, _, _ in drawn_calls if text == "RECENT MATCHES")
        header_entries = {
            text: (xy[0], fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy[1] == heading_y
        }
        self.assertEqual(
            set(header_entries),
            {"RECENT MATCHES", "K/D/A", "SOULS", "TIME"},
        )
        self.assertEqual(header_entries["RECENT MATCHES"], (48, card_mod.COLOR_TEXT_MUTED, "lt"))
        self.assertEqual(header_entries["K/D/A"], (528, card_mod.COLOR_TEXT_MUTED, "rt"))
        self.assertEqual(header_entries["SOULS"], (690, card_mod.COLOR_TEXT_MUTED, "rt"))
        self.assertEqual(
            header_entries["TIME"],
            (CARD_WIDTH - 72, card_mod.COLOR_TEXT_MUTED, "rt"),
        )

        # Column at x=360 renders mode initials (R, S, B, ?) in primary text color, never W or L
        mode_col_draws = [
            (xy[1], text, fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy[0] == 360
        ]
        self.assertEqual(len(mode_col_draws), 5)
        self.assertFalse(any(text in ("W", "L") for _, text, _, _ in mode_col_draws))

        # First row: Ranked mode initial R, K/D/A, formatted net worth, M:SS duration
        self.assertIn("Seven", texts)
        self.assertIn("12/1/9", texts)
        self.assertIn("41,500", texts)
        self.assertIn("31:05", texts)
        seven_y = next(xy[1] for xy, text, _, _ in drawn_calls if text == "Seven")
        seven_cols = {
            text: xy[0]
            for xy, text, _, _ in drawn_calls
            if xy[1] == seven_y
        }
        self.assertEqual(seven_cols["12/1/9"], header_entries["K/D/A"][0])
        self.assertEqual(seven_cols["41,500"], header_entries["SOULS"][0])
        self.assertEqual(seven_cols["31:05"], header_entries["TIME"][0])
        seven_mode = next(
            (text, fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy == (360, seven_y)
        )
        self.assertEqual(seven_mode, ("R", card_mod.COLOR_TEXT_PRIMARY, "mm"))

        # Second row: Standard mode initial S, H:MM:SS duration
        self.assertIn("Infernus", texts)
        self.assertIn("3/7/6", texts)
        self.assertIn("28,000", texts)
        self.assertIn("1:02:05", texts)
        infernus_y = next(xy[1] for xy, text, _, _ in drawn_calls if text == "Infernus")
        infernus_mode = next(
            (text, fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy == (360, infernus_y)
        )
        self.assertEqual(infernus_mode, ("S", card_mod.COLOR_TEXT_PRIMARY, "mm"))

        # Third row: Street Brawl mode initial B, missing numbers draw ?
        mo_y = next(xy[1] for xy, text, _, _ in drawn_calls if text == "Mo & Krill")
        mo_row = [(xy[0], text, fill, anchor) for xy, text, fill, anchor in drawn_calls if xy[1] == mo_y]
        mo_mode = next((text, fill, anchor) for x, text, fill, anchor in mo_row if x == 360)
        self.assertEqual(mo_mode, ("B", card_mod.COLOR_TEXT_PRIMARY, "mm"))
        mo_texts = [text for _, text, _, _ in mo_row]
        self.assertIn("5/?/3", mo_texts)
        self.assertGreaterEqual(mo_texts.count("?"), 2)

        # Fourth row: invalid mode_initial renders ?, missing hero draws "unknown",
        # missing K/D/A draws "?/?/?", zero values render as 0 / 0:00
        unknown_y = next(
            xy[1] for xy, text, _, _ in drawn_calls if text == "unknown" and xy[1] > 1000
        )
        unknown_mode = next(
            (text, fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy == (360, unknown_y)
        )
        self.assertEqual(unknown_mode, ("?", card_mod.COLOR_TEXT_PRIMARY, "mm"))
        unknown_texts = [text for xy, text, _, _ in drawn_calls if xy[1] == unknown_y]
        self.assertIn("?/?/?", unknown_texts)
        self.assertIn("0", unknown_texts)
        self.assertIn("0:00", unknown_texts)

        # Fifth row: default/missing mode_initial renders ? and keeps the 24px inner bottom margin
        haze_y = next(xy[1] for xy, text, _, _ in drawn_calls if text == "Haze")
        haze_mode = next(
            (text, fill, anchor)
            for xy, text, fill, anchor in drawn_calls
            if xy == (360, haze_y)
        )
        self.assertEqual(haze_mode, ("?", card_mod.COLOR_TEXT_PRIMARY, "mm"))
        self.assertGreater(haze_y, 1002)
        self.assertEqual((CARD_HEIGHT - 24) - (haze_y + 28), 24)

    def test_recent_match_portrait_draws_clipped_circle_with_name_to_right(self) -> None:
        base = _full_fixture()
        solid_red = _make_sample_png((64, 64), (220, 40, 40, 255))

        transparent_img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        ImageDraw.Draw(transparent_img).ellipse((16, 16, 48, 48), fill=(40, 200, 90, 255))
        transparent_buf = io.BytesIO()
        transparent_img.save(transparent_buf, format="PNG")
        transparent_png = transparent_buf.getvalue()

        matches = (
            RecentMatch("Seven", True, 12, 1, 9, 41_500, 1_865, hero_icon_png=solid_red, mode_initial="R"),
            RecentMatch("Infernus", False, 3, 7, 6, 28_000, 1_900, hero_icon_png=transparent_png, mode_initial="S"),
        )
        data = ProfileCardData(**{**base.__dict__, "recent_matches": matches})

        png, drawn = _capture_drawn_texts(data)

        row0_icon_x = 68
        row0_icon_y = 1036 + (56 - 36) // 2
        row1_icon_y = 1036 + 66 + (56 - 36) // 2
        backing_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE_BORDER)

        with Image.open(io.BytesIO(png)) as img:
            # Row 0: opaque portrait fills circle center and is clipped outside the circle over win row gradient
            self.assertEqual(img.getpixel((row0_icon_x + 18, row0_icon_y + 18)), (220, 40, 40))
            row0_corner = img.getpixel((row0_icon_x, row0_icon_y))
            self.assertEqual(row0_corner, img.getpixel((836, row0_icon_y)))
            self.assertGreater(row0_corner[1], row0_corner[0])
            self.assertGreater(row0_corner[1], row0_corner[2])
            self.assertNotEqual(row0_corner, (220, 40, 40))
            # Row 1: transparent portrait pixels inside circle composite over circle backing, not black
            self.assertEqual(img.getpixel((row0_icon_x + 18, row1_icon_y + 18)), (40, 200, 90))
            self.assertEqual(img.getpixel((row0_icon_x + 18, row1_icon_y + 4)), backing_rgb)
            row1_corner = img.getpixel((row0_icon_x, row1_icon_y))
            self.assertEqual(row1_corner, img.getpixel((836, row1_icon_y)))
            self.assertGreater(row1_corner[0], row1_corner[1])
            self.assertGreater(row1_corner[0], row1_corner[2])

        seven_xy = next(xy for xy, text in drawn if text == "Seven")
        self.assertGreater(seven_xy[0], row0_icon_x + 36)
        self.assertEqual(seven_xy[0], 116)
        self.assertEqual(seven_xy[1], 1036 + 28)

        # Mode initial and numeric columns stay in place, and no fallback initial is drawn for portrait rows
        row0_texts = [(xy[0], text) for xy, text in drawn if xy[1] == seven_xy[1]]
        self.assertIn((360, "R"), row0_texts)
        self.assertNotIn((360, "W"), row0_texts)
        self.assertIn((528, "12/1/9"), row0_texts)
        self.assertIn((690, "41,500"), row0_texts)
        self.assertIn((CARD_WIDTH - 72, "31:05"), row0_texts)
        self.assertNotIn((row0_icon_x + 18, "S"), row0_texts)

    def test_recent_match_missing_or_corrupt_portrait_renders_muted_initial_circle(self) -> None:
        base = _full_fixture()
        missing_data = ProfileCardData(
            **{
                **base.__dict__,
                "recent_matches": (
                    RecentMatch("Infernus", False, 3, 7, 6, 28_000, 1_800, hero_icon_png=None),
                    RecentMatch("", True, 1, 2, 3, 10_000, 900, hero_icon_png=None),
                ),
            }
        )
        corrupt_data = ProfileCardData(
            **{
                **base.__dict__,
                "recent_matches": (
                    RecentMatch("Infernus", False, 3, 7, 6, 28_000, 1_800, hero_icon_png=b"not-a-png"),
                    RecentMatch("", True, 1, 2, 3, 10_000, 900, hero_icon_png=b"\x00\x01corrupt"),
                ),
            }
        )

        drawn_calls: list[tuple[tuple[float, float], str, object, object]] = []
        orig_text = ImageDraw.ImageDraw.text

        def _recording_text(self, xy, text, *args, **kwargs):
            drawn_calls.append((xy, text, kwargs.get("fill"), kwargs.get("anchor")))
            return orig_text(self, xy, text, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "text", _recording_text):
            png_missing = render_profile_card(missing_data)
        png_corrupt = render_profile_card(corrupt_data)

        self.assertTrue(png_missing.startswith(PNG_SIGNATURE))
        self.assertEqual(png_missing, png_corrupt)

        icon_x = 68
        row0_icon_y = 1036 + (56 - 36) // 2
        row1_icon_y = 1036 + 66 + (56 - 36) // 2
        circle_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE_BORDER)

        with Image.open(io.BytesIO(png_missing)) as img:
            row0_corner = img.getpixel((icon_x, row0_icon_y))
            self.assertEqual(row0_corner, img.getpixel((836, row0_icon_y)))
            self.assertGreater(row0_corner[0], row0_corner[1])
            self.assertGreater(row0_corner[0], row0_corner[2])
            self.assertEqual(img.getpixel((icon_x + 6, row0_icon_y + 18)), circle_rgb)
            row1_corner = img.getpixel((icon_x, row1_icon_y))
            self.assertEqual(row1_corner, img.getpixel((836, row1_icon_y)))
            self.assertGreater(row1_corner[1], row1_corner[0])
            self.assertGreater(row1_corner[1], row1_corner[2])

        self.assertIn(
            ((icon_x + 18, row0_icon_y + 18), "I", card_mod.COLOR_TEXT_MUTED, "mm"),
            drawn_calls,
        )
        self.assertIn(
            ((icon_x + 18, row1_icon_y + 18), "U", card_mod.COLOR_TEXT_MUTED, "mm"),
            drawn_calls,
        )

    def test_empty_recent_matches_draws_heading_and_empty_row(self) -> None:
        base = _full_fixture()
        empty_data = ProfileCardData(**{**base.__dict__, "recent_matches": ()})
        with_match = ProfileCardData(
            **{
                **base.__dict__,
                "recent_matches": (RecentMatch("Seven", True, 10, 2, 5, 30_000, 1_800),),
            }
        )

        png_empty, drawn_empty = _capture_drawn_texts(empty_data)
        png_with_match = render_profile_card(with_match)

        texts = [text for _, text in drawn_empty]
        self.assertIn("RECENT MATCHES", texts)
        self.assertIn("No recent matches", texts)
        self.assertNotIn("K/D/A", texts)
        self.assertNotIn("SOULS", texts)
        self.assertNotIn("TIME", texts)
        self.assertNotEqual(png_empty, png_with_match)

        neutral_bg_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE)
        neutral_border_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE_BORDER)
        panel_rgb = ImageColor.getrgb(card_mod.COLOR_PANEL)
        ry = 1036
        with Image.open(io.BytesIO(png_empty)) as img:
            self.assertEqual(img.getpixel((836, ry + 28)), neutral_bg_rgb)
            self.assertEqual(img.getpixel((450, ry)), neutral_border_rgb)
            for pt in ((450, ry - 4), (450, ry + 56 + 4), (44, ry + 28), (856, ry + 28)):
                self.assertEqual(img.getpixel(pt), panel_rgb, msg=f"empty row surround {pt}")

    def test_unknown_recent_match_row_keeps_neutral_fill_border_and_surround(self) -> None:
        base = _full_fixture()
        unknown_only = ProfileCardData(
            **{
                **base.__dict__,
                "recent_matches": (
                    RecentMatch("Mo & Krill", None, 5, 4, 3, 25_000, 1_500, mode_initial="B"),
                ),
            }
        )
        png = render_profile_card(unknown_only)
        neutral_bg_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE)
        neutral_border_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE_BORDER)
        panel_rgb = ImageColor.getrgb(card_mod.COLOR_PANEL)
        ry = 1036
        with Image.open(io.BytesIO(png)) as img:
            for pt in ((836, ry + 2), (836, ry + 28), (836, ry + 54)):
                self.assertEqual(img.getpixel(pt), neutral_bg_rgb)
            for pt in ((450, ry), (450, ry + 56), (48, ry + 28), (852, ry + 28)):
                self.assertEqual(img.getpixel(pt), neutral_border_rgb)
            for pt in ((450, ry - 4), (450, ry + 56 + 4), (44, ry + 28), (856, ry + 28)):
                self.assertEqual(img.getpixel(pt), panel_rgb, msg=f"unknown row surround {pt}")

    def test_matches_last_30d_renders_in_header_and_omits_when_none(self) -> None:
        base = _full_fixture()
        with_count = ProfileCardData(**{**base.__dict__, "matches_last_30d": 89})
        with_one = ProfileCardData(**{**base.__dict__, "matches_last_30d": 1})
        without_count = ProfileCardData(**{**base.__dict__, "matches_last_30d": None})

        png_with, drawn_with = _capture_drawn_texts(with_count)
        _, drawn_one = _capture_drawn_texts(with_one)
        png_without, drawn_without = _capture_drawn_texts(without_count)

        self.assertNotEqual(png_with, png_without)
        with_texts = [text for _, text in drawn_with]
        self.assertIn("89 matches in the last 30 days", with_texts)
        season_y = next(xy[1] for xy, text in drawn_with if text == "Beta Season 2")
        count_y = next(
            xy[1] for xy, text in drawn_with if text == "89 matches in the last 30 days"
        )
        self.assertGreater(count_y, season_y)
        self.assertLess(count_y, 272)

        self.assertIn("1 match in the last 30 days", [text for _, text in drawn_one])
        self.assertFalse(any("30 days" in text for _, text in drawn_without))

    def test_module_imports_and_renders_without_discord_aiohttp_or_asyncio(self) -> None:
        repo_root = str(Path(__file__).resolve().parent.parent)
        script = (
            "import sys\n"
            "for name in ('discord', 'aiohttp', 'asyncio'):\n"
            "    sys.modules[name] = None\n"
            "from modules.deadlock.card import ProfileCardData, render_profile_card\n"
            "png = render_profile_card(ProfileCardData(player_name='Pure'))\n"
            "assert png.startswith(b'\\x89PNG\\r\\n\\x1a\\n'), 'invalid png'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
