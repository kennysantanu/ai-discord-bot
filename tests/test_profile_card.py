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

        _, drawn = _capture_drawn_texts(card_data)
        texts = [text for _, text in drawn]
        self.assertIn(card_mod._format_utc_short_date(first_ts), texts)
        self.assertIn(card_mod._format_utc_short_date(last_ts), texts)
        self.assertFalse(any("Season start" in text for text in texts))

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
                elif kwargs.get("fill") == card_mod.COLOR_BLURPLE:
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
