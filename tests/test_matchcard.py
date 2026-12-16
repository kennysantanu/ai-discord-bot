"""Tests for pure helpers and the Pillow renderer for Deadlock post-match cards."""

from __future__ import annotations

import datetime
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock
from zoneinfo import ZoneInfoNotFoundError

from PIL import Image, ImageColor, ImageDraw

import modules.deadlock.card as card_mod
import modules.deadlock.matchcard as matchcard_mod
from modules.deadlock.matchcard import (
    COLOR_MVP_BG,
    COLOR_ROW_QUERIED_BG,
    COLOR_TEAM_ARCHMOTHER,
    COLOR_TEAM_HIDDEN_KING,
    MATCH_CARD_HEIGHT,
    MATCH_CARD_WIDTH,
    MatchCardData,
    MatchItem,
    MatchPlayer,
    QueriedPlayerStats,
    compute_soul_lead_series,
    extract_death_times,
    extract_final_build_items,
    extract_player_combat_stats,
    extract_queried_player_stats,
    extract_rank_change,
    format_compact_k,
    format_match_date,
    format_rank_change,
    render_match_card,
    sort_team_players,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_sample_png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _full_fixture(*, victory: bool = False, rank_change: int | None = -350) -> MatchCardData:
    icon_blue = _make_sample_png((64, 64), (70, 130, 220, 255))
    icon_red = _make_sample_png((64, 64), (210, 75, 75, 255))
    avatar_png = _make_sample_png((128, 128), (180, 140, 80, 255))
    item_png = _make_sample_png((64, 64), (255, 255, 255, 255))
    team0_patron_png = _make_sample_png((64, 64), (215, 165, 55, 255))
    team1_patron_png = _make_sample_png((64, 64), (75, 175, 225, 255))

    # Intentionally unsorted by lane/slot to verify lane-ascending ordering.
    your_team = (
        MatchPlayer(
            account_id=101,
            team=0,
            hero_name="Abrams",
            player_name="TankMain",
            kills=4,
            deaths=4,
            assists=2,
            net_worth=34_668,
            level=31,
            won=victory,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=6,
            player_slot=6,
            player_damage=19_200,
            boss_damage=1_450,
            player_healing=8_120,
        ),
        MatchPlayer(
            account_id=102,
            team=0,
            hero_name="Haze",
            player_name="Shadow",
            kills=3,
            deaths=9,
            assists=2,
            net_worth=30_481,
            level=30,
            won=victory,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=6,
            player_slot=5,
            player_damage=25_100,
            boss_damage=3_100,
            player_healing=2_400,
        ),
        MatchPlayer(
            account_id=193776855,
            team=0,
            hero_name="Calico",
            player_name="Zoidus",
            kills=1,
            deaths=13,
            assists=7,
            net_worth=25_882,
            level=27,
            won=victory,
            is_queried=True,
            icon_png=icon_blue,
            assigned_lane=4,
            player_slot=1,
            player_damage=16_948,
            boss_damage=3_412,
            player_healing=6_815,
        ),
        MatchPlayer(
            account_id=104,
            team=0,
            hero_name="Infernus",
            player_name="Burner",
            kills=1,
            deaths=9,
            assists=5,
            net_worth=25_860,
            level=28,
            won=victory,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=1,
            player_slot=2,
            player_damage=27_500,
            boss_damage=2_200,
            player_healing=1_100,
        ),
        MatchPlayer(
            account_id=105,
            team=0,
            hero_name="Seven",
            player_name="Volts",
            kills=4,
            deaths=6,
            assists=3,
            net_worth=29_086,
            level=29,
            won=victory,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=4,
            player_slot=4,
            mvp_rank=3,
            player_damage=33_400,
            boss_damage=177,
            player_healing=6_050,
        ),
        MatchPlayer(
            account_id=106,
            team=0,
            hero_name="Lash",
            player_name="Grapple",
            kills=1,
            deaths=7,
            assists=5,
            net_worth=27_401,
            level=28,
            won=victory,
            is_queried=False,
            icon_png=icon_blue,
            assigned_lane=1,
            player_slot=3,
            player_damage=22_300,
            boss_damage=2_890,
            player_healing=7_120,
        ),
    )
    enemy_team = (
        MatchPlayer(
            account_id=201,
            team=1,
            hero_name="Wraith",
            player_name="Rascphina",
            kills=3,
            deaths=1,
            assists=21,
            net_worth=41_039,
            level=33,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=1,
            player_slot=9,
            player_damage=20_765,
            boss_damage=4_317,
            player_healing=14_926,
        ),
        MatchPlayer(
            account_id=202,
            team=1,
            hero_name="Vindicta",
            player_name="Scope",
            kills=14,
            deaths=1,
            assists=12,
            net_worth=40_090,
            level=33,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=6,
            player_slot=10,
            mvp_rank=2,
            player_damage=23_509,
            boss_damage=10_438,
            player_healing=10_582,
        ),
        MatchPlayer(
            account_id=203,
            team=1,
            hero_name="Paradox",
            player_name="Swapper",
            kills=11,
            deaths=5,
            assists=13,
            net_worth=37_788,
            level=32,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=4,
            player_slot=12,
            mvp_rank=1,
            player_damage=31_500,
            boss_damage=31_908,
            player_healing=7_804,
        ),
        MatchPlayer(
            account_id=204,
            team=1,
            hero_name="Mirage",
            player_name="Sandman",
            kills=6,
            deaths=1,
            assists=15,
            net_worth=39_726,
            level=33,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=1,
            player_slot=8,
            player_damage=29_400,
            boss_damage=8_200,
            player_healing=7_100,
        ),
        MatchPlayer(
            account_id=205,
            team=1,
            hero_name="Pocket",
            player_name="Suitcase",
            kills=9,
            deaths=5,
            assists=20,
            net_worth=39_747,
            level=33,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=4,
            player_slot=11,
            player_damage=38_100,
            boss_damage=4_500,
            player_healing=8_900,
        ),
        MatchPlayer(
            account_id=206,
            team=1,
            hero_name="Dynamo",
            player_name="Singularity",
            kills=5,
            deaths=1,
            assists=22,
            net_worth=40_729,
            level=33,
            won=not victory,
            is_queried=False,
            icon_png=icon_red,
            assigned_lane=6,
            player_slot=7,
            player_damage=26_400,
            boss_damage=2_100,
            player_healing=17_200,
        ),
    )
    return MatchCardData(
        match_id=155284374,
        duration_s=1988,
        start_time=1797410645,
        now=1797410645 + 11 * 3600 + 300,
        match_mode=4,
        queried_team=0,
        victory=victory,
        players=your_team + enemy_team,
        hero_name="Calico",
        queried_account_id=193776855,
        queried_player_name="Zoidus",
        avatar_png=avatar_png,
        rank_change=rank_change,
        initial_rank_label="Sentinel I",
        soul_lead_series=(
            (180, 10_718, 10_482),
            (540, 33_197, 35_151),
            (900, 65_380, 79_432),
            (1500, 125_435, 149_249),
            (1988, 173_378, 239_117),
        ),
        death_times=(57, 224, 488, 618, 694, 788, 853, 1014, 1157, 1230, 1349, 1675, 1864),
        queried_stats=QueriedPlayerStats(
            level=27,
            player_damage=16_948,
            player_damage_taken=22_169,
            player_healing=6_815,
        ),
        items=(
            MatchItem(item_id=1, name="Grit", slot_type="vitality", icon_png=item_png),
            MatchItem(item_id=2, name="Extra Charge", slot_type="spirit", icon_png=item_png),
            MatchItem(item_id=3, name="Tankbuster", slot_type="spirit", icon_png=None),
        ),
        team0_icon_png=team0_patron_png,
        team1_icon_png=team1_patron_png,
    )


def _capture_drawn_texts(
    data: MatchCardData,
) -> tuple[bytes, list[tuple[tuple[float, float], str, object]]]:
    drawn: list[tuple[tuple[float, float], str, object]] = []
    orig_text = ImageDraw.ImageDraw.text

    def _recording_text(self, xy, text, *args, **kwargs):
        drawn.append((xy, text, kwargs.get("fill")))
        return orig_text(self, xy, text, *args, **kwargs)

    with mock.patch.object(ImageDraw.ImageDraw, "text", _recording_text):
        png = render_match_card(data)
    return png, drawn


class MatchCardPureHelperTests(unittest.TestCase):
    def test_soul_lead_series_totals_both_teams_and_tolerates_missing_samples(self) -> None:
        raw_players = [
            {
                "team": 0,
                "stats": [
                    {"time_stamp_s": 180, "net_worth": 1000},
                    {"time_stamp_s": 360, "net_worth": 2500},
                    {"time_stamp_s": 540, "net_worth": 4000},
                ],
            },
            {
                # Missing the 360 sample; carries forward 1500 at 360 then updates at 540.
                "team": 0,
                "stats": [
                    {"time_stamp_s": 180, "net_worth": 1500},
                    {"time_stamp_s": 540, "net_worth": 3200},
                ],
            },
            {
                # Missing stats completely; must not raise.
                "team": 0,
                "stats": None,
            },
            {
                "team": 1,
                "stats": [
                    {"time_stamp_s": 180, "net_worth": 1200},
                    {"time_stamp_s": 360, "net_worth": 3000},
                    {"time_stamp_s": 540, "net_worth": 5000},
                    {"time_stamp_s": None, "net_worth": 9999},
                ],
            },
            {
                "team": 1,
                "stats": [
                    {"time_stamp_s": 360, "net_worth": 1800},
                    {"time_stamp_s": 540, "net_worth": 2900},
                ],
            },
        ]

        series = compute_soul_lead_series(raw_players)
        self.assertEqual(
            series,
            (
                (180, 2500, 1200),
                (360, 4000, 4800),
                (540, 7200, 7900),
            ),
        )
        # Team 0 is always index 1 (Hidden King) and team 1 is always index 2 (Archmother),
        # regardless of player order in the input.
        reversed_series = compute_soul_lead_series(list(reversed(raw_players)))
        self.assertEqual(reversed_series, series)
        self.assertEqual(compute_soul_lead_series([]), ())

    def test_rank_change_formatting_and_extraction(self) -> None:
        self.assertEqual(format_rank_change(350), "+350")
        self.assertEqual(format_rank_change(-350), "-350")
        self.assertEqual(format_rank_change(0), "0")
        self.assertEqual(format_rank_change(None), "-")
        self.assertEqual(format_rank_change(True), "-")  # type: ignore[arg-type]

        self.assertEqual(
            extract_rank_change(
                {
                    "initial_flat_progress": 19850,
                    "final_flat_progress": 19500,
                    "desired_progress_change": -350,
                }
            ),
            -350,
        )
        self.assertEqual(
            extract_rank_change(
                {
                    "initial_flat_progress": 19500,
                    "final_flat_progress": 19850,
                }
            ),
            350,
        )
        # Demotion protection consumed -> actual flat progress change is 0.
        self.assertEqual(
            extract_rank_change(
                {
                    "initial_flat_progress": 19850,
                    "final_flat_progress": 19850,
                    "desired_progress_change": -350,
                }
            ),
            0,
        )
        self.assertEqual(extract_rank_change({"desired_progress_change": 200}), 200)
        self.assertIsNone(extract_rank_change(None))
        self.assertIsNone(extract_rank_change({}))

    def test_sort_team_players_orders_by_lane_ascending_then_slot(self) -> None:
        players = [
            MatchPlayer(hero_name="Lane6Slot6", assigned_lane=6, player_slot=6),
            MatchPlayer(hero_name="NoLane", assigned_lane=None, player_slot=1),
            MatchPlayer(hero_name="Lane4Slot4", assigned_lane=4, player_slot=4),
            MatchPlayer(hero_name="Lane1Slot3", assigned_lane=1, player_slot=3),
            MatchPlayer(hero_name="Lane4Slot1", assigned_lane=4, player_slot=1),
            MatchPlayer(hero_name="Lane1Slot2", assigned_lane=1, player_slot=2),
            MatchPlayer(hero_name="Lane6Slot5", assigned_lane=6, player_slot=5),
        ]
        ordered = [p.hero_name for p in sort_team_players(players)]
        self.assertEqual(
            ordered,
            [
                "Lane1Slot2",
                "Lane1Slot3",
                "Lane4Slot1",
                "Lane4Slot4",
                "Lane6Slot5",
                "Lane6Slot6",
                "NoLane",
            ],
        )

    def test_extract_final_build_items_filters_sold_and_non_slot_preserves_order(self) -> None:
        items_by_id = {
            10: {"id": 10, "name": "Ability One", "item_slot_type": None},
            11: {"id": 11, "name": "Sold Item", "item_slot_type": "weapon"},
            12: {"id": 12, "name": "First Bought", "item_slot_type": "vitality"},
            13: {"id": 13, "name": "Second Bought", "item_slot_type": "spirit"},
            14: {"id": 14, "name": "Third Bought", "item_slot_type": "weapon"},
        }
        raw_items = [
            {"item_id": 10, "sold_time_s": 0, "game_time_s": 15},
            {"item_id": 13, "sold_time_s": 0, "game_time_s": 400},
            {"item_id": 11, "sold_time_s": 900, "game_time_s": 120},
            {"item_id": 999, "sold_time_s": 0, "game_time_s": 150},
            {"item_id": 12, "sold_time_s": 0, "game_time_s": 220},
            {"item_id": 14, "sold_time_s": 0, "game_time_s": 600},
        ]

        build = extract_final_build_items(raw_items, items_by_id)
        self.assertEqual([b.item_id for b in build], [12, 13, 14])
        self.assertEqual([b.name for b in build], ["First Bought", "Second Bought", "Third Bought"])
        self.assertEqual([b.slot_type for b in build], ["vitality", "spirit", "weapon"])

        # Keeps the newest 12 items by purchase time, in purchase order (dropping earliest).
        many_assets = {
            i: {"id": i, "name": f"Item {i}", "item_slot_type": "weapon"}
            for i in range(1, 20)
        }
        many_raw = [
            {"item_id": i, "sold_time_s": 0, "game_time_s": i * 60}
            for i in reversed(range(1, 20))
        ]
        newest_build = extract_final_build_items(many_raw, many_assets)
        self.assertEqual([b.item_id for b in newest_build], list(range(8, 20)))

    def test_extract_queried_player_stats(self) -> None:
        stats = extract_queried_player_stats(
            {
                "level": 27,
                "stats": [
                    {
                        "time_stamp_s": 180,
                        "level": 4,
                        "player_damage": 838,
                        "player_damage_taken": 1210,
                        "player_healing": 260,
                    },
                    {
                        "time_stamp_s": 1988,
                        "level": 27,
                        "player_damage": 16948,
                        "player_damage_taken": 22169,
                        "player_healing": 6815,
                    },
                ],
            }
        )
        self.assertEqual(
            stats,
            QueriedPlayerStats(
                level=27,
                player_damage=16948,
                player_damage_taken=22169,
                player_healing=6815,
            ),
        )
        self.assertIsNone(extract_queried_player_stats(None))

    def test_format_compact_k(self) -> None:
        self.assertEqual(format_compact_k(25_882), "25k")
        self.assertEqual(format_compact_k(6_815), "6k")
        self.assertEqual(format_compact_k(1_000), "1k")
        self.assertEqual(format_compact_k(999), "999")
        self.assertEqual(format_compact_k(177), "177")
        self.assertEqual(format_compact_k(0), "0")
        self.assertEqual(format_compact_k(None), "?")
        self.assertEqual(format_compact_k(-50), "?")
        self.assertEqual(format_compact_k(True), "?")  # type: ignore[arg-type]

    def test_extract_player_combat_stats_and_death_times(self) -> None:
        raw_player = {
            "stats": [
                {
                    "time_stamp_s": 180,
                    "player_damage": 500,
                    "boss_damage": 100,
                    "player_healing": 50,
                },
                {
                    "time_stamp_s": 1988,
                    "player_damage": 16948,
                    "boss_damage": 3412,
                    "player_healing": 6815,
                },
            ],
            "death_details": [
                {"game_time_s": 694},
                {"game_time_s": 57},
                {"game_time_s": 224.2},
                {"game_time_s": -10},
                {"game_time_s": None},
                "invalid",
            ],
        }
        self.assertEqual(extract_player_combat_stats(raw_player), (16948, 3412, 6815))
        self.assertEqual(extract_player_combat_stats({"stats": []}), (None, None, None))
        self.assertEqual(extract_player_combat_stats(None), (None, None, None))

        self.assertEqual(extract_death_times(raw_player), (57, 224, 694))
        self.assertEqual(extract_death_times({"death_details": []}), ())
        self.assertEqual(extract_death_times(None), ())

    def test_format_match_date(self) -> None:
        base = 1797410645
        pst = datetime.timezone(datetime.timedelta(hours=-8), "PST")
        self.assertEqual(format_match_date(base, tz=pst), "12/16/26")

        jan_ts = int(datetime.datetime(2026, 1, 5, 9, 30, tzinfo=pst).timestamp())
        self.assertEqual(format_match_date(jan_ts, tz=pst), "01/05/26")

        # Evening Pacific match (2026-12-16 21:00 PST = 2026-12-17 05:00 UTC)
        # defaults to America/Los_Angeles and falls back to UTC if tzdata is missing.
        evening_pst = int(datetime.datetime(2026, 12, 17, 5, 0, tzinfo=datetime.timezone.utc).timestamp())
        self.assertEqual(format_match_date(evening_pst), "12/16/26")
        with mock.patch.object(
            matchcard_mod,
            "ZoneInfo",
            side_effect=ZoneInfoNotFoundError("America/Los_Angeles"),
        ):
            self.assertEqual(format_match_date(evening_pst), "12/17/26")

        self.assertEqual(format_match_date(None, tz=pst), "")
        self.assertEqual(format_match_date(0, tz=pst), "")
        self.assertEqual(format_match_date(-10, tz=pst), "")
        self.assertEqual(format_match_date(True, tz=pst), "")  # type: ignore[arg-type]


class MatchCardRendererTests(unittest.TestCase):
    def test_full_fixture_renders_all_sections(self) -> None:
        fixture = _full_fixture(victory=False)
        png, drawn = _capture_drawn_texts(fixture)

        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(png), 10_240)
        self.assertEqual(MATCH_CARD_HEIGHT, 1622)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.size, (MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT))

        texts = [text for _, text, _ in drawn]
        # Top profile-style header (match number + date under account ID, 3rd rank/delta line on right)
        expected_match_line = f"Match #155284374 ({format_match_date(fixture.start_time)})"
        self.assertIn("Zoidus", texts)
        self.assertIn("ID 193776855", texts)
        self.assertIn(expected_match_line, texts)
        self.assertIn("DEFEAT", texts)
        self.assertIn("Ranked \u00b7 33:08", texts)
        self.assertIn("Sentinel I \u00b7", texts)
        self.assertIn("-350", texts)
        # Match number + date sits under account ID in header
        xy_account = next(xy for xy, text, _ in drawn if text == "ID 193776855")
        xy_match_id = next(xy for xy, text, _ in drawn if text == expected_match_line)
        self.assertEqual(xy_match_id[0], xy_account[0])
        self.assertGreater(xy_match_id[1], xy_account[1])
        self.assertLess(xy_match_id[1], matchcard_mod._STRIP_Y)
        # Summary strip does not duplicate K/D/A or rank header text
        self.assertNotIn("YOUR LINE", texts)
        self.assertNotIn("RANK", texts)
        self.assertNotIn("1 / 13 / 7", texts)
        self.assertNotIn("K / D / A", texts)
        self.assertNotIn("level 27", texts)
        # Compact 4-box stats strip
        self.assertIn("LEVEL", texts)
        self.assertIn("27", texts)
        self.assertIn("DAMAGE DEALT", texts)
        self.assertIn("16,948", texts)
        self.assertIn("DAMAGE TAKEN", texts)
        self.assertIn("22,169", texts)
        self.assertIn("HEALING", texts)
        self.assertIn("6,815", texts)
        # Final items row has no heading and renders item placeholder ('T' for Tankbuster)
        self.assertNotIn("YOUR ITEMS", texts)
        self.assertIn("T", texts)
        xy_item_placeholder = next(
            xy for xy, text, _ in drawn if text == "T" and xy[1] < matchcard_mod._CHART_HEADING_Y
        )
        self.assertGreater(xy_item_placeholder[1], matchcard_mod._STRIP_Y + matchcard_mod._STRIP_H)
        # Soul lead chart with patron legend labels
        self.assertIn("SOUL LEAD", texts)
        self.assertIn("Hidden King", texts)
        self.assertIn("Archmother", texts)
        self.assertNotIn("Your team", texts)
        self.assertNotIn("Enemy", texts)
        self.assertIn("00:00", texts)
        self.assertIn("33:08", texts)
        # Death timeline strip uses skull icon with no DEATHS · N text
        self.assertFalse(any("DEATHS" in t for t in texts))
        strip_y0 = matchcard_mod._DEATH_STRIP_Y
        strip_y1 = strip_y0 + matchcard_mod._DEATH_STRIP_H
        self.assertFalse(any(strip_y0 <= xy[1] <= strip_y1 for xy, _, _ in drawn))
        # Team sections (muted patron prefix + coloured result word, no soul totals)
        hk_prefix = next(
            (xy, fill) for xy, text, fill in drawn if text == "HIDDEN KING \u00b7"
        )
        arch_prefix = next(
            (xy, fill) for xy, text, fill in drawn if text == "ARCHMOTHER \u00b7"
        )
        self.assertEqual(hk_prefix[1], card_mod.COLOR_TEXT_MUTED)
        self.assertEqual(arch_prefix[1], card_mod.COLOR_TEXT_MUTED)
        hk_result = next(
            (xy, fill)
            for xy, text, fill in drawn
            if text == "DEFEAT" and xy[1] == hk_prefix[0][1]
        )
        arch_result = next(
            (xy, fill)
            for xy, text, fill in drawn
            if text == "VICTORIOUS" and xy[1] == arch_prefix[0][1]
        )
        self.assertGreater(hk_result[0][0], hk_prefix[0][0])
        self.assertEqual(hk_result[1], card_mod.COLOR_NEGATIVE)
        self.assertGreater(arch_result[0][0], arch_prefix[0][0])
        self.assertEqual(arch_result[1], COLOR_TEAM_ARCHMOTHER)
        self.assertFalse(any("SOULS" in t and ("HIDDEN KING" in t or "ARCHMOTHER" in t) for t in texts))
        self.assertFalse(any(t.startswith("YOUR TEAM") for t in texts))
        self.assertFalse(any(t.startswith("ENEMY TEAM") for t in texts))
        self.assertNotIn("LANE", texts)
        self.assertNotIn("L1", texts)
        self.assertNotIn("L4", texts)
        self.assertNotIn("L6", texts)
        # Five numeric columns left-to-right aligned with values: K/D/A, SOULS, PLYR DMG, OBJ DMG, HEALING (no LVL)
        self.assertNotIn("LVL", texts)
        self.assertNotIn("MVP", texts)
        self.assertNotIn("#1", texts)
        self.assertNotIn("#2", texts)
        self.assertNotIn("#3", texts)
        kda_header_xs = [xy[0] for xy, text, _ in drawn if text == "K/D/A"]
        souls_header_xs = [xy[0] for xy, text, _ in drawn if text == "SOULS"]
        plyr_dmg_header_xs = [xy[0] for xy, text, _ in drawn if text == "PLYR DMG"]
        obj_dmg_header_xs = [xy[0] for xy, text, _ in drawn if text == "OBJ DMG"]
        healing_header_xs = [
            xy[0] for xy, text, _ in drawn if text == "HEALING" and xy[1] >= matchcard_mod._YOUR_TEAM_HEADING_Y
        ]
        self.assertEqual(len(kda_header_xs), 2)
        self.assertEqual(len(souls_header_xs), 2)
        self.assertEqual(len(plyr_dmg_header_xs), 2)
        self.assertEqual(len(obj_dmg_header_xs), 2)
        self.assertEqual(len(healing_header_xs), 2)
        self.assertLess(kda_header_xs[0], souls_header_xs[0])
        self.assertLess(souls_header_xs[0], plyr_dmg_header_xs[0])
        self.assertLess(plyr_dmg_header_xs[0], obj_dmg_header_xs[0])
        self.assertLess(obj_dmg_header_xs[0], healing_header_xs[0])
        # Verify row values use k formatting and align with all 5 headers
        zoidus_row_cy = matchcard_mod._YOUR_TEAM_ROWS_Y0 + 2 * matchcard_mod._ROW_STRIDE + matchcard_mod._ROW_HEIGHT / 2
        zoidus_row_vals = {
            xy[0]: text
            for xy, text, _ in drawn
            if abs(xy[1] - zoidus_row_cy) < 1.0 and xy[0] >= kda_header_xs[0]
        }
        self.assertEqual(
            zoidus_row_vals,
            {
                kda_header_xs[0]: "1/13/7",
                souls_header_xs[0]: "25k",
                plyr_dmg_header_xs[0]: "16k",
                obj_dmg_header_xs[0]: "3k",
                healing_header_xs[0]: "6k",
            },
        )
        self.assertNotIn("25,882", texts)
        # Sub-1000 values stay plain numbers (Volts has boss_damage=177)
        self.assertIn("177", texts)
        # Gold MVP pills sit beside the player name on the top name line
        mvp_pill_draws = [
            (xy, text, fill) for xy, text, fill in drawn if text in ("MVP #1", "MVP #2", "MVP #3")
        ]
        self.assertEqual({t for _, t, _ in mvp_pill_draws}, {"MVP #1", "MVP #2", "MVP #3"})
        self.assertEqual(len(mvp_pill_draws), 3)
        mvp_owner_names = {"MVP #1": "Swapper", "MVP #2": "Scope", "MVP #3": "Volts"}
        for xy, pill_text, fill in mvp_pill_draws:
            self.assertEqual(fill, card_mod.COLOR_GOLD)
            owner_xy = next(
                o_xy
                for o_xy, o_text, _ in drawn
                if o_text == mvp_owner_names[pill_text]
                and o_xy[1] >= matchcard_mod._YOUR_TEAM_ROWS_Y0
            )
            self.assertGreater(xy[0], owner_xy[0])
            self.assertLess(xy[0], matchcard_mod._NAME_RIGHT_LIMIT)
            self.assertAlmostEqual(xy[1], owner_xy[1] + 9, delta=2)
        # Vertical section order: header -> stats strip -> items -> chart -> deaths -> teams
        y_header = next(
            xy[1] for xy, text, _ in drawn if text == "DEFEAT" and xy[1] < matchcard_mod._STRIP_Y
        )
        y_strip = next(xy[1] for xy, text, _ in drawn if text == "DAMAGE DEALT")
        y_items = xy_item_placeholder[1]
        y_chart = next(xy[1] for xy, text, _ in drawn if text == "SOUL LEAD")
        xy_hidden_king = hk_prefix[0]
        xy_archmother = arch_prefix[0]
        y_your_team = xy_hidden_king[1]
        y_enemy_team = xy_archmother[1]
        expected_text_x = (
            matchcard_mod._CONTENT_X0
            + matchcard_mod._PATRON_ICON_SIZE
            + matchcard_mod._PATRON_ICON_GAP
        )
        self.assertEqual(xy_hidden_king[0], expected_text_x)
        self.assertEqual(xy_archmother[0], expected_text_x)
        self.assertLess(y_header, y_strip)
        self.assertLess(y_strip, y_items)
        self.assertLess(y_items, y_chart)
        self.assertLess(y_chart, strip_y0)
        self.assertLess(strip_y1, y_your_team)
        self.assertLess(y_your_team, y_enemy_team)
        # Card ends 24 px below the last team row inside the outer panel
        last_row_bottom = (
            matchcard_mod._ENEMY_TEAM_ROWS_Y0
            + (matchcard_mod._MAX_TEAM_ROWS - 1) * matchcard_mod._ROW_STRIDE
            + matchcard_mod._ROW_HEIGHT
        )
        below_last_row = [(xy, text) for xy, text, _ in drawn if xy[1] > last_row_bottom]
        self.assertEqual(below_last_row, [])
        self.assertEqual(
            MATCH_CARD_HEIGHT - matchcard_mod._PANEL_MARGIN - last_row_bottom,
            24,
        )
        self.assertFalse(any("Normal" in t for t in texts))
        self.assertFalse(any("None" in t for t in texts))

    def test_missing_stats_items_and_rank_data_render_without_raising(self) -> None:
        empty_png, empty_drawn = _capture_drawn_texts(MatchCardData())
        self.assertTrue(empty_png.startswith(PNG_SIGNATURE))
        self.assertGreater(len(empty_png), 10_240)
        with Image.open(io.BytesIO(empty_png)) as img:
            self.assertEqual(img.size, (MATCH_CARD_WIDTH, MATCH_CARD_HEIGHT))

        empty_texts = [text for _, text, _ in empty_drawn]
        self.assertIn("MATCH RESULT", empty_texts)
        self.assertIn("Match #?", empty_texts)
        self.assertIn("?", empty_texts)
        self.assertIn("No soul data", empty_texts)
        self.assertIn("No items recorded", empty_texts)
        self.assertFalse(any("DEATHS" in t for t in empty_texts))
        self.assertNotIn("YOUR ITEMS", empty_texts)
        self.assertFalse(any("None" in t for t in empty_texts))
        last_row_bottom = (
            matchcard_mod._ENEMY_TEAM_ROWS_Y0
            + (matchcard_mod._MAX_TEAM_ROWS - 1) * matchcard_mod._ROW_STRIDE
            + matchcard_mod._ROW_HEIGHT
        )
        self.assertFalse(any(xy[1] > last_row_bottom for xy, _, _ in empty_drawn))

        # No rank data -> top-right header block stays at two lines (no 3rd line at y=148).
        header_right_draws = [
            text
            for xy, text, _ in empty_drawn
            if xy[0] == matchcard_mod._CONTENT_X1 and xy[1] < matchcard_mod._STRIP_Y
        ]
        self.assertEqual(header_right_draws, ["MATCH RESULT", "?"])

        partial_data = MatchCardData(
            players=(
                MatchPlayer(team=0, is_queried=True),
                MatchPlayer(team=1),
            )
        )
        partial_png, partial_drawn = _capture_drawn_texts(partial_data)
        self.assertTrue(partial_png.startswith(PNG_SIGNATURE))
        partial_texts = [text for _, text, _ in partial_drawn]
        self.assertIn("unknown", partial_texts)
        self.assertIn("?/?/?", partial_texts)
        self.assertNotIn("? / ? / ?", partial_texts)
        self.assertIn("?", partial_texts)
        row0_cy = matchcard_mod._YOUR_TEAM_ROWS_Y0 + matchcard_mod._ROW_HEIGHT / 2
        row0_cells = {
            xy[0]: text
            for xy, text, _ in partial_drawn
            if abs(xy[1] - row0_cy) < 1.0 and xy[0] >= matchcard_mod._COL_KDA_X
        }
        self.assertEqual(
            row0_cells,
            {
                matchcard_mod._COL_KDA_X: "?/?/?",
                matchcard_mod._COL_SOULS_X: "?",
                matchcard_mod._COL_PLYR_DMG_X: "?",
                matchcard_mod._COL_OBJ_DMG_X: "?",
                matchcard_mod._COL_HEALING_X: "?",
            },
        )
        self.assertNotIn("LVL", partial_texts)
        self.assertNotIn("-", partial_texts)
        self.assertFalse(any("None" in t for t in partial_texts))

    def test_death_timeline_aligns_with_chart_draws_skull_and_white_dots(self) -> None:
        drawn_ellipses: list[tuple[tuple[float, float, float, float], object]] = []
        drawn_rects: list[tuple[tuple[float, float, float, float], object]] = []
        orig_ellipse = ImageDraw.ImageDraw.ellipse
        orig_rounded_rect = ImageDraw.ImageDraw.rounded_rectangle

        def _recording_ellipse(self, xy, *args, **kwargs):
            drawn_ellipses.append((xy, kwargs.get("fill")))
            return orig_ellipse(self, xy, *args, **kwargs)

        def _recording_rounded_rect(self, xy, *args, **kwargs):
            drawn_rects.append((xy, kwargs.get("fill")))
            return orig_rounded_rect(self, xy, *args, **kwargs)

        data_with_deaths = MatchCardData(
            duration_s=1000,
            soul_lead_series=((180, 1000, 1200), (800, 6000, 5000)),
            death_times=(0, 500, 1000),
        )
        with (
            mock.patch.object(ImageDraw.ImageDraw, "ellipse", _recording_ellipse),
            mock.patch.object(ImageDraw.ImageDraw, "rounded_rectangle", _recording_rounded_rect),
        ):
            png_pos, drawn_pos = _capture_drawn_texts(data_with_deaths)

        self.assertFalse(any("DEATHS" in t for _, t, _ in drawn_pos))
        plot_x0 = matchcard_mod._CONTENT_X0 + matchcard_mod._CHART_PLOT_LEFT_INSET
        plot_x1 = matchcard_mod._CONTENT_X1 - matchcard_mod._CHART_PLOT_RIGHT_INSET
        strip_y0 = matchcard_mod._DEATH_STRIP_Y
        strip_y1 = strip_y0 + matchcard_mod._DEATH_STRIP_H

        # Chart x-axis ticks align with plot_x0 (00:00) and plot_x1 (16:40 for 1000s duration)
        chart_y0 = matchcard_mod._CHART_Y
        chart_y1 = chart_y0 + matchcard_mod._CHART_H
        tick_start_x = next(
            xy[0] for xy, text, _ in drawn_pos if text == "00:00" and chart_y0 <= xy[1] <= chart_y1
        )
        tick_end_x = next(
            xy[0] for xy, text, _ in drawn_pos if text == "16:40" and chart_y0 <= xy[1] <= chart_y1
        )
        self.assertEqual(tick_start_x, plot_x0)
        self.assertEqual(tick_end_x, plot_x1)

        # Death track spans the exact same [plot_x0, plot_x1] as the soul lead chart
        track_rects = [
            xy
            for xy, fill in drawn_rects
            if fill == card_mod.COLOR_TRACK and strip_y0 <= xy[1] <= strip_y1
        ]
        self.assertEqual(len(track_rects), 1)
        self.assertEqual(track_rects[0][0], plot_x0)
        self.assertEqual(track_rects[0][2], plot_x1)

        # White death dots sit at exact 0..duration positions matching the chart x-ticks
        death_dots = [
            xy
            for xy, fill in drawn_ellipses
            if fill == card_mod.COLOR_TEXT_PRIMARY and strip_y0 <= xy[1] <= strip_y1
        ]
        self.assertEqual(len(death_dots), 3)
        xs = [(xy[0] + xy[2]) / 2.0 for xy in death_dots]
        self.assertAlmostEqual(xs[0], plot_x0, delta=0.5)
        self.assertAlmostEqual(xs[1], (plot_x0 + plot_x1) / 2.0, delta=0.5)
        self.assertAlmostEqual(xs[2], plot_x1, delta=0.5)

        # Skull icon is rendered at the left gutter of the death strip
        skull_cx = int(round(matchcard_mod._CONTENT_X0 + matchcard_mod._CHART_PLOT_LEFT_INSET / 2.0))
        skull_cy = int(round(strip_y0 + matchcard_mod._DEATH_STRIP_H / 2.0))
        with Image.open(io.BytesIO(png_pos)) as img:
            light_pixels = 0
            for py in range(skull_cy - 9, skull_cy + 10):
                for px in range(skull_cx - 9, skull_cx + 10):
                    r, g, b = img.getpixel((px, py))
                    if r > 200 and g > 200 and b > 200:
                        light_pixels += 1
            self.assertGreater(light_pixels, 40)
            # Two dark eye sockets flanking the bright nasal bridge
            self.assertGreater(img.getpixel((skull_cx, skull_cy - 2))[0], 180)
            for px in (skull_cx - 3, skull_cx + 3):
                self.assertLess(max(img.getpixel((px, skull_cy - 2))), 60)

        drawn_ellipses.clear()
        with mock.patch.object(ImageDraw.ImageDraw, "ellipse", _recording_ellipse):
            _, drawn_zero = _capture_drawn_texts(MatchCardData(duration_s=1000, death_times=()))
        self.assertFalse(any("DEATHS" in t for _, t, _ in drawn_zero))
        zero_dots = [
            xy
            for xy, fill in drawn_ellipses
            if fill == card_mod.COLOR_TEXT_PRIMARY and strip_y0 <= xy[1] <= strip_y1
        ]
        self.assertEqual(zero_dots, [])

    def test_queried_row_is_highlighted_with_gold_and_player_name_sits_above_hero(self) -> None:
        png, drawn = _capture_drawn_texts(_full_fixture(victory=False))

        # Calico (Zoidus) is in lane 4, slot 1 -> index 2 in lane-sorted team 0
        # (after L1 slot 2 Infernus/Burner and L1 slot 3 Lash/Grapple).
        # Steam player name sits on top in gold (queried) / primary (others);
        # hero name sits below in primary (queried) / muted (others).
        row_zoidus_draws = [
            (xy, fill)
            for xy, text, fill in drawn
            if text == "Zoidus" and xy[1] >= matchcard_mod._YOUR_TEAM_ROWS_Y0
        ]
        self.assertEqual(len(row_zoidus_draws), 1)
        zoidus_xy, zoidus_fill = row_zoidus_draws[0]
        self.assertEqual(zoidus_fill, card_mod.COLOR_GOLD)

        calico_draws = [(xy, fill) for xy, text, fill in drawn if text == "Calico"]
        self.assertEqual(len(calico_draws), 1)
        calico_xy, calico_fill = calico_draws[0]
        self.assertEqual(calico_fill, card_mod.COLOR_TEXT_PRIMARY)
        self.assertLess(zoidus_xy[1], calico_xy[1])

        burner_draws = [(xy, fill) for xy, text, fill in drawn if text == "Burner"]
        infernus_draws = [(xy, fill) for xy, text, fill in drawn if text == "Infernus"]
        self.assertEqual(len(burner_draws), 1)
        self.assertEqual(len(infernus_draws), 1)
        self.assertEqual(burner_draws[0][1], card_mod.COLOR_TEXT_PRIMARY)
        self.assertEqual(infernus_draws[0][1], card_mod.COLOR_TEXT_MUTED)
        self.assertLess(burner_draws[0][0][1], infernus_draws[0][0][1])

        row2_y = matchcard_mod._YOUR_TEAM_ROWS_Y0 + 2 * matchcard_mod._ROW_STRIDE
        row0_y = matchcard_mod._YOUR_TEAM_ROWS_Y0
        gold_rgb = ImageColor.getrgb(card_mod.COLOR_GOLD)
        queried_bg_rgb = ImageColor.getrgb(COLOR_ROW_QUERIED_BG)
        surface_rgb = ImageColor.getrgb(card_mod.COLOR_SURFACE)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.getpixel((450, row2_y)), gold_rgb)
            self.assertEqual(img.getpixel((450, row2_y + 10)), queried_bg_rgb)
            self.assertEqual(img.getpixel((450, row0_y + 10)), surface_rgb)

    def test_teams_are_ordered_by_lane_ascending_then_slot(self) -> None:
        _, drawn = _capture_drawn_texts(_full_fixture(victory=False))

        # Team 0 expected lane/slot order:
        # L1: Infernus (slot 2), Lash (slot 3)
        # L4: Calico (slot 1), Seven (slot 4)
        # L6: Haze (slot 5), Abrams (slot 6)
        your_expected = ["Infernus", "Lash", "Calico", "Seven", "Haze", "Abrams"]
        your_ys = [
            next(xy[1] for xy, text, _ in drawn if text == name)
            for name in your_expected
        ]
        self.assertEqual(your_ys, sorted(your_ys))

        # Team 1 expected lane/slot order:
        # L1: Mirage (slot 8), Wraith (slot 9)
        # L4: Pocket (slot 11), Paradox (slot 12)
        # L6: Dynamo (slot 7), Vindicta (slot 10)
        enemy_expected = ["Mirage", "Wraith", "Pocket", "Paradox", "Dynamo", "Vindicta"]
        enemy_ys = [
            next(xy[1] for xy, text, _ in drawn if text == name)
            for name in enemy_expected
        ]
        self.assertEqual(enemy_ys, sorted(enemy_ys))
        self.assertGreater(min(enemy_ys), max(your_ys))

    def test_victory_vs_defeat_and_rank_change_colors(self) -> None:
        win_png, win_drawn = _capture_drawn_texts(_full_fixture(victory=True, rank_change=350))
        loss_png, loss_drawn = _capture_drawn_texts(_full_fixture(victory=False, rank_change=-350))
        _, zero_drawn = _capture_drawn_texts(_full_fixture(victory=False, rank_change=0))
        _, absent_delta_drawn = _capture_drawn_texts(_full_fixture(victory=False, rank_change=None))

        self.assertNotEqual(win_png, loss_png)

        self.assertEqual(
            [(text, fill) for _, text, fill in win_drawn if text == "VICTORY"],
            [("VICTORY", card_mod.COLOR_POSITIVE)],
        )
        self.assertEqual(
            [(text, fill) for _, text, fill in win_drawn if text == "+350"],
            [("+350", card_mod.COLOR_POSITIVE)],
        )
        self.assertEqual(
            [
                (text, fill)
                for xy, text, fill in loss_drawn
                if text == "DEFEAT" and xy[1] < matchcard_mod._STRIP_Y
            ],
            [("DEFEAT", card_mod.COLOR_NEGATIVE)],
        )
        self.assertEqual(
            [(text, fill) for _, text, fill in loss_drawn if text == "-350"],
            [("-350", card_mod.COLOR_NEGATIVE)],
        )
        self.assertIn(("0", card_mod.COLOR_TEXT_MUTED), [(text, fill) for _, text, fill in zero_drawn])
        self.assertIn(("Sentinel I \u00b7", card_mod.COLOR_TEXT_MUTED), [(text, fill) for _, text, fill in zero_drawn])
        self.assertIn(("-", card_mod.COLOR_TEXT_MUTED), [(text, fill) for _, text, fill in absent_delta_drawn])
        self.assertIn(
            ("Sentinel I \u00b7", card_mod.COLOR_TEXT_MUTED),
            [(text, fill) for _, text, fill in absent_delta_drawn],
        )
        # Team block headings keep patron prefix muted and colour the result word:
        # DEFEAT in loss red, VICTORIOUS in that team's patron colour.
        win_hk_y = next(xy[1] for xy, text, _ in win_drawn if text == "HIDDEN KING \u00b7")
        win_arch_y = next(xy[1] for xy, text, _ in win_drawn if text == "ARCHMOTHER \u00b7")
        self.assertIn(
            ("HIDDEN KING \u00b7", card_mod.COLOR_TEXT_MUTED),
            [(text, fill) for _, text, fill in win_drawn],
        )
        self.assertIn(
            ("ARCHMOTHER \u00b7", card_mod.COLOR_TEXT_MUTED),
            [(text, fill) for _, text, fill in win_drawn],
        )
        self.assertEqual(
            [(text, fill) for xy, text, fill in win_drawn if xy[1] == win_hk_y and text == "VICTORIOUS"],
            [("VICTORIOUS", COLOR_TEAM_HIDDEN_KING)],
        )
        self.assertEqual(
            [(text, fill) for xy, text, fill in win_drawn if xy[1] == win_arch_y and text == "DEFEAT"],
            [("DEFEAT", card_mod.COLOR_NEGATIVE)],
        )

        loss_hk_y = next(xy[1] for xy, text, _ in loss_drawn if text == "HIDDEN KING \u00b7")
        loss_arch_y = next(xy[1] for xy, text, _ in loss_drawn if text == "ARCHMOTHER \u00b7")
        self.assertEqual(
            [(text, fill) for xy, text, fill in loss_drawn if xy[1] == loss_hk_y and text == "DEFEAT"],
            [("DEFEAT", card_mod.COLOR_NEGATIVE)],
        )
        self.assertEqual(
            [(text, fill) for xy, text, fill in loss_drawn if xy[1] == loss_arch_y and text == "VICTORIOUS"],
            [("VICTORIOUS", COLOR_TEAM_ARCHMOTHER)],
        )

    def test_item_tiles_render_square_art_as_44px_rounded_squares(self) -> None:
        bg_rgb = (232, 218, 198)
        center_rgb = (92, 148, 66)
        art = Image.new("RGBA", (200, 200), (*bg_rgb, 255))
        ImageDraw.Draw(art).rectangle((60, 60, 140, 140), fill=(*center_rgb, 255))
        buf = io.BytesIO()
        art.save(buf, format="PNG")
        shop_png = buf.getvalue()

        data = MatchCardData(
            queried_team=0,
            victory=True,
            items=(
                MatchItem(item_id=1001, name="Grit", slot_type="vitality", icon_png=shop_png),
                MatchItem(item_id=1002, name="Tankbuster", slot_type="spirit", icon_png=None),
            ),
        )
        png, drawn = _capture_drawn_texts(data)
        self.assertIn("T", [text for _, text, _ in drawn])

        ix = matchcard_mod._CONTENT_X0
        iy = matchcard_mod._ITEMS_Y
        size = matchcard_mod._ITEM_SIZE
        panel_rgb = ImageColor.getrgb(card_mod.COLOR_PANEL)
        with Image.open(io.BytesIO(png)) as img:
            # Center of the 44x44 tile reflects the centre-cropped green artwork.
            self.assertEqual(img.getpixel((ix + size // 2, iy + size // 2)), center_rgb)
            # Inner margin reflects the opaque shop art background.
            self.assertEqual(img.getpixel((ix + 6, iy + size // 2)), bg_rgb)
            # Outer corner of the 44x44 box is masked off to the panel background (rounded square).
            self.assertEqual(img.getpixel((ix, iy)), panel_rgb)

    def test_missing_or_corrupt_icons_draw_placeholders_without_raising(self) -> None:
        missing = MatchCardData(
            victory=True,
            queried_team=0,
            queried_player_name="Pyro",
            avatar_png=None,
            players=(
                MatchPlayer(
                    account_id=1,
                    team=0,
                    hero_name="Infernus",
                    player_name="Pyro",
                    net_worth=30_000,
                    is_queried=True,
                    icon_png=None,
                ),
            ),
            items=(
                MatchItem(item_id=1, name="Mystic Burst", slot_type="spirit", icon_png=None),
            ),
        )
        corrupt = MatchCardData(
            victory=True,
            queried_team=0,
            queried_player_name="Pyro",
            avatar_png=b"not-a-valid-avatar",
            players=(
                MatchPlayer(
                    account_id=1,
                    team=0,
                    hero_name="Infernus",
                    player_name="Pyro",
                    net_worth=30_000,
                    is_queried=True,
                    icon_png=b"not-a-valid-png",
                ),
            ),
            items=(
                MatchItem(item_id=1, name="Mystic Burst", slot_type="spirit", icon_png=b"bad-bytes"),
            ),
        )
        png_missing, drawn_missing = _capture_drawn_texts(missing)
        png_corrupt = render_match_card(corrupt)
        self.assertEqual(png_missing, png_corrupt)
        texts = [text for _, text, _ in drawn_missing]
        self.assertIn("P", texts)  # Avatar initial
        self.assertIn("I", texts)  # Hero initial
        self.assertIn("M", texts)  # Item initial

    def test_patron_headings_and_icons_match_team_0_and_team_1(self) -> None:
        amber_rgb = (215, 165, 55)
        sapphire_rgb = (75, 175, 225)
        team0_icon = _make_sample_png((64, 64), (*amber_rgb, 255))
        team1_icon = _make_sample_png((64, 64), (*sapphire_rgb, 255))

        # Queried player on team 1 -> Archmother is on top, Hidden King below.
        # Soul lead lines stay coloured by team index (team 0 = Hidden King amber gold,
        # team 1 = Archmother sapphire blue) regardless of queried_team.
        data = MatchCardData(
            queried_team=1,
            victory=True,
            soul_lead_series=(
                (0, 0, 0),
                (600, 10_000, 40_000),
                (1200, 20_000, 80_000),
            ),
            players=(
                MatchPlayer(
                    account_id=10,
                    team=1,
                    hero_name="Wraith",
                    player_name="QueriedSapphire",
                    net_worth=40_000,
                    is_queried=True,
                ),
                MatchPlayer(
                    account_id=20,
                    team=0,
                    hero_name="Abrams",
                    player_name="AmberOpponent",
                    net_worth=30_000,
                    is_queried=False,
                ),
            ),
            team0_icon_png=team0_icon,
            team1_icon_png=team1_icon,
        )
        drawn_lines: list[tuple[object, object]] = []
        orig_line = ImageDraw.ImageDraw.line

        def _recording_line(self, xy, *args, **kwargs):
            drawn_lines.append((xy, kwargs.get("fill")))
            return orig_line(self, xy, *args, **kwargs)

        with mock.patch.object(ImageDraw.ImageDraw, "line", _recording_line):
            png, drawn = _capture_drawn_texts(data)

        xy_arch = next(xy for xy, text, _ in drawn if text == "ARCHMOTHER \u00b7")
        xy_hk = next(xy for xy, text, _ in drawn if text == "HIDDEN KING \u00b7")
        self.assertLess(xy_arch[1], xy_hk[1])
        self.assertEqual(
            [(text, fill) for xy, text, fill in drawn if xy[1] == xy_arch[1] and text == "VICTORIOUS"],
            [("VICTORIOUS", COLOR_TEAM_ARCHMOTHER)],
        )
        self.assertEqual(
            [(text, fill) for xy, text, fill in drawn if xy[1] == xy_hk[1] and text == "DEFEAT"],
            [("DEFEAT", card_mod.COLOR_NEGATIVE)],
        )

        # Verify chart lines use team0=amber gold and team1=sapphire blue, with team1 higher on y
        # (smaller y coordinate) because team1_souls (80k) > team0_souls (20k).
        hk_plot_lines = [
            pts for pts, fill in drawn_lines if fill == COLOR_TEAM_HIDDEN_KING and len(pts) == 3
        ]
        arch_plot_lines = [
            pts for pts, fill in drawn_lines if fill == COLOR_TEAM_ARCHMOTHER and len(pts) == 3
        ]
        self.assertEqual(len(hk_plot_lines), 1)
        self.assertEqual(len(arch_plot_lines), 1)
        self.assertLess(arch_plot_lines[0][-1][1], hk_plot_lines[0][-1][1])

        icon_cx = matchcard_mod._CONTENT_X0 + matchcard_mod._PATRON_ICON_SIZE // 2
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.getpixel((icon_cx, matchcard_mod._YOUR_TEAM_HEADING_Y + 8)), sapphire_rgb)
            self.assertEqual(img.getpixel((icon_cx, matchcard_mod._ENEMY_TEAM_HEADING_Y + 8)), amber_rgb)

    def test_missing_or_corrupt_patron_icons_draw_heading_without_icon(self) -> None:
        missing = MatchCardData(
            queried_team=0,
            victory=False,
            players=(
                MatchPlayer(account_id=1, team=0, hero_name="Calico", net_worth=12_345, is_queried=True),
                MatchPlayer(account_id=2, team=1, hero_name="Wraith", net_worth=23_456),
            ),
            team0_icon_png=None,
            team1_icon_png=None,
        )
        corrupt = MatchCardData(
            queried_team=0,
            victory=False,
            players=missing.players,
            team0_icon_png=b"bad-patron-0",
            team1_icon_png=b"bad-patron-1",
        )
        png_missing, drawn_missing = _capture_drawn_texts(missing)
        png_corrupt = render_match_card(corrupt)
        self.assertEqual(png_missing, png_corrupt)

        xy_hk = next(xy for xy, text, _ in drawn_missing if text == "HIDDEN KING \u00b7")
        xy_arch = next(xy for xy, text, _ in drawn_missing if text == "ARCHMOTHER \u00b7")
        self.assertEqual(xy_hk[0], matchcard_mod._CONTENT_X0)
        self.assertEqual(xy_arch[0], matchcard_mod._CONTENT_X0)

    def test_long_player_name_with_mvp_pill_truncates_before_kda_column(self) -> None:
        long_name = "AVeryLongSteamDisplayNameThatWouldOtherwiseOverflowIntoTheKdaColumn"
        data = MatchCardData(
            queried_team=0,
            victory=True,
            players=(
                MatchPlayer(
                    account_id=1,
                    team=0,
                    hero_name="Infernus",
                    player_name=long_name,
                    kills=12,
                    deaths=2,
                    assists=15,
                    net_worth=42_500,
                    level=32,
                    is_queried=True,
                    mvp_rank=1,
                ),
            ),
        )
        png, drawn = _capture_drawn_texts(data)
        mvp_xy, mvp_fill = next(
            (xy, fill) for xy, text, fill in drawn if text == "MVP #1"
        )
        self.assertEqual(mvp_fill, card_mod.COLOR_GOLD)
        self.assertLess(mvp_xy[0], matchcard_mod._NAME_RIGHT_LIMIT)
        # Verify the pill background is rendered at the pill center's left edge
        mvp_bg_rgb = ImageColor.getrgb(COLOR_MVP_BG)
        with Image.open(io.BytesIO(png)) as img:
            self.assertEqual(img.getpixel((int(mvp_xy[0]) - 24, int(mvp_xy[1]))), mvp_bg_rgb)

    def test_module_imports_and_renders_without_discord_aiohttp_or_asyncio(self) -> None:
        repo_root = str(Path(__file__).resolve().parent.parent)
        script = (
            "import sys\n"
            "for name in ('discord', 'aiohttp', 'asyncio'):\n"
            "    sys.modules[name] = None\n"
            "from modules.deadlock.matchcard import MatchCardData, render_match_card\n"
            "png = render_match_card(MatchCardData(match_id=42, victory=True))\n"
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
