"""Tests for the pure Deadlock hero voice helpers."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest
from unittest import mock

from modules.deadlock.voice import (
    build_voice_index,
    extract_hero_slugs,
    hero_slug_from_class_name,
    pick_voice_clip,
    voice_caption,
)

VOICE_MODULE_PATH = Path(__file__).resolve().parents[1] / "modules" / "deadlock" / "voice.py"

HAZE_DASH_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/emote/"
    "haze_effort_dash_01.mp3"
)
HAZE_ALLY_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/"
    "haze_ally_arrives_01.mp3"
)
HAZE_PING_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/"
    "haze_ping_missing_02.mp3"
)
ANNOUNCER_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/announcer/"
    "announcer_kill_01.mp3"
)


class VoiceModulePurityTests(unittest.TestCase):
    def test_no_aiohttp_or_discord_imports(self) -> None:
        tree = ast.parse(VOICE_MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("aiohttp", imported)
        self.assertNotIn("discord", imported)


class HeroSlugTests(unittest.TestCase):
    def test_strips_hero_prefix(self) -> None:
        self.assertEqual(hero_slug_from_class_name("hero_astro"), "astro")
        self.assertEqual(hero_slug_from_class_name("hero_inferno"), "inferno")
        self.assertEqual(hero_slug_from_class_name("HERO_Haze"), "haze")

    def test_rejects_empty_or_non_string(self) -> None:
        for bad in (None, 123, "", "   ", "hero_"):
            self.assertIsNone(hero_slug_from_class_name(bad))

    def test_extract_hero_slugs_from_heroes_list(self) -> None:
        heroes = [
            {"id": 1, "name": "Haze", "class_name": "hero_haze"},
            {"id": 2, "name": "Holliday", "class_name": "hero_astro"},
            {"id": 3, "name": "Broken", "class_name": None},
            "not-a-dict",
        ]
        self.assertEqual(extract_hero_slugs(heroes), frozenset({"haze", "astro"}))


class BuildVoiceIndexTests(unittest.TestCase):
    def test_flattens_subfolders_sorts_and_filters_non_heroes_and_non_urls(self) -> None:
        sounds = {
            "vo": {
                "haze": {
                    "haze_ping_missing_02": HAZE_PING_URL,
                    "haze_ally_arrives_01": HAZE_ALLY_URL,
                    "emote": {
                        "haze_effort_dash_01": HAZE_DASH_URL,
                        "bad_count": 42,
                        "bad_null": None,
                    },
                    "bad_list": [HAZE_ALLY_URL],
                    "bad_text": "not-a-url",
                },
                "announcer": {
                    "announcer_kill_01": ANNOUNCER_URL,
                },
                "shopkeeper": {
                    "shop_open_01": "https://assets-bucket.deadlock-api.com/shop_open_01.mp3",
                },
                "spirit_jar": {
                    "jar_01": "https://assets-bucket.deadlock-api.com/jar_01.mp3",
                },
                "abrams": {
                    "invalid_only": 999,
                },
            },
            "music": {
                "theme": "https://assets-bucket.deadlock-api.com/theme.mp3",
            },
        }

        index = build_voice_index(sounds, {"haze", "abrams"})

        self.assertEqual(set(index.keys()), {"haze"})
        self.assertEqual(
            index["haze"],
            (
                ("haze_ally_arrives_01", HAZE_ALLY_URL),
                ("haze_effort_dash_01", HAZE_DASH_URL),
                ("haze_ping_missing_02", HAZE_PING_URL),
            ),
        )
        self.assertNotIn("announcer", index)
        self.assertNotIn("shopkeeper", index)
        self.assertNotIn("spirit_jar", index)
        self.assertNotIn("abrams", index)

    def test_default_validator_excludes_plain_http_urls(self) -> None:
        sounds = {
            "vo": {
                "haze": {
                    "haze_https": HAZE_DASH_URL,
                    "haze_http": "http://assets-bucket.deadlock-api.com/haze_http.mp3",
                },
                "abrams": {
                    "abrams_http_only": "http://assets-bucket.deadlock-api.com/abrams.mp3",
                },
            }
        }

        index = build_voice_index(sounds, {"haze", "abrams"})

        self.assertEqual(index, {"haze": (("haze_https", HAZE_DASH_URL),)})

    def test_custom_url_validator_excludes_http_and_other_host_entries(self) -> None:
        sounds = {
            "vo": {
                "haze": {
                    "haze_allowed": HAZE_DASH_URL,
                    "haze_http": "http://assets-bucket.deadlock-api.com/haze_http.mp3",
                    "haze_other_host": "https://other.example/haze_other.mp3",
                },
                "abrams": {
                    "abrams_other_host": "https://other.example/abrams.mp3",
                },
            }
        }

        allowed_prefix = "https://assets-bucket.deadlock-api.com/"
        index = build_voice_index(
            sounds,
            {"haze", "abrams"},
            url_validator=lambda url: url.startswith(allowed_prefix),
        )

        self.assertEqual(index, {"haze": (("haze_allowed", HAZE_DASH_URL),)})

    def test_invalid_root_returns_empty(self) -> None:
        self.assertEqual(build_voice_index(None, {"haze"}), {})
        self.assertEqual(build_voice_index([], {"haze"}), {})
        self.assertEqual(build_voice_index({"vo": []}, {"haze"}), {})
        self.assertEqual(build_voice_index({"vo": {"haze": {}}}, set()), {})


class PickVoiceClipTests(unittest.TestCase):
    CLIPS = (
        ("haze_ally_arrives_01", HAZE_ALLY_URL),
        ("haze_effort_dash_01", HAZE_DASH_URL),
        ("haze_ping_missing_02", HAZE_PING_URL),
    )

    def test_case_insensitive_substring_picks_randomly_among_matches(self) -> None:
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "EFFORT"),
            ("haze_effort_dash_01", HAZE_DASH_URL),
        )

        expected_matches = [
            ("haze_ally_arrives_01", HAZE_ALLY_URL),
            ("haze_effort_dash_01", HAZE_DASH_URL),
        ]
        self.assertIn(pick_voice_clip(self.CLIPS, "_01"), expected_matches)

        seen_pools: list[list[tuple[str, str]]] = []

        def _pick_last(seq: list[tuple[str, str]]) -> tuple[str, str]:
            seen_pools.append(list(seq))
            return seq[-1]

        with mock.patch("modules.deadlock.voice.random.choice", side_effect=_pick_last):
            picked = pick_voice_clip(self.CLIPS, "_01")

        self.assertEqual(seen_pools, [expected_matches])
        self.assertEqual(picked, expected_matches[-1])

    def test_search_matches_clip_name_not_folder_name(self) -> None:
        self.assertIsNone(pick_voice_clip(self.CLIPS, "emote"))

    def test_no_search_returns_clip_from_list(self) -> None:
        self.assertIn(pick_voice_clip(self.CLIPS), self.CLIPS)
        self.assertIn(pick_voice_clip(self.CLIPS, ""), self.CLIPS)
        self.assertIn(pick_voice_clip(self.CLIPS, "   "), self.CLIPS)

    def test_unmatched_search_or_empty_clips_returns_none(self) -> None:
        self.assertIsNone(pick_voice_clip(self.CLIPS, "ult_ready"))
        self.assertIsNone(pick_voice_clip(()))
        self.assertIsNone(pick_voice_clip((), "dash"))


class VoiceCaptionTests(unittest.TestCase):
    def test_formats_single_line_caption(self) -> None:
        self.assertEqual(
            voice_caption("Haze", "haze_effort_dash_01"),
            "Haze · haze_effort_dash_01",
        )
        self.assertEqual(
            voice_caption("  Grey\nTalon  ", "  gt_dash_01\t"),
            "Grey Talon · gt_dash_01",
        )


if __name__ == "__main__":
    unittest.main()
