"""Tests for the pure Deadlock hero voice helpers."""

from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from modules.deadlock.voice import (
    MAX_REPLAY_CLIP_LEN,
    MAX_VOICE_SEARCH_WORDS,
    VOICE_TRANSCRIPTS_PATH,
    TooManySearchWordsError,
    build_voice_index,
    extract_hero_slugs,
    find_clip,
    hero_slug_from_class_name,
    load_transcript_index,
    normalize_search_text,
    parse_voice_search,
    pick_voice_clip,
    replay_hint,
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
        for forbidden in ("aiohttp", "discord", "http", "httpx", "requests", "socket", "urllib"):
            self.assertNotIn(forbidden, imported)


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


class LoadTranscriptIndexTests(unittest.TestCase):
    def test_loads_valid_gzip_json_and_skips_malformed_entries(self) -> None:
        payload = {
            "Haze": {
                "haze_ally_abrams_killed_in_lane_01": "They took out Abrams!",
                "bad_number": 123,
                "blank_text": "   ",
            },
            "bad_hero": ["not-a-dict"],
            "": {"ignored": "nope"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "transcripts.json.gz"
            with gzip.open(asset, "wt", encoding="utf-8") as handle:
                json.dump(payload, handle)

            loaded = load_transcript_index(asset)

        self.assertEqual(
            loaded,
            {"haze": {"haze_ally_abrams_killed_in_lane_01": "They took out Abrams!"}},
        )

    def test_missing_or_broken_asset_returns_empty_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self.assertEqual(load_transcript_index(tmp_path / "does_not_exist.json.gz"), {})

            not_gzip = tmp_path / "not_gzip.json.gz"
            not_gzip.write_bytes(b"not a gzip stream")
            self.assertEqual(load_transcript_index(not_gzip), {})

            bad_json = tmp_path / "bad_json.json.gz"
            with gzip.open(bad_json, "wt", encoding="utf-8") as handle:
                handle.write("{not valid json")
            self.assertEqual(load_transcript_index(bad_json), {})

            non_dict = tmp_path / "list.json.gz"
            with gzip.open(non_dict, "wt", encoding="utf-8") as handle:
                json.dump(["a", "b"], handle)
            self.assertEqual(load_transcript_index(non_dict), {})

    def test_bundled_transcript_asset_loads_real_haze_line(self) -> None:
        index = load_transcript_index(VOICE_TRANSCRIPTS_PATH)
        self.assertIn("haze", index)
        self.assertEqual(
            index["haze"].get("haze_ally_abrams_killed_in_lane_01"),
            "They took out Abrams!",
        )


class PickVoiceClipTests(unittest.TestCase):
    CLIPS = (
        ("haze_ally_arrives_01", HAZE_ALLY_URL),
        ("haze_effort_dash_01", HAZE_DASH_URL),
        ("haze_ping_missing_02", HAZE_PING_URL),
    )

    def test_case_insensitive_whole_word_picks_randomly_among_matches(self) -> None:
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "EFFORT"),
            ("haze_effort_dash_01", HAZE_DASH_URL, None),
        )

        expected_matches = [
            ("haze_ally_arrives_01", HAZE_ALLY_URL, None),
            ("haze_effort_dash_01", HAZE_DASH_URL, None),
        ]
        self.assertIn(pick_voice_clip(self.CLIPS, "_01"), expected_matches)

        seen_pools: list[list[tuple[str, str, str | None]]] = []

        def _pick_last(seq: list[tuple[str, str, str | None]]) -> tuple[str, str, str | None]:
            seen_pools.append(list(seq))
            return seq[-1]

        with mock.patch("modules.deadlock.voice.random.choice", side_effect=_pick_last):
            picked = pick_voice_clip(self.CLIPS, "_01")

        self.assertEqual(seen_pools, [expected_matches])
        self.assertEqual(picked, expected_matches[-1])

    def test_whole_word_matching_rejects_substrings(self) -> None:
        clips = (
            ("haze_know_01", HAZE_ALLY_URL),
            ("haze_in_lane_02", HAZE_PING_URL),
        )
        transcripts = {
            "haze_know_01": "You know how this ends.",
            "haze_in_lane_02": "Get in position!",
        }
        self.assertIsNone(pick_voice_clip(clips, "no", transcripts))
        self.assertIsNone(pick_voice_clip(clips, "i", transcripts))
        self.assertEqual(
            pick_voice_clip(clips, "know", transcripts),
            ("haze_know_01", HAZE_ALLY_URL, "You know how this ends."),
        )
        self.assertIsNone(pick_voice_clip(self.CLIPS, "eff"))
        self.assertIsNone(pick_voice_clip(self.CLIPS, "arr"))
        self.assertEqual(
            pick_voice_clip(clips, "lane position", transcripts),
            ("haze_in_lane_02", HAZE_PING_URL, "Get in position!"),
        )

    def test_multi_word_search_matches_transcript_text_order_and_case_insensitively(self) -> None:
        transcripts = {
            "haze_ping_missing_02": "They took out Abrams!",
        }
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "ABRAMS took", transcripts),
            ("haze_ping_missing_02", HAZE_PING_URL, "They took out Abrams!"),
        )
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "they abrams", transcripts),
            ("haze_ping_missing_02", HAZE_PING_URL, "They took out Abrams!"),
        )
        self.assertIsNone(pick_voice_clip(self.CLIPS, "abrams lash", transcripts))

    def test_hero_without_transcripts_falls_back_to_clip_name_matching(self) -> None:
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "dash effort", None),
            ("haze_effort_dash_01", HAZE_DASH_URL, None),
        )
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "dash effort", {}),
            ("haze_effort_dash_01", HAZE_DASH_URL, None),
        )

    def test_search_word_limit_accepts_five_and_rejects_more_than_five(self) -> None:
        self.assertEqual(MAX_VOICE_SEARCH_WORDS, 5)
        transcripts = {
            "haze_ping_missing_02": "One two three four five.",
        }
        picked = pick_voice_clip(
            self.CLIPS,
            "five four three two one",
            transcripts,
        )
        self.assertEqual(
            picked,
            ("haze_ping_missing_02", HAZE_PING_URL, "One two three four five."),
        )
        with self.assertRaises(TooManySearchWordsError):
            pick_voice_clip(
                self.CLIPS,
                "five four three two one nonexistent_sixth_word",
                transcripts,
            )
        with self.assertRaises(TooManySearchWordsError):
            parse_voice_search("one two three four five six")

    def test_search_normalises_apostrophes_and_punctuation(self) -> None:
        transcripts = {
            "haze_ally_arrives_01": "I don\u2019t think\u2026",
            "haze_effort_dash_01": "I don't know about that!",
            "haze_ping_missing_02": "Always had a knack for still-life.",
        }
        self.assertEqual(normalize_search_text("I don\u2019t think\u2026"), "i dont think")
        self.assertEqual(normalize_search_text("don't"), "dont")
        self.assertEqual(normalize_search_text("still-life"), "still life")

        # Straight apostrophe in search matches curly-apostrophe line.
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "don't think", transcripts),
            ("haze_ally_arrives_01", HAZE_ALLY_URL, "I don\u2019t think\u2026"),
        )
        # Missing apostrophe in search matches straight-apostrophe line.
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "dont know", transcripts),
            ("haze_effort_dash_01", HAZE_DASH_URL, "I don't know about that!"),
        )
        # Hyphenated word matches both with and without the hyphen.
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "still-life", transcripts),
            ("haze_ping_missing_02", HAZE_PING_URL, "Always had a knack for still-life."),
        )
        self.assertEqual(
            pick_voice_clip(self.CLIPS, "still life", transcripts),
            ("haze_ping_missing_02", HAZE_PING_URL, "Always had a knack for still-life."),
        )
        # Punctuation-only search does not silently match a random clip.
        self.assertIsNone(pick_voice_clip(self.CLIPS, "!!!", transcripts))

    def test_search_matches_clip_name_not_folder_name(self) -> None:
        self.assertIsNone(pick_voice_clip(self.CLIPS, "emote"))

    def test_no_search_returns_clip_from_list_with_transcript_if_present(self) -> None:
        transcripts = {"haze_ally_arrives_01": "Right on time."}
        expected = {
            ("haze_ally_arrives_01", HAZE_ALLY_URL, "Right on time."),
            ("haze_effort_dash_01", HAZE_DASH_URL, None),
            ("haze_ping_missing_02", HAZE_PING_URL, None),
        }
        self.assertIn(pick_voice_clip(self.CLIPS, transcripts=transcripts), expected)
        self.assertIn(pick_voice_clip(self.CLIPS, "", transcripts), expected)
        self.assertIn(pick_voice_clip(self.CLIPS, "   ", transcripts), expected)

    def test_unmatched_search_or_empty_clips_returns_none(self) -> None:
        self.assertIsNone(pick_voice_clip(self.CLIPS, "ult_ready"))
        self.assertIsNone(pick_voice_clip(()))
        self.assertIsNone(pick_voice_clip((), "dash"))


class FindClipTests(unittest.TestCase):
    def test_finds_exact_clip_across_heroes(self) -> None:
        index = {
            "haze": (
                ("haze_ally_arrives_01", HAZE_ALLY_URL),
                ("haze_effort_dash_01", HAZE_DASH_URL),
            ),
            "inferno": (
                ("inferno_kill_01", "https://assets-bucket.deadlock-api.com/inferno_kill_01.mp3"),
            ),
        }
        self.assertEqual(
            find_clip(index, "inferno_kill_01"),
            ("inferno", "inferno_kill_01", "https://assets-bucket.deadlock-api.com/inferno_kill_01.mp3"),
        )
        self.assertEqual(
            find_clip(index, "  HAZE_EFFORT_DASH_01  "),
            ("haze", "haze_effort_dash_01", HAZE_DASH_URL),
        )
        self.assertIsNone(find_clip(index, "effort_dash"))
        self.assertIsNone(find_clip(index, "   "))
        self.assertIsNone(find_clip(index, "missing_clip"))


class VoiceCaptionAndReplayTests(unittest.TestCase):
    def test_formats_single_line_caption_without_text(self) -> None:
        self.assertEqual(
            voice_caption("Haze", "haze_effort_dash_01"),
            "Haze · haze_effort_dash_01",
        )
        self.assertEqual(
            voice_caption("  Grey\nTalon  ", "  gt_dash_01\t"),
            "Grey Talon · gt_dash_01",
        )
        self.assertEqual(
            voice_caption("Haze", "haze_effort_dash_01", "   "),
            "Haze · haze_effort_dash_01",
        )

    def test_formats_single_line_quoted_caption_with_text(self) -> None:
        self.assertEqual(
            voice_caption("Haze", "haze_ally_abrams_killed_in_lane_01", "They took out Abrams!"),
            '"They took out Abrams!" - Haze',
        )
        self.assertEqual(
            voice_caption("Holliday", "astro_kill_01", '"Time Thief,"\n  please.'),
            '"\'Time Thief,\' please." - Holliday',
        )
        self.assertEqual(
            voice_caption("Nurse", "nurse_01", "Your \u201csubjects\u201d failed."),
            '"Your \'subjects\' failed." - Nurse',
        )

    def test_formats_replay_hint(self) -> None:
        self.assertEqual(MAX_REPLAY_CLIP_LEN, 120)
        self.assertEqual(
            replay_hint("haze_effort_dash_01"),
            "Replay: /dl voice clip:`haze_effort_dash_01`",
        )
        self.assertEqual(
            replay_hint("*bold* `ticks`"),
            "Replay: /dl voice clip:`*bold* ticks`",
        )
        long_clip = "a" * 150
        self.assertEqual(
            replay_hint(long_clip),
            f"Replay: /dl voice clip:`{'a' * 120}`",
        )


if __name__ == "__main__":
    unittest.main()
