"""Tests for the /dl voice command and voice catalog loading on Deadlock cog."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import aiohttp
import discord

import modules.deadlock.cog as deadlock_cog
from modules.deadlock.cog import (
    CARD_IMAGE_MAX_BYTES,
    CARD_IMAGE_TIMEOUT_S,
    MESSAGE_CONTENT_LIMIT,
    VOICE_CAPTION_TEXT_LIMIT,
    VOICE_CATALOG_TIMEOUT_S,
    Deadlock,
    DeadlockAPIError,
    DeadlockTimeoutError,
)

HAZE_DASH_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/emote/"
    "haze_effort_dash_01.mp3"
)
HAZE_ALLY_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/"
    "haze_ally_arrives_01.mp3"
)
HAZE_ABRAMS_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/haze/"
    "haze_ally_abrams_killed_in_lane_01.mp3"
)
INFERNUS_LINE_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/sounds/vo/inferno/"
    "inferno_kill_01.mp3"
)

HEROES_FIXTURE = [
    {"id": 1, "name": "Infernus", "class_name": "hero_inferno"},
    {"id": 2, "name": "Haze", "class_name": "hero_haze"},
    {"id": 3, "name": "Abrams", "class_name": "hero_atlas"},
    {"id": 4, "name": "Holliday", "class_name": "hero_astro"},
    {"id": 5, "name": "Warden", "class_name": "hero_warden", "disabled": True},
]

SOUNDS_FIXTURE = {
    "vo": {
        "haze": {
            "haze_ally_arrives_01": HAZE_ALLY_URL,
            "emote": {
                "haze_effort_dash_01": HAZE_DASH_URL,
            },
        },
        "inferno": {
            "inferno_kill_01": INFERNUS_LINE_URL,
        },
        "announcer": {
            "announcer_01": "https://assets-bucket.deadlock-api.com/announcer_01.mp3",
        },
    }
}


class _FakeResponse:
    def __init__(self) -> None:
        self.deferred = False

    async def defer(self, *, thinking: bool = False) -> None:
        self.deferred = True


class _FakeFollowup:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def send(self, content: str | None = None, **kwargs: object) -> None:
        entry: dict[str, object] = dict(kwargs)
        if content is not None:
            entry["content"] = content
        self.calls.append(entry)


class _FakeInteraction:
    def __init__(self) -> None:
        self.response = _FakeResponse()
        self.followup = _FakeFollowup()


class _FakeStreamContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_chunked(self, size: int):
        for chunk in self._chunks:
            yield chunk


class _FakeHttpResp:
    def __init__(
        self,
        status: int,
        chunks: list[bytes] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.content = _FakeStreamContent(chunks or [])
        self.headers = headers or {}

    async def __aenter__(self) -> _FakeHttpResp:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeImageSession:
    closed = False

    def __init__(self, resp: _FakeHttpResp) -> None:
        self.resp = resp
        self.calls: list[tuple[str, bool, object]] = []

    def get(self, url: str, *, timeout=None, allow_redirects: bool = True) -> _FakeHttpResp:
        self.calls.append((url, allow_redirects, timeout))
        return self.resp


def _make_cog(
    *,
    heroes: list[dict[str, object]] | None = None,
    sounds: object = None,
    image_session: object = None,
    transcripts: dict[str, dict[str, str]] | None = None,
) -> tuple[Deadlock, list[tuple[str, str, float]]]:
    cog = Deadlock(bot=mock.MagicMock())
    get_json_calls: list[tuple[str, str, float]] = []

    async def _fake_get_heroes() -> list[dict[str, object]]:
        return list(HEROES_FIXTURE if heroes is None else heroes)

    async def _fake_get_json(
        endpoint_template: str,
        path: str,
        *,
        params=None,
        timeout: float = deadlock_cog.DEFAULT_TIMEOUT_S,
    ):
        get_json_calls.append((endpoint_template, path, timeout))
        return SOUNDS_FIXTURE if sounds is None else sounds

    cog._get_heroes = _fake_get_heroes  # type: ignore[method-assign]
    cog._get_json = _fake_get_json  # type: ignore[method-assign]
    cog._image_session = image_session  # type: ignore[assignment]
    if transcripts is not None:
        cog._voice_transcripts = transcripts
    return cog, get_json_calls


class VoiceCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_posts_mp3_attachment_with_caption_and_allowed_mentions_none(self) -> None:
        mp3_bytes = b"ID3\x03\x00\x00\x00fake-mp3-data"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog, get_json_calls = _make_cog(image_session=image_session)
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "DASH")

        self.assertTrue(interaction.response.deferred)
        self.assertEqual(
            get_json_calls,
            [("/v1/assets/sounds", "/v1/assets/sounds", VOICE_CATALOG_TIMEOUT_S)],
        )
        self.assertEqual(len(image_session.calls), 1)
        self.assertEqual(image_session.calls[0][0], HAZE_DASH_URL)
        self.assertIs(image_session.calls[0][1], False)
        timeout = image_session.calls[0][2]
        self.assertIsInstance(timeout, aiohttp.ClientTimeout)
        self.assertEqual(timeout.total, 4.0)
        self.assertEqual(timeout.total, CARD_IMAGE_TIMEOUT_S)

        self.assertEqual(len(interaction.followup.calls), 1)
        sent = interaction.followup.calls[0]
        self.assertEqual(
            sent["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )
        allowed = sent["allowed_mentions"]
        self.assertIsInstance(allowed, discord.AllowedMentions)
        self.assertEqual(allowed.to_dict(), discord.AllowedMentions.none().to_dict())
        attachment = sent["file"]
        self.assertIsInstance(attachment, discord.File)
        self.assertEqual(attachment.filename, "haze_effort_dash_01.mp3")
        self.assertEqual(attachment.fp.read(), mp3_bytes)

    async def test_maps_hero_display_name_to_class_name_slug(self) -> None:
        mp3_bytes = b"ID3inferno"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog, _ = _make_cog(image_session=image_session)
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Infernus", None)

        self.assertEqual(len(interaction.followup.calls), 1)
        sent = interaction.followup.calls[0]
        self.assertEqual(
            sent["content"],
            "Infernus · inferno\\_kill\\_01\nReplay: /dl voice clip:`inferno_kill_01`",
        )
        self.assertEqual(sent["file"].filename, "inferno_kill_01.mp3")
        self.assertEqual(image_session.calls[0][0], INFERNUS_LINE_URL)

    async def test_unknown_hero_gives_suggestions_without_fetching_catalog(self) -> None:
        cog, get_json_calls = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "H", None)

        self.assertEqual(get_json_calls, [])
        self.assertEqual(len(interaction.followup.calls), 1)
        msg = interaction.followup.calls[0]["content"]
        self.assertIn('Unknown or ambiguous hero "H"', msg)
        self.assertIn("Haze", msg)
        self.assertIn("Holliday", msg)

    async def test_unrecognized_hero_without_suggestions(self) -> None:
        cog, get_json_calls = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "zzzzzz", None)

        self.assertEqual(get_json_calls, [])
        self.assertEqual(
            interaction.followup.calls[0]["content"],
            'Could not find a hero matching "zzzzzz".',
        )

    async def test_hero_without_voice_lines_replies_cleanly(self) -> None:
        cog, _ = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Abrams", None)

        self.assertEqual(
            interaction.followup.calls[0]["content"],
            "No voice lines available for Abrams.",
        )

    async def test_search_with_no_match_replies_cleanly(self) -> None:
        cog, _ = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "nonexistent")

        self.assertEqual(
            interaction.followup.calls[0]["content"],
            'No voice line for Haze matches "nonexistent".',
        )

    async def test_catalog_load_failure_is_not_cached_and_retries_on_next_call(self) -> None:
        mp3_bytes = b"ID3ok"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog = Deadlock(bot=mock.MagicMock())
        cog._image_session = image_session

        async def _fake_get_heroes():
            return list(HEROES_FIXTURE)

        attempts = 0

        async def _flaky_get_json(endpoint_template, path, *, params=None, timeout=15.0):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise DeadlockTimeoutError()
            return SOUNDS_FIXTURE

        cog._get_heroes = _fake_get_heroes  # type: ignore[method-assign]
        cog._get_json = _flaky_get_json  # type: ignore[method-assign]

        first = _FakeInteraction()
        await cog.voice.callback(cog, first, "Haze", "dash")
        self.assertIn("timed out", first.followup.calls[0]["content"])
        self.assertIsNone(cog._voice_index)
        self.assertEqual(attempts, 1)

        second = _FakeInteraction()
        await cog.voice.callback(cog, second, "Haze", "dash")
        self.assertEqual(attempts, 2)
        self.assertEqual(
            second.followup.calls[0]["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )
        self.assertIsNotNone(cog._voice_index)

        third = _FakeInteraction()
        await cog.voice.callback(cog, third, "Haze", "ally")
        self.assertEqual(attempts, 2)
        self.assertEqual(
            third.followup.calls[0]["content"],
            "Haze · haze\\_ally\\_arrives\\_01\nReplay: /dl voice clip:`haze_ally_arrives_01`",
        )

    async def test_empty_voice_index_is_not_cached_and_second_call_refetches(self) -> None:
        mp3_bytes = b"ID3retry"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog = Deadlock(bot=mock.MagicMock())
        cog._image_session = image_session

        async def _fake_get_heroes():
            return list(HEROES_FIXTURE)

        attempts = 0

        async def _empty_then_valid(endpoint_template, path, *, params=None, timeout=15.0):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return {"vo": {}}
            return SOUNDS_FIXTURE

        cog._get_heroes = _fake_get_heroes  # type: ignore[method-assign]
        cog._get_json = _empty_then_valid  # type: ignore[method-assign]

        first = _FakeInteraction()
        await cog.voice.callback(cog, first, "Haze", "dash")
        self.assertEqual(attempts, 1)
        self.assertIsNone(cog._voice_index)
        self.assertIn("empty or invalid", first.followup.calls[0]["content"])

        second = _FakeInteraction()
        await cog.voice.callback(cog, second, "Haze", "dash")
        self.assertEqual(attempts, 2)
        self.assertIsNotNone(cog._voice_index)
        self.assertEqual(
            second.followup.calls[0]["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )

    async def test_heroes_without_class_name_raises_retryable_and_is_not_cached(self) -> None:
        cog, _ = _make_cog(heroes=[{"id": 1, "name": "Haze"}])
        with self.assertRaises(DeadlockAPIError) as ctx:
            await cog._get_voice_index()
        self.assertTrue(ctx.exception.retryable)
        self.assertIsNone(cog._voice_index)

    async def test_concurrent_first_calls_fetch_catalog_once(self) -> None:
        mp3_bytes = b"ID3race"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog = Deadlock(bot=mock.MagicMock())
        cog._image_session = image_session

        async def _fake_get_heroes():
            return list(HEROES_FIXTURE)

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        fetch_count = 0

        async def _slow_get_json(endpoint_template, path, *, params=None, timeout=15.0):
            nonlocal fetch_count
            fetch_count += 1
            fetch_started.set()
            await release_fetch.wait()
            return SOUNDS_FIXTURE

        cog._get_heroes = _fake_get_heroes  # type: ignore[method-assign]
        cog._get_json = _slow_get_json  # type: ignore[method-assign]

        i1 = _FakeInteraction()
        i2 = _FakeInteraction()

        t1 = asyncio.create_task(cog.voice.callback(cog, i1, "Haze", "dash"))
        await fetch_started.wait()
        t2 = asyncio.create_task(cog.voice.callback(cog, i2, "Infernus", None))
        await asyncio.sleep(0)
        release_fetch.set()
        await asyncio.gather(t1, t2)

        self.assertEqual(fetch_count, 1)
        self.assertEqual(
            i1.followup.calls[0]["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )
        self.assertEqual(
            i2.followup.calls[0]["content"],
            "Infernus · inferno\\_kill\\_01\nReplay: /dl voice clip:`inferno_kill_01`",
        )

    async def test_concurrent_first_calls_share_failed_fetch_then_next_call_retries(self) -> None:
        mp3_bytes = b"ID3recover"
        image_session = _FakeImageSession(_FakeHttpResp(200, [mp3_bytes]))
        cog = Deadlock(bot=mock.MagicMock())
        cog._image_session = image_session

        async def _fake_get_heroes():
            return list(HEROES_FIXTURE)

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        fetch_count = 0

        async def _failing_then_ok(endpoint_template, path, *, params=None, timeout=15.0):
            nonlocal fetch_count
            fetch_count += 1
            if fetch_count == 1:
                fetch_started.set()
                await release_fetch.wait()
                raise DeadlockTimeoutError()
            return SOUNDS_FIXTURE

        cog._get_heroes = _fake_get_heroes  # type: ignore[method-assign]
        cog._get_json = _failing_then_ok  # type: ignore[method-assign]

        i1 = _FakeInteraction()
        i2 = _FakeInteraction()

        t1 = asyncio.create_task(cog.voice.callback(cog, i1, "Haze", "dash"))
        await fetch_started.wait()
        t2 = asyncio.create_task(cog.voice.callback(cog, i2, "Infernus", None))
        await asyncio.sleep(0)
        release_fetch.set()
        await asyncio.gather(t1, t2)

        self.assertEqual(fetch_count, 1)
        self.assertIsNone(cog._voice_index)
        self.assertIn("timed out", i1.followup.calls[0]["content"])
        self.assertIn("timed out", i2.followup.calls[0]["content"])

        i3 = _FakeInteraction()
        await cog.voice.callback(cog, i3, "Haze", "dash")
        self.assertEqual(fetch_count, 2)
        self.assertIsNotNone(cog._voice_index)
        self.assertEqual(
            i3.followup.calls[0]["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )

    async def test_caption_escapes_markdown_asterisks_and_bracket_links(self) -> None:
        clip = "*bold* [click](https://evil.example)"
        sounds = {"vo": {"haze": {clip: HAZE_DASH_URL}}}
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3md"]))
        cog, _ = _make_cog(sounds=sounds, image_session=image_session)
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "bold")

        content = interaction.followup.calls[0]["content"]
        caption_line, replay_line = content.splitlines()
        self.assertEqual(
            caption_line,
            "Haze · \\*bold\\* \\[click](https://evil.example)",
        )
        self.assertNotIn("*bold*", caption_line)
        self.assertNotIn("[click](https://evil.example)", caption_line.replace("\\[", ""))
        self.assertEqual(
            replay_line,
            "Replay: /dl voice clip:`*bold* [click](https://evil.example)`",
        )

    async def test_caption_caps_very_long_clip_name_within_discord_limit(self) -> None:
        long_clip = ("haze*" * 700) + "_end"
        sounds = {"vo": {"haze": {long_clip: HAZE_DASH_URL}}}
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3long"]))
        cog, _ = _make_cog(sounds=sounds, image_session=image_session)
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "haze")

        content = interaction.followup.calls[0]["content"]
        self.assertLessEqual(len(content), MESSAGE_CONTENT_LIMIT)
        caption_line, replay_line = content.splitlines()
        self.assertTrue(caption_line.startswith("Haze · "))
        self.assertTrue(caption_line.endswith("..."))
        self.assertEqual(replay_line, f"Replay: /dl voice clip:`{long_clip[:120]}`")

    async def test_attachment_filename_cleans_disallowed_characters(self) -> None:
        dirty_clip = "../emote/haze kill: 01?!"
        sounds = {"vo": {"haze": {dirty_clip: HAZE_DASH_URL}}}
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3clean"]))
        cog, _ = _make_cog(sounds=sounds, image_session=image_session)
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "kill")

        attachment = interaction.followup.calls[0]["file"]
        self.assertIsInstance(attachment, discord.File)
        self.assertTrue(attachment.filename.endswith(".mp3"))
        self.assertRegex(attachment.filename, r"^[A-Za-z0-9._-]+\.mp3$")
        self.assertEqual(attachment.filename, "emote_haze_kill_01.mp3")

    async def test_counter_and_voice_share_unknown_and_ambiguous_hero_replies(self) -> None:
        cog, _ = _make_cog()
        voice_ambig = _FakeInteraction()
        counter_ambig = _FakeInteraction()
        await cog.voice.callback(cog, voice_ambig, "H", None)
        await cog.counter.callback(cog, counter_ambig, "H")
        self.assertEqual(
            voice_ambig.followup.calls[0]["content"],
            counter_ambig.followup.calls[0]["content"],
        )

        voice_missing = _FakeInteraction()
        counter_missing = _FakeInteraction()
        await cog.voice.callback(cog, voice_missing, "zzzzzz", None)
        await cog.counter.callback(cog, counter_missing, "zzzzzz")
        self.assertEqual(
            voice_missing.followup.calls[0]["content"],
            counter_missing.followup.calls[0]["content"],
        )

    async def test_voice_index_excludes_http_and_other_host_entries(self) -> None:
        mixed_sounds = {
            "vo": {
                "haze": {
                    "haze_effort_dash_01": HAZE_DASH_URL,
                    "haze_plain_http": "http://assets-bucket.deadlock-api.com/haze_plain_http.mp3",
                    "haze_other_host": "https://evil.example/haze_other_host.mp3",
                },
                "abrams": {
                    "abrams_other_host": "https://evil.example/abrams.mp3",
                },
            }
        }
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3nope"]))
        keyed_session = mock.MagicMock()
        keyed_session.closed = False
        cog, _ = _make_cog(sounds=mixed_sounds, image_session=image_session)
        cog.session = keyed_session

        index = await cog._get_voice_index()
        self.assertEqual(index, {"haze": (("haze_effort_dash_01", HAZE_DASH_URL),)})

        http_interaction = _FakeInteraction()
        await cog.voice.callback(cog, http_interaction, "Haze", "plain_http")
        self.assertEqual(
            http_interaction.followup.calls[0]["content"],
            'No voice line for Haze matches "plain\\_http".',
        )

        other_host_interaction = _FakeInteraction()
        await cog.voice.callback(cog, other_host_interaction, "Haze", "other_host")
        self.assertEqual(
            other_host_interaction.followup.calls[0]["content"],
            'No voice line for Haze matches "other\\_host".',
        )
        self.assertEqual(image_session.calls, [])
        keyed_session.get.assert_not_called()

    async def test_clip_fetch_uses_image_session_and_refuses_disallowed_host(self) -> None:
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3nope"]))
        keyed_session = mock.MagicMock()
        keyed_session.closed = False
        cog, _ = _make_cog(image_session=image_session)
        cog._voice_index = {
            "haze": (("haze_evil", "https://evil.example/haze_evil.mp3"),),
        }
        cog.session = keyed_session
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "evil")

        self.assertEqual(image_session.calls, [])
        keyed_session.get.assert_not_called()
        self.assertEqual(
            interaction.followup.calls[0]["content"],
            "Could not fetch that voice line. Try again shortly.",
        )

    async def test_clip_fetch_rejects_oversized_content_length_with_4s_timeout(self) -> None:
        self.assertEqual(CARD_IMAGE_TIMEOUT_S, 4.0)
        self.assertEqual(CARD_IMAGE_MAX_BYTES, 2 * 1024 * 1024)

        oversized_headers = {"Content-Length": str(CARD_IMAGE_MAX_BYTES + 1)}
        direct_session = _FakeImageSession(
            _FakeHttpResp(200, [b"ID3small"], headers=oversized_headers)
        )
        cog, _ = _make_cog(image_session=direct_session)

        result = await cog._fetch_image_bytes(
            HAZE_DASH_URL,
            allowed_hosts=deadlock_cog._RANK_IMAGE_HOSTS,
        )
        self.assertIsNone(result)
        self.assertEqual(len(direct_session.calls), 1)
        self.assertEqual(direct_session.calls[0][0], HAZE_DASH_URL)
        self.assertIs(direct_session.calls[0][1], False)
        self.assertIsInstance(direct_session.calls[0][2], aiohttp.ClientTimeout)
        self.assertEqual(direct_session.calls[0][2].total, 4.0)

        cmd_session = _FakeImageSession(
            _FakeHttpResp(200, [b"ID3small"], headers=oversized_headers)
        )
        cog._image_session = cmd_session
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "dash")

        self.assertEqual(len(cmd_session.calls), 1)
        self.assertIsInstance(cmd_session.calls[0][2], aiohttp.ClientTimeout)
        self.assertEqual(cmd_session.calls[0][2].total, 4.0)
        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertNotIn("file", interaction.followup.calls[0])
        self.assertEqual(
            interaction.followup.calls[0]["content"],
            "Could not fetch that voice line. Try again shortly.",
        )

    async def test_clip_fetch_rejects_over_cap_stream_with_4s_timeout(self) -> None:
        half_cap = CARD_IMAGE_MAX_BYTES // 2
        over_cap_chunks = [b"a" * half_cap, b"b" * half_cap, b"c"]

        direct_session = _FakeImageSession(_FakeHttpResp(200, over_cap_chunks))
        cog, _ = _make_cog(image_session=direct_session)

        result = await cog._fetch_image_bytes(
            HAZE_DASH_URL,
            allowed_hosts=deadlock_cog._RANK_IMAGE_HOSTS,
        )
        self.assertIsNone(result)
        self.assertEqual(len(direct_session.calls), 1)
        self.assertEqual(direct_session.calls[0][0], HAZE_DASH_URL)
        self.assertIs(direct_session.calls[0][1], False)
        self.assertIsInstance(direct_session.calls[0][2], aiohttp.ClientTimeout)
        self.assertEqual(direct_session.calls[0][2].total, 4.0)

        cmd_session = _FakeImageSession(_FakeHttpResp(200, over_cap_chunks))
        cog._image_session = cmd_session
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "dash")

        self.assertEqual(len(cmd_session.calls), 1)
        self.assertEqual(cmd_session.calls[0][0], HAZE_DASH_URL)
        self.assertIs(cmd_session.calls[0][1], False)
        self.assertIsInstance(cmd_session.calls[0][2], aiohttp.ClientTimeout)
        self.assertEqual(cmd_session.calls[0][2].total, 4.0)
        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertNotIn("file", interaction.followup.calls[0])
        self.assertEqual(
            interaction.followup.calls[0]["content"],
            "Could not fetch that voice line. Try again shortly.",
        )

    async def test_clip_fetch_refuses_redirect_and_never_uses_keyed_session(self) -> None:
        redirect_session = _FakeImageSession(
            _FakeHttpResp(302, [], headers={"Location": "https://evil.example/redirect.mp3"})
        )
        keyed_session = mock.MagicMock()
        keyed_session.closed = False
        cog, _ = _make_cog(image_session=redirect_session)
        cog.session = keyed_session
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "dash")

        self.assertEqual(len(redirect_session.calls), 1)
        self.assertEqual(redirect_session.calls[0][0], HAZE_DASH_URL)
        self.assertIs(redirect_session.calls[0][1], False)
        keyed_session.get.assert_not_called()
        self.assertEqual(
            interaction.followup.calls[0]["content"],
            "Could not fetch that voice line. Try again shortly.",
        )

    async def test_invalid_sounds_payload_raises_and_is_not_cached(self) -> None:
        cog, _ = _make_cog(sounds={"unexpected": []})
        with self.assertRaises(DeadlockAPIError):
            await cog._get_voice_index()
        self.assertIsNone(cog._voice_index)

    def test_dl_group_exposes_voice_command_and_existing_commands(self) -> None:
        names = {cmd.name for cmd in Deadlock.dl.commands}
        self.assertTrue({"profile", "counter", "patch", "voice"}.issubset(names))
        voice_cmd = Deadlock.dl.get_command("voice")
        self.assertIsNotNone(voice_cmd)
        param_names = [p.name for p in voice_cmd.parameters]
        self.assertEqual(param_names, ["hero", "search", "clip"])
        clip_param = next(p for p in voice_cmd.parameters if p.name == "clip")
        self.assertEqual(clip_param.max_value, 128)
        self.assertIn("128", clip_param.description)

    async def test_no_arguments_replies_with_usage_line(self) -> None:
        cog, get_json_calls = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction)

        self.assertEqual(get_json_calls, [])
        self.assertIsNone(cog._voice_transcripts)
        msg = interaction.followup.calls[0]["content"]
        self.assertIn("/dl voice <hero>", msg)
        self.assertIn("/dl voice <hero> <words>", msg)
        self.assertIn("/dl voice clip:<name>", msg)

    async def test_search_without_hero_or_clip_prompts_for_hero(self) -> None:
        cog, get_json_calls = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, None, "took abrams", None)

        self.assertEqual(get_json_calls, [])
        msg = interaction.followup.calls[0]["content"]
        self.assertIn("/dl voice <hero> <words>", msg)
        self.assertIn("/dl voice clip:<name>", msg)

    async def test_multi_word_transcript_search_and_quoted_caption_with_replay_line(self) -> None:
        sounds = {
            "vo": {
                "haze": {
                    "haze_effort_dash_01": HAZE_DASH_URL,
                    "haze_ally_abrams_killed_in_lane_01": HAZE_ABRAMS_URL,
                }
            }
        }
        transcripts = {
            "haze": {
                "haze_ally_abrams_killed_in_lane_01": "They took out Abrams!",
            }
        }
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3abrams"]))
        cog, _ = _make_cog(
            sounds=sounds,
            image_session=image_session,
            transcripts=transcripts,
        )
        interaction = _FakeInteraction()

        # Words from transcript text only ("took" is not in clip name), reversed and mixed case.
        await cog.voice.callback(cog, interaction, "Haze", "ABRAMS took", None)

        self.assertEqual(image_session.calls[0][0], HAZE_ABRAMS_URL)
        sent = interaction.followup.calls[0]
        self.assertEqual(
            sent["content"],
            '"They took out Abrams!" - Haze\n'
            "Replay: /dl voice clip:`haze_ally_abrams_killed_in_lane_01`",
        )
        self.assertEqual(sent["file"].filename, "haze_ally_abrams_killed_in_lane_01.mp3")

    async def test_hero_without_transcript_entries_falls_back_to_clip_name_search(self) -> None:
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3fallback"]))
        cog, _ = _make_cog(image_session=image_session, transcripts={"haze": {}})
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Infernus", "kill 01", None)

        sent = interaction.followup.calls[0]
        self.assertEqual(
            sent["content"],
            "Infernus · inferno\\_kill\\_01\nReplay: /dl voice clip:`inferno_kill_01`",
        )
        self.assertEqual(image_session.calls[0][0], INFERNUS_LINE_URL)

    async def test_clip_option_replays_exact_clip_without_hero_and_ignores_hero_and_search(
        self,
    ) -> None:
        sounds = {
            "vo": {
                "haze": {
                    "haze_ally_abrams_killed_in_lane_01": HAZE_ABRAMS_URL,
                },
                "inferno": {
                    "inferno_kill_01": INFERNUS_LINE_URL,
                },
            }
        }
        transcripts = {
            "haze": {
                "haze_ally_abrams_killed_in_lane_01": "They took out Abrams!",
            }
        }
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3replay"]))
        cog, _ = _make_cog(
            sounds=sounds,
            image_session=image_session,
            transcripts=transcripts,
        )

        # Replay clip with transcript text, no hero provided.
        first = _FakeInteraction()
        await cog.voice.callback(
            cog, first, None, None, "haze_ally_abrams_killed_in_lane_01"
        )
        self.assertEqual(image_session.calls[0][0], HAZE_ABRAMS_URL)
        self.assertEqual(
            first.followup.calls[0]["content"],
            '"They took out Abrams!" - Haze\n'
            "Replay: /dl voice clip:`haze_ally_abrams_killed_in_lane_01`",
        )

        # Replay clip without transcript text, even with invalid hero and unrelated search.
        second = _FakeInteraction()
        await cog.voice.callback(
            cog, second, "zzzzzz", "unrelated words", "inferno_kill_01"
        )
        self.assertEqual(image_session.calls[1][0], INFERNUS_LINE_URL)
        self.assertEqual(
            second.followup.calls[0]["content"],
            "Infernus · inferno\\_kill\\_01\nReplay: /dl voice clip:`inferno_kill_01`",
        )

    async def test_unknown_clip_option_replies_with_sanitized_message(self) -> None:
        cog, _ = _make_cog(transcripts={})
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, None, None, "*bad_clip* @everyone")

        self.assertEqual(
            interaction.followup.calls[0]["content"],
            'No voice line named "\\*bad\\_clip\\* @\u200beveryone".',
        )

    async def test_transcript_index_loads_lazily_and_handles_missing_asset_cleanly(self) -> None:
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3lazy"]))
        cog, _ = _make_cog(image_session=image_session)
        self.assertIsNone(cog._voice_transcripts)

        with tempfile.TemporaryDirectory() as tmp:
            missing_asset = Path(tmp) / "missing.json.gz"
            with mock.patch.object(deadlock_cog, "VOICE_TRANSCRIPTS_PATH", missing_asset):
                with mock.patch.object(
                    deadlock_cog,
                    "load_transcript_index",
                    wraps=deadlock_cog.load_transcript_index,
                ) as spy_loader:
                    first = _FakeInteraction()
                    await cog.voice.callback(cog, first, "Haze", "dash", None)
                    second = _FakeInteraction()
                    await cog.voice.callback(cog, second, "Haze", "ally", None)

        self.assertEqual(spy_loader.call_count, 1)
        self.assertEqual(cog._voice_transcripts, {})
        self.assertEqual(
            first.followup.calls[0]["content"],
            "Haze · haze\\_effort\\_dash\\_01\nReplay: /dl voice clip:`haze_effort_dash_01`",
        )
        self.assertEqual(
            second.followup.calls[0]["content"],
            "Haze · haze\\_ally\\_arrives\\_01\nReplay: /dl voice clip:`haze_ally_arrives_01`",
        )

    async def test_transcript_caption_escapes_markdown_and_mentions(self) -> None:
        sounds = {"vo": {"haze": {"haze_ally_abrams_killed_in_lane_01": HAZE_ABRAMS_URL}}}
        transcripts = {
            "haze": {
                "haze_ally_abrams_killed_in_lane_01": '*Watch out* "Abrams" @everyone!',
            }
        }
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3safe"]))
        cog, _ = _make_cog(
            sounds=sounds,
            image_session=image_session,
            transcripts=transcripts,
        )
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "watch abrams", None)

        content = interaction.followup.calls[0]["content"]
        self.assertEqual(
            content,
            '"\\*Watch out\\* \'Abrams\' @\u200beveryone!" - Haze\n'
            "Replay: /dl voice clip:`haze_ally_abrams_killed_in_lane_01`",
        )

    async def test_search_rejects_more_than_five_words_without_fetching_catalog(self) -> None:
        cog, get_json_calls = _make_cog()
        interaction = _FakeInteraction()

        await cog.voice.callback(
            cog, interaction, "Haze", "one two three four five @everyone", None
        )

        self.assertEqual(get_json_calls, [])
        self.assertEqual(len(interaction.followup.calls), 1)
        sent = interaction.followup.calls[0]
        self.assertEqual(sent["content"], "Search is limited to 5 words.")
        self.assertNotIn("file", sent)
        allowed = sent["allowed_mentions"]
        self.assertIsInstance(allowed, discord.AllowedMentions)
        self.assertEqual(allowed.to_dict(), discord.AllowedMentions.none().to_dict())

    async def test_long_transcript_text_is_capped_within_limit_and_keeps_replay_line(self) -> None:
        long_text = ("*long* " * 160) + "tail"
        self.assertGreater(len(long_text), VOICE_CAPTION_TEXT_LIMIT)
        sounds = {"vo": {"haze": {"haze_ally_abrams_killed_in_lane_01": HAZE_ABRAMS_URL}}}
        transcripts = {
            "haze": {
                "haze_ally_abrams_killed_in_lane_01": long_text,
            }
        }
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3longtext"]))
        cog, _ = _make_cog(
            sounds=sounds,
            image_session=image_session,
            transcripts=transcripts,
        )
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, "Haze", "long", None)

        content = interaction.followup.calls[0]["content"]
        self.assertLessEqual(len(content), MESSAGE_CONTENT_LIMIT)
        caption_line, replay_line = content.splitlines()
        self.assertTrue(caption_line.startswith('"'))
        self.assertTrue(caption_line.endswith('..." - Haze'))
        self.assertEqual(
            replay_line,
            "Replay: /dl voice clip:`haze_ally_abrams_killed_in_lane_01`",
        )

    async def test_clip_option_replays_96_char_clip_name(self) -> None:
        clip_96 = "gigawatt_match_start_gigawatt_inferno_convo02_05" * 2
        self.assertEqual(len(clip_96), 96)
        sounds = {"vo": {"haze": {clip_96: HAZE_DASH_URL}}}
        image_session = _FakeImageSession(_FakeHttpResp(200, [b"ID3clip96"]))
        cog, _ = _make_cog(sounds=sounds, image_session=image_session, transcripts={})
        interaction = _FakeInteraction()

        await cog.voice.callback(cog, interaction, None, None, clip_96)

        content = interaction.followup.calls[0]["content"]
        self.assertIn(f"Replay: /dl voice clip:`{clip_96}`", content)


if __name__ == "__main__":
    unittest.main()
