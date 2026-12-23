"""Tests for the Deadlock profile embed, helpers, caching, and error paths."""

from __future__ import annotations

import asyncio
import os
import types
import unittest
from unittest import mock

import aiohttp
from aiohttp.client_reqrep import ConnectionKey
import discord

import modules.deadlock.cog as deadlock_cog
from modules.deadlock.cog import (
    CACHE_TTL_PROFILE_CARD_S,
    CACHE_TTL_RANK_DISTRIBUTION_S,
    CACHE_TTL_RANKED_SEASONS_S,
    CARD_IMAGE_MAX_BYTES,
    CARD_IMAGE_TIMEOUT_S,
    EMBED_FIELD_NAME_LIMIT,
    EMBED_FIELD_VALUE_LIMIT,
    EMBED_TITLE_LIMIT,
    GAME_MODE_NORMAL,
    GAME_MODE_STREET_BRAWL,
    MATCH_MODE_RANKED,
    MATCH_MODE_UNRANKED,
    MAX_ACCOUNT_ID,
    PLAYER_OUTCOME_LOSS,
    PLAYER_OUTCOME_WIN,
    PROFILE_CARD_CACHE_MAX_ENTRIES,
    PROFILE_DESCRIPTION_LIMIT,
    ActiveSeason,
    Deadlock,
    DeadlockAPIError,
    DeadlockNotFoundError,
    ProfileHistoryStats,
    _plain_author_name,
    _steam_avatar_url,
    aggregate_profile_history,
    hero_icon_url,
    rank_image_url,
    select_active_season,
    subrank_progress,
    top_ranked_percent,
)
from modules.deadlock.theme import DEFAULT_THEME

AVATAR = "https://avatars.steamstatic.com/abc_medium.jpg"
BADGE_URL = "https://assets-bucket.deadlock-api.com/rank08_sub1_lg.png"

SEASON_START = 1_793_908_800
SEASON_END = 1_804_802_400
FIXED_NOW = SEASON_START + 10_000

CAPS_2000 = [1000, 1000, 1000, 1000, 1000, 2000]
CAPS_1500 = [1000, 1000, 1000, 1000, 1000, 1500]


def _make_season(
    *,
    class_name: str = "season_2",
    name: str = "Beta Season 2",
    ranked_type: str = "normal",
    intervals: list[dict[str, object]] | None = None,
    rank_info: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "class_name": class_name,
        "name": name,
        "ranked_type": ranked_type,
        "intervals": (
            intervals
            if intervals is not None
            else [
                {
                    "interval": 2,
                    "start_timestamp": SEASON_START,
                    "end_timestamp": SEASON_END,
                }
            ]
        ),
        "rank_info": (
            rank_info
            if rank_info is not None
            else [
                {"sub_rank_xp": list(CAPS_1500)},
                {"rank_end": 91, "badge_shields": 3, "sub_rank_shields": 1},
            ]
        ),
    }


def _make_match(
    match_id: int,
    *,
    start_time: int | None = FIXED_NOW - 100,
    game_mode: int = GAME_MODE_NORMAL,
    match_mode: int = MATCH_MODE_RANKED,
    outcome: int = PLAYER_OUTCOME_WIN,
    hero_id: int = 1,
    player_team: int = 0,
    match_result: int | None = None,
    kills: int = 8,
    deaths: int = 3,
    assists: int = 10,
    net_worth: int = 32_000,
    duration_s: int = 1_800,
    ranked_delta: int | None = None,
    ranked_display_badge: int | None = 81,
    ranked_calibration_match: int | None = None,
    abandoned_time_s: int | None = None,
) -> dict[str, object]:
    if match_result is None:
        match_result = player_team if outcome == PLAYER_OUTCOME_WIN else 1 - player_team
    row: dict[str, object] = {
        "match_id": match_id,
        "start_time": start_time,
        "game_mode": game_mode,
        "match_mode": match_mode,
        "player_match_outcome": outcome,
        "hero_id": hero_id,
        "player_team": player_team,
        "match_result": match_result,
        "player_kills": kills,
        "player_deaths": deaths,
        "player_assists": assists,
        "net_worth": net_worth,
        "match_duration_s": duration_s,
        "ranked_display_badge": ranked_display_badge,
    }
    if abandoned_time_s is not None:
        row["abandoned_time_s"] = abandoned_time_s
    if ranked_delta is not None:
        row["ranked_delta"] = ranked_delta
    if ranked_calibration_match is not None:
        row["ranked_calibration_match"] = ranked_calibration_match
    return row


DEFAULT_SEASONS = [_make_season()]
DEFAULT_DISTRIBUTION = [
    {"badge": 71, "rank": 7, "subrank": 1, "players": 600},
    {"badge": 81, "rank": 8, "subrank": 1, "players": 160},
    {"badge": 91, "rank": 9, "subrank": 1, "players": 236},
    {"badge": 116, "rank": 11, "subrank": 6, "players": 4},
]

HEROES = [
    {"id": 1, "name": "Seven"},
    {"id": 2, "name": "Infernus"},
    {"id": 3, "name": "Haze"},
    {"id": 4, "name": "Abrams"},
    {"id": 5, "name": "Wraith"},
    {"id": 6, "name": "Lash"},
]

RANKS = {
    0: {
        "name": "Obscurus",
        "images": {
            "large": "https://assets-bucket.deadlock-api.com/rank00_lg.png",
        },
    },
    8: {
        "name": "Oracle",
        "images": {
            "large": "https://assets-bucket.deadlock-api.com/rank08_lg.png",
            "large_subrank1": BADGE_URL,
            "large_subrank3": "https://assets-bucket.deadlock-api.com/rank08_sub3_lg.png",
        },
    },
    11: {
        "name": "Eternus",
        "images": {
            "large": "https://assets-bucket.deadlock-api.com/rank11_lg.png",
            "large_subrank6": "https://assets-bucket.deadlock-api.com/rank11_sub6_lg.png",
        },
    },
}

RANKED = {"badge": 81, "rank": 8, "subrank": 1, "last_match": None}
UNRANKED = {"badge": 0, "rank": 0, "subrank": 0, "last_match": None}


class AvatarUrlTests(unittest.TestCase):
    def test_prefers_medium_avatar(self) -> None:
        row = {
            "avatar": "https://avatars.steamstatic.com/a.jpg",
            "avatarmedium": AVATAR,
            "avatarfull": "https://avatars.steamstatic.com/a_full.jpg",
        }
        self.assertEqual(_steam_avatar_url(row), AVATAR)

    def test_accepts_steamstatic_subdomains(self) -> None:
        row = {"avatarfull": "https://avatars.cloudflare.steamstatic.com/x_full.jpg"}
        self.assertEqual(
            _steam_avatar_url(row),
            "https://avatars.cloudflare.steamstatic.com/x_full.jpg",
        )

    def test_rejects_unsafe_urls(self) -> None:
        for value in (
            "http://avatars.steamstatic.com/a.jpg",
            "https://example.com/a.jpg",
            "https://steamstatic.com.evil.example/a.jpg",
            "https://evil.example\\@avatars.steamstatic.com/a.jpg",
            "https://user:pass@avatars.steamstatic.com/a.jpg",
            "https://avatars.steamstatic.com:8443/a.jpg",
            "https://avatars.steam\nstatic.com/a.jpg",
            "https://ev il.steamstatic.com/a.jpg",
            "https://avatars.steamstatic.com/a b.jpg",
            "https://avatars.steamstatic.com\t/a.jpg",
            "https://evil.com%2f.steamstatic.com/a.jpg",
            "https://avatars.steamstatic.com:/a.jpg",
            None,
            5,
        ):
            self.assertIsNone(_steam_avatar_url({"avatar": value}), msg=repr(value))

    def test_rejects_non_dict_rows(self) -> None:
        self.assertIsNone(_steam_avatar_url(None))
        self.assertIsNone(_steam_avatar_url(["avatar"]))


class PlainAuthorNameTests(unittest.TestCase):
    def test_keeps_underscores_and_stars(self) -> None:
        self.assertEqual(_plain_author_name("xX_Sniper_Xx"), "xX_Sniper_Xx")
        self.assertEqual(_plain_author_name("*star*"), "*star*")

    def test_collapses_control_characters(self) -> None:
        self.assertEqual(_plain_author_name("a\x00b\nc"), "a b c")
        self.assertEqual(_plain_author_name("a\x9bb"), "a b")
        self.assertIsNone(_plain_author_name("   "))
        self.assertIsNone(_plain_author_name(None))

    def test_strips_bidi_overrides(self) -> None:
        self.assertEqual(_plain_author_name("\u202esdrawkcab"), "sdrawkcab")
        self.assertEqual(_plain_author_name("a\u2066b\u2069c"), "a b c")

    def test_invisible_only_name_falls_back(self) -> None:
        invisible = (
            "\u00ad\u061c\u115f\u1160\u200b\u200e\u200f"
            "\u2060\u2061\u2062\u2063\u2064\u2800\u3164\ufeff\uffa0"
        )
        self.assertIsNone(_plain_author_name(invisible))


class RankImageUrlTests(unittest.TestCase):
    def test_uses_division_asset(self) -> None:
        self.assertEqual(rank_image_url(RANKS, 8, 1), BADGE_URL)
        self.assertEqual(
            rank_image_url(RANKS, 8, 3),
            "https://assets-bucket.deadlock-api.com/rank08_sub3_lg.png",
        )

    def test_falls_back_to_tier_asset(self) -> None:
        self.assertEqual(
            rank_image_url(RANKS, 8, None),
            "https://assets-bucket.deadlock-api.com/rank08_lg.png",
        )
        self.assertEqual(
            rank_image_url(RANKS, 0, 0),
            "https://assets-bucket.deadlock-api.com/rank00_lg.png",
        )
        self.assertEqual(
            rank_image_url(RANKS, 8, 2),
            "https://assets-bucket.deadlock-api.com/rank08_lg.png",
        )

    def test_missing_tier_returns_none(self) -> None:
        self.assertIsNone(rank_image_url(RANKS, 99, 1))

    def test_rejects_foreign_hosts(self) -> None:
        ranks = {8: {"images": {"large": "https://evil.example/a.png"}}}
        self.assertIsNone(rank_image_url(ranks, 8, None))


class HeroIconUrlTests(unittest.TestCase):
    def test_accepts_allowed_hero_icon_hosts(self) -> None:
        icon = "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/inferno_sm.png"
        self.assertEqual(hero_icon_url({"id": 1, "images": {"icon_image_small": icon}}), icon)

    def test_rejects_foreign_unsafe_or_missing_hero_icon_urls(self) -> None:
        for hero in (
            None,
            {},
            {"id": 1, "images": None},
            {"id": 1, "images": {}},
            {"id": 1, "images": {"icon_image_small": "https://evil.example/inferno_sm.png"}},
            {"id": 1, "images": {"icon_image_small": "http://assets-bucket.deadlock-api.com/a.png"}},
            {"id": 1, "images": {"icon_image_small": "https://user@assets-bucket.deadlock-api.com/a.png"}},
        ):
            self.assertIsNone(hero_icon_url(hero), msg=repr(hero))


class SteamMetadataTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_persona_matches_and_avatar(self) -> None:
        cog = Deadlock.__new__(Deadlock)

        async def fake_get_json(template, path, *, params=None, timeout=None):
            return [
                {
                    "account_id": 42,
                    "personaname": "Seven",
                    "avatar": AVATAR,
                    "matches_played_last_30d": 7,
                }
            ]

        cog._get_json = fake_get_json
        self.assertEqual(
            await cog._fetch_steam_metadata(42),
            ("Seven", 7, AVATAR),
        )

    async def test_missing_account_returns_empty_triplet(self) -> None:
        cog = Deadlock.__new__(Deadlock)

        async def fake_get_json(template, path, *, params=None, timeout=None):
            return []

        cog._get_json = fake_get_json
        self.assertEqual(await cog._fetch_steam_metadata(42), (None, None, None))


class _FakeResponse:
    def __init__(self) -> None:
        self.deferred = False

    async def defer(self, *, thinking: bool = False) -> None:
        self.deferred = True


class _FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[object] = []
        self.embeds: list[object] = []
        self.files: list[object] = []

    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
        self.messages.append(content)
        if embed is not None:
            self.embeds.append(embed)
        if file is not None:
            self.files.append(file)


class _FakeOriginalResponse:
    def __init__(
        self,
        *,
        embeds: list[object] | None = None,
        attachments: list[object] | None = None,
    ) -> None:
        self.embeds = list(embeds) if embeds is not None else []
        self.attachments = list(attachments) if attachments is not None else []


class _FakeInteraction:
    def __init__(
        self,
        *,
        original_response_message: _FakeOriginalResponse | None = None,
        original_response_error: Exception | None = None,
        edit_original_response_error: Exception | None = None,
    ) -> None:
        self.response = _FakeResponse()
        self.followup = _FakeFollowup()
        self._original_response_message = (
            original_response_message
            if original_response_message is not None
            else _FakeOriginalResponse()
        )
        self._original_response_error = original_response_error
        self._edit_original_response_error = edit_original_response_error
        self.original_response_calls = 0
        self.edited_original_responses: list[dict[str, object]] = []

    async def original_response(self) -> _FakeOriginalResponse:
        self.original_response_calls += 1
        if self._original_response_error is not None:
            raise self._original_response_error
        return self._original_response_message

    async def edit_original_response(
        self,
        *,
        content=None,
        embed=None,
        embeds=None,
        attachments=None,
        allowed_mentions=None,
    ):
        self.edited_original_responses.append(
            {
                "content": content,
                "embed": embed,
                "embeds": embeds,
                "attachments": attachments,
                "allowed_mentions": allowed_mentions,
            }
        )
        if self._edit_original_response_error is not None:
            raise self._edit_original_response_error
        return self._original_response_message


class ProfileEmbedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        deadlock_cog._profile_card_cache.clear()
        deadlock_cog._profile_card_inflight.clear()

    def tearDown(self) -> None:
        deadlock_cog._profile_card_cache.clear()
        deadlock_cog._profile_card_inflight.clear()

    async def _invoke_profile(
        self,
        rank_data=RANKED,
        *,
        persona: str | None = "Seven",
        avatar: str | None = AVATAR,
        matches_30d: int | None = 7,
        query: str | None = "408107262",
        name_search: list[object] | None = None,
        metadata_error: bool = False,
        history: list[object] | None = None,
        heroes_list: list[object] | None = None,
        ranks_map: dict[int, dict[str, object]] | None = None,
        seasons: object = None,
        seasons_set: bool = False,
        seasons_error: Exception | None = None,
        distribution: object = None,
        distribution_set: bool = False,
        distribution_error: Exception | None = None,
        rank_error: Exception | None = None,
        history_error: Exception | None = None,
        name_search_error: Exception | None = None,
        now: int = FIXED_NOW,
        followup: _FakeFollowup | None = None,
        original_response_message: _FakeOriginalResponse | None = None,
        original_response_error: Exception | None = None,
        edit_original_response_error: Exception | None = None,
        image_session: object = None,
        session: object = None,
    ) -> _FakeInteraction:
        cog = Deadlock.__new__(Deadlock)
        if image_session is not None:
            cog._image_session = image_session
        if session is not None:
            cog.session = session

        async def player_rank(account_id):
            if rank_error is not None:
                raise rank_error
            return rank_data

        async def match_history(account_id):
            if history_error is not None:
                raise history_error
            return list(history) if history is not None else []

        async def ranks():
            return ranks_map if ranks_map is not None else RANKS

        async def heroes():
            return list(heroes_list) if heroes_list is not None else list(HEROES)

        async def ranked_seasons():
            if seasons_error is not None:
                raise seasons_error
            return seasons if seasons_set else DEFAULT_SEASONS

        async def rank_distribution():
            if distribution_error is not None:
                raise distribution_error
            return distribution if distribution_set else DEFAULT_DISTRIBUTION

        async def steam_metadata(account_id):
            if metadata_error:
                raise DeadlockAPIError("steam lookup failed")
            return (persona, matches_30d, avatar)

        async def name_search_json(template, path, *, params=None, timeout=None):
            if name_search_error is not None:
                raise name_search_error
            return name_search or []

        cog._fetch_player_rank = player_rank
        cog._fetch_match_history = match_history
        cog._get_ranks = ranks
        cog._get_heroes = heroes
        cog._get_ranked_seasons = ranked_seasons
        cog._get_rank_distribution = rank_distribution
        cog._fetch_steam_metadata = steam_metadata
        cog._get_json = name_search_json
        cog._utc_now = lambda: now

        interaction = _FakeInteraction(
            original_response_message=original_response_message,
            original_response_error=original_response_error,
            edit_original_response_error=edit_original_response_error,
        )
        if followup is not None:
            interaction.followup = followup
        await cog.profile.callback(cog, interaction, query)
        return interaction

    async def _run_profile(self, rank_data, **kwargs):
        with mock.patch.object(
            Deadlock,
            "_get_profile_card_png",
            new=mock.AsyncMock(return_value=None),
        ):
            interaction = await self._invoke_profile(rank_data, **kwargs)
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        return interaction.followup.embeds[0]

    async def _baseline_embed_without_card(
        self,
        rank_data=RANKED,
        **kwargs,
    ) -> dict[str, object]:
        with mock.patch.object(
            Deadlock,
            "_get_profile_card_png",
            new=mock.AsyncMock(return_value=None),
        ):
            baseline_interaction = await self._invoke_profile(rank_data, **kwargs)
        self.assertEqual(len(baseline_interaction.followup.embeds), 1)
        self.assertEqual(baseline_interaction.followup.files, [])
        baseline_dict = baseline_interaction.followup.embeds[0].to_dict()
        self.assertNotIn("image", baseline_dict)
        return baseline_dict

    async def test_ranked_profile_sets_avatar_and_badge(self) -> None:
        embed = await self._run_profile(RANKED)
        self.assertEqual(embed.author.name, "Seven")
        self.assertEqual(embed.author.icon_url, AVATAR)
        self.assertEqual(embed.thumbnail.url, BADGE_URL)
        self.assertFalse(embed.title)

    async def test_author_name_keeps_steam_underscores(self) -> None:
        embed = await self._run_profile(RANKED, persona="xX_Sniper_Xx")
        self.assertEqual(embed.author.name, "xX_Sniper_Xx")

    async def test_name_search_uses_row_avatar(self) -> None:
        rows = [
            {
                "account_id": 55,
                "personaname": "Seven",
                "avatarmedium": AVATAR,
                "matches_played_last_30d": 3,
            }
        ]
        embed = await self._run_profile(RANKED, query="Seven", name_search=rows)
        self.assertEqual(embed.author.name, "Seven")
        self.assertEqual(embed.author.icon_url, AVATAR)
        self.assertEqual(embed.thumbnail.url, BADGE_URL)

    async def test_unranked_profile_keeps_avatar_without_badge(self) -> None:
        embed = await self._run_profile(UNRANKED)
        self.assertEqual(embed.author.icon_url, AVATAR)
        self.assertIsNone(embed.thumbnail.url)
        self.assertIn("**Unranked**", embed.description)

    async def test_zero_rank_with_unscored_last_match_falls_back_to_history_badge(self) -> None:
        acolyte_url = "https://assets-bucket.deadlock-api.com/rank03_sub6_lg.png"
        ranks_map = {
            **RANKS,
            3: {
                "name": "Acolyte",
                "images": {
                    "large": "https://assets-bucket.deadlock-api.com/rank03_lg.png",
                    "large_subrank6": acolyte_url,
                },
            },
        }
        distribution = [
            {"badge": 31, "rank": 3, "subrank": 1, "players": 200},
            {"badge": 36, "rank": 3, "subrank": 6, "players": 300},
            {"badge": 81, "rank": 8, "subrank": 1, "players": 500},
        ]
        rank_data = {
            "badge": 0,
            "rank": 0,
            "subrank": 0,
            "last_match": {
                "match_id": 154180479,
                "start_time": FIXED_NOW - 50,
            },
        }
        history = [
            _make_match(
                154180100,
                start_time=FIXED_NOW - 500,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=35,
            ),
            _make_match(
                154180200,
                start_time=FIXED_NOW - 200,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=36,
            ),
            _make_match(
                154180479,
                start_time=FIXED_NOW - 50,
                match_mode=MATCH_MODE_RANKED,
                outcome=5,
                ranked_display_badge=None,
            ),
        ]
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            interaction = await self._invoke_profile(
                rank_data,
                query="193776855",
                history=history,
                ranks_map=ranks_map,
                distribution=distribution,
                distribution_set=True,
            )

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 1)
        self.assertEqual(get_card_mock.call_args.kwargs["emblem_url"], acolyte_url)
        self.assertEqual(len(captured_cards), 1)
        card = captured_cards[0]
        self.assertEqual(card.tier, 3)
        self.assertEqual(card.subrank, 6)
        self.assertEqual(card.rank_label, "Acolyte VI")
        self.assertEqual(card.top_percent, 50)
        self.assertEqual(card.ranked_coverage, "partial")
        self.assertIsNone(card.ranked_delta)
        self.assertIsNone(card.subrank_current_xp)
        self.assertIsNone(card.subrank_cap_xp)

    async def test_zero_rank_with_no_scored_history_badge_stays_unranked(self) -> None:
        rank_data = {
            "badge": 0,
            "rank": 0,
            "subrank": 0,
            "last_match": {
                "match_id": 154180479,
                "start_time": FIXED_NOW - 50,
            },
        }
        history = [
            _make_match(
                154180479,
                start_time=FIXED_NOW - 50,
                match_mode=MATCH_MODE_RANKED,
                outcome=5,
                ranked_display_badge=None,
            ),
            _make_match(
                154180300,
                start_time=FIXED_NOW - 150,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=36,
            ),
        ]
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            interaction = await self._invoke_profile(rank_data, history=history)

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 1)
        self.assertIsNone(get_card_mock.call_args.kwargs["emblem_url"])
        self.assertEqual(len(captured_cards), 1)
        card = captured_cards[0]
        self.assertEqual(card.tier, 0)
        self.assertEqual(card.subrank, 0)
        self.assertEqual(card.rank_label, "Unranked")
        self.assertIsNone(card.top_percent)
        self.assertEqual(card.ranked_coverage, "partial")

    async def test_positive_endpoint_badge_is_not_overridden_by_history(self) -> None:
        history = [
            _make_match(
                900,
                start_time=FIXED_NOW - 10,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=36,
            ),
        ]
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            interaction = await self._invoke_profile(RANKED, history=history)

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 1)
        self.assertEqual(get_card_mock.call_args.kwargs["emblem_url"], BADGE_URL)
        self.assertEqual(len(captured_cards), 1)
        card = captured_cards[0]
        self.assertEqual(card.tier, 8)
        self.assertEqual(card.subrank, 1)
        self.assertEqual(card.rank_label, "Oracle I")
        self.assertEqual(card.top_percent, 24)
        self.assertEqual(card.ranked_coverage, "partial")

    async def test_zero_rank_with_failed_seasons_and_prior_season_badge_stays_unranked(self) -> None:
        rank_data = {
            "badge": 0,
            "rank": 0,
            "subrank": 0,
            "last_match": None,
        }
        history = [
            _make_match(
                154180010,
                start_time=SEASON_START - 500,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=81,
            ),
        ]
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            interaction = await self._invoke_profile(
                rank_data,
                history=history,
                seasons_error=DeadlockAPIError("seasons unavailable"),
            )

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 1)
        self.assertIsNone(get_card_mock.call_args.kwargs["emblem_url"])
        self.assertEqual(len(captured_cards), 1)
        card = captured_cards[0]
        self.assertEqual(card.tier, 0)
        self.assertEqual(card.subrank, 0)
        self.assertEqual(card.rank_label, "Unranked")
        self.assertIsNone(card.top_percent)
        self.assertEqual(card.ranked_coverage, "unavailable")

    async def test_zero_rank_ignores_street_brawl_row_with_ranked_mode_and_badge(self) -> None:
        rank_data = {
            "badge": 0,
            "rank": 0,
            "subrank": 0,
            "last_match": {
                "match_id": 154180500,
                "start_time": FIXED_NOW - 50,
            },
        }
        brawl_row = _make_match(
            154180500,
            start_time=FIXED_NOW - 50,
            game_mode=GAME_MODE_STREET_BRAWL,
            match_mode=MATCH_MODE_RANKED,
            outcome=PLAYER_OUTCOME_WIN,
            ranked_display_badge=116,
        )
        scored_normal_row = _make_match(
            154180400,
            start_time=FIXED_NOW - 200,
            game_mode=GAME_MODE_NORMAL,
            match_mode=MATCH_MODE_RANKED,
            outcome=PLAYER_OUTCOME_WIN,
            ranked_display_badge=81,
        )
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            unranked_interaction = await self._invoke_profile(rank_data, history=[brawl_row])
            ranked_interaction = await self._invoke_profile(
                rank_data,
                history=[scored_normal_row, brawl_row],
            )

        for interaction in (unranked_interaction, ranked_interaction):
            self.assertEqual(interaction.followup.embeds, [])
            self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 2)
        self.assertEqual(len(captured_cards), 2)

        unranked_card = captured_cards[0]
        self.assertIsNone(get_card_mock.call_args_list[0].kwargs["emblem_url"])
        self.assertEqual(unranked_card.tier, 0)
        self.assertEqual(unranked_card.subrank, 0)
        self.assertEqual(unranked_card.rank_label, "Unranked")
        self.assertIsNone(unranked_card.top_percent)
        self.assertEqual(unranked_card.ranked_coverage, "partial")

        ranked_card = captured_cards[1]
        self.assertEqual(get_card_mock.call_args_list[1].kwargs["emblem_url"], BADGE_URL)
        self.assertEqual(ranked_card.tier, 8)
        self.assertEqual(ranked_card.subrank, 1)
        self.assertEqual(ranked_card.rank_label, "Oracle I")
        self.assertEqual(ranked_card.top_percent, 24)
        self.assertEqual(ranked_card.ranked_coverage, "partial")

    async def test_zero_rank_ignores_unscored_ranked_row_carrying_badge(self) -> None:
        rank_data = {
            "badge": 0,
            "rank": 0,
            "subrank": 0,
            "last_match": {
                "match_id": 154180600,
                "start_time": FIXED_NOW - 50,
            },
        }
        unscored_row = _make_match(
            154180600,
            start_time=FIXED_NOW - 50,
            game_mode=GAME_MODE_NORMAL,
            match_mode=MATCH_MODE_RANKED,
            outcome=5,
            ranked_display_badge=116,
        )
        scored_row = _make_match(
            154180550,
            start_time=FIXED_NOW - 200,
            game_mode=GAME_MODE_NORMAL,
            match_mode=MATCH_MODE_RANKED,
            outcome=PLAYER_OUTCOME_WIN,
            ranked_display_badge=81,
        )
        captured_cards: list[deadlock_cog.ProfileCardData] = []
        real_get_card = Deadlock._get_profile_card_png
        real_render = deadlock_cog.render_profile_card

        def recording_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_cards.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with (
            mock.patch.object(
                Deadlock,
                "_get_profile_card_png",
                autospec=True,
                side_effect=real_get_card,
            ) as get_card_mock,
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=recording_render),
        ):
            unranked_interaction = await self._invoke_profile(rank_data, history=[unscored_row])
            ranked_interaction = await self._invoke_profile(
                rank_data,
                history=[scored_row, unscored_row],
            )

        for interaction in (unranked_interaction, ranked_interaction):
            self.assertEqual(interaction.followup.embeds, [])
            self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(get_card_mock.call_args_list), 2)
        self.assertEqual(len(captured_cards), 2)

        unranked_card = captured_cards[0]
        self.assertIsNone(get_card_mock.call_args_list[0].kwargs["emblem_url"])
        self.assertEqual(unranked_card.tier, 0)
        self.assertEqual(unranked_card.subrank, 0)
        self.assertEqual(unranked_card.rank_label, "Unranked")
        self.assertIsNone(unranked_card.top_percent)
        self.assertEqual(unranked_card.ranked_coverage, "partial")

        ranked_card = captured_cards[1]
        self.assertEqual(get_card_mock.call_args_list[1].kwargs["emblem_url"], BADGE_URL)
        self.assertEqual(ranked_card.tier, 8)
        self.assertEqual(ranked_card.subrank, 1)
        self.assertEqual(ranked_card.rank_label, "Oracle I")
        self.assertEqual(ranked_card.top_percent, 24)
        self.assertEqual(ranked_card.ranked_coverage, "partial")

    async def test_missing_avatar_keeps_plain_title(self) -> None:
        embed = await self._run_profile(RANKED, avatar=None)
        payload = embed.to_dict()
        self.assertEqual(embed.author.name, "Seven")
        self.assertIsNone(embed.author.icon_url)
        self.assertNotIn("icon_url", payload["author"])
        self.assertNotIn("title", payload)
        self.assertNotIn("footer", payload)
        self.assertEqual(embed.thumbnail.url, BADGE_URL)

    async def test_avatar_without_steam_name_uses_account_label(self) -> None:
        embed = await self._run_profile(RANKED, persona=None)
        self.assertEqual(embed.author.name, "account 408107262")
        self.assertEqual(embed.author.icon_url, AVATAR)

    async def test_steam_lookup_failure_still_renders(self) -> None:
        embed = await self._run_profile(RANKED, metadata_error=True)
        payload = embed.to_dict()
        self.assertEqual(embed.author.name, "account 408107262")
        self.assertIsNone(embed.author.icon_url)
        self.assertNotIn("icon_url", payload["author"])
        self.assertNotIn("title", payload)
        self.assertNotIn("footer", payload)
        self.assertEqual(embed.thumbnail.url, BADGE_URL)

    async def test_complete_profile_embed(self) -> None:
        rank_data = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {
                "match_id": 107,
                "start_time": FIXED_NOW - 100,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 45_850,
            },
        }
        history = [
            # Oldest (before season start -> proves full coverage, Normal Unranked W)
            _make_match(
                101,
                start_time=SEASON_START - 600,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_WIN,
                hero_id=6,
                kills=4,
                deaths=2,
                assists=8,
                net_worth=20_000,
                duration_s=1_200,
            ),
            # Normal Unranked L
            _make_match(
                102,
                start_time=SEASON_START - 300,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_LOSS,
                hero_id=5,
                kills=2,
                deaths=6,
                assists=5,
                net_worth=19_000,
                duration_s=1_500,
            ),
            # Street Brawl W
            _make_match(
                103,
                start_time=SEASON_START + 100,
                game_mode=GAME_MODE_STREET_BRAWL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_WIN,
                hero_id=4,
                kills=10,
                deaths=1,
                assists=4,
                net_worth=15_000,
                duration_s=600,
            ),
            # Street Brawl L
            _make_match(
                104,
                start_time=SEASON_START + 200,
                game_mode=GAME_MODE_STREET_BRAWL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_LOSS,
                hero_id=3,
                kills=5,
                deaths=5,
                assists=3,
                net_worth=14_000,
                duration_s=650,
            ),
            # Normal Ranked W
            _make_match(
                105,
                start_time=SEASON_START + 500,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                hero_id=2,
                kills=9,
                deaths=2,
                assists=11,
                net_worth=35_000,
                duration_s=1_900,
            ),
            # Normal Ranked L
            _make_match(
                106,
                start_time=SEASON_START + 1_000,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_LOSS,
                hero_id=1,
                kills=3,
                deaths=7,
                assists=6,
                net_worth=28_000,
                duration_s=2_100,
            ),
            # Newest: Normal Ranked W with delta +120
            _make_match(
                107,
                start_time=FIXED_NOW - 100,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                hero_id=1,
                kills=12,
                deaths=1,
                assists=9,
                net_worth=41_500,
                duration_s=1_865,
                ranked_delta=120,
            ),
        ]
        # Intentionally pass history out of order to verify newest-5 sorting on the fallback embed
        with mock.patch.object(
            Deadlock,
            "_get_profile_card_png",
            new=mock.AsyncMock(return_value=None),
        ):
            interaction = await self._invoke_profile(
                rank_data,
                persona="xX_Sniper_Xx",
                avatar=AVATAR,
                matches_30d=7,
                history=list(reversed(history[2:])) + history[:2],
            )
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        embed = interaction.followup.embeds[0]
        payload = embed.to_dict()

        self.assertNotIn("title", payload)
        self.assertNotIn("footer", payload)
        self.assertEqual(embed.author.name, "xX_Sniper_Xx")
        self.assertEqual(embed.author.icon_url, AVATAR)
        self.assertEqual(embed.thumbnail.url, BADGE_URL)
        self.assertEqual(
            embed.description,
            "Beta Season 2\n"
            "**Oracle I** · Ranked 2 W / 1 L (66.7%) · Last ranked +120\n"
            "Top 24% of recently ranked players",
        )
        self.assertEqual(
            [f.name for f in embed.fields],
            [
                "Next subrank",
                "Modes (recorded history)",
                "Recent matches",
                "Last 30 days",
            ],
        )
        self.assertTrue(all(f.inline is False for f in embed.fields))
        self.assertEqual(embed.fields[0].value, "`[###-------]` 350 / 1000")
        self.assertEqual(
            embed.fields[1].value,
            "Normal · 3 W / 2 L (60.0%)\nStreet Brawl · 1 W / 1 L (50.0%)",
        )
        self.assertEqual(
            embed.fields[2].value.splitlines(),
            [
                "Seven  W  12/1/9  41,500  31:05",
                "Seven  L  3/7/6  28,000  35:00",
                "Infernus  W  9/2/11  35,000  31:40",
                "Haze  L  5/5/3  14,000  10:50",
                "Abrams  W  10/1/4  15,000  10:00",
            ],
        )
        self.assertEqual(embed.fields[3].value, "7 matches")

    async def test_season_boundary_omits_season_stats_when_ended(self) -> None:
        rank_data = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {
                "match_id": 200,
                "start_time": SEASON_END - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 49_350,
            },
        }
        history = [
            _make_match(200, start_time=SEASON_END - 10, ranked_delta=120),
        ]
        embed = await self._run_profile(rank_data, history=history, now=SEASON_END)
        self.assertEqual(
            embed.description,
            "**Oracle I** · Last ranked +120\nTop 24% of recently ranked players",
        )
        self.assertNotIn("Beta Season 2", embed.description)
        self.assertNotIn("Ranked ", embed.description)
        self.assertEqual(
            [f.name for f in embed.fields],
            ["Modes (recorded history)", "Recent matches", "Last 30 days"],
        )

    async def test_aggregate_eligibility_rendered_in_embed(self) -> None:
        history = [
            # Before season start: Normal Unranked W & L (also ensures full coverage)
            _make_match(
                1,
                start_time=SEASON_START - 500,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_WIN,
            ),
            _make_match(
                2,
                start_time=SEASON_START - 400,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_LOSS,
            ),
            # Normal Ranked W in season (team result disagrees with player_match_outcome!)
            _make_match(
                3,
                start_time=SEASON_START,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                player_team=0,
                match_result=1,
            ),
            # Duplicate of match 3 (must not double count)
            _make_match(
                3,
                start_time=SEASON_START,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
            ),
            # Normal Ranked placement W with no badge
            _make_match(
                4,
                start_time=SEASON_START + 100,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_WIN,
                ranked_display_badge=None,
                ranked_calibration_match=1,
            ),
            # Normal Ranked L
            _make_match(
                5,
                start_time=SEASON_START + 200,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                outcome=PLAYER_OUTCOME_LOSS,
            ),
            # Street Brawl W & L
            _make_match(
                6,
                start_time=SEASON_START + 300,
                game_mode=GAME_MODE_STREET_BRAWL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_WIN,
            ),
            _make_match(
                7,
                start_time=SEASON_START + 400,
                game_mode=GAME_MODE_STREET_BRAWL,
                match_mode=MATCH_MODE_UNRANKED,
                outcome=PLAYER_OUTCOME_LOSS,
            ),
            # Private lobby (match_mode=2), bot game (match_mode=3), unknown modes
            _make_match(8, start_time=SEASON_START + 450, match_mode=2, outcome=1),
            _make_match(9, start_time=SEASON_START + 460, match_mode=3, outcome=1),
            _make_match(10, start_time=SEASON_START + 470, game_mode=99, match_mode=1, outcome=1),
            _make_match(11, start_time=SEASON_START + 480, game_mode=1, match_mode=99, outcome=1),
            # Unset outcome with a recorded team result counts as a win.
            _make_match(
                12,
                start_time=SEASON_START + 485,
                outcome=0,
                match_mode=MATCH_MODE_UNRANKED,
                match_result=0,
            ),
            # In-season ranked unset outcome with team result 1 vs team 0 counts as a loss.
            _make_match(
                121,
                start_time=SEASON_START + 487,
                outcome=0,
                match_mode=MATCH_MODE_RANKED,
                match_result=1,
                player_team=0,
            ),
            # Abandoned unset-outcome row stays excluded.
            _make_match(120, start_time=SEASON_START + 490, outcome=0, abandoned_time_s=1_200),
            # Sentinel team result outside 0/1 stays excluded.
            _make_match(122, start_time=SEASON_START + 492, outcome=0, match_result=2, player_team=0),
            # Disqualified outcomes 3, 4, 5
            _make_match(13, start_time=SEASON_START + 500, outcome=3),
            _make_match(14, start_time=SEASON_START + 510, outcome=4),
            _make_match(15, start_time=SEASON_START + 520, outcome=5),
            # Future-dated row
            _make_match(16, start_time=FIXED_NOW + 60, outcome=1),
        ]
        embed = await self._run_profile(RANKED, history=history)
        self.assertIn("**Oracle I** · Ranked 2 W / 2 L (50.0%)", embed.description)
        self.assertNotIn("Partial history", embed.description)
        modes_field = next(f for f in embed.fields if f.name == "Modes (recorded history)")
        self.assertEqual(
            modes_field.value,
            "Normal · 4 W / 3 L (57.1%)\nStreet Brawl · 1 W / 1 L (50.0%)",
        )

    async def test_history_coverage_states(self) -> None:
        # 1. Partial history: earliest returned match is after season start
        partial_rank = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {"match_id": 201, "start_time": SEASON_START + 500, "ranked_delta": 120},
        }
        embed_partial = await self._run_profile(
            partial_rank,
            history=[_make_match(201, start_time=SEASON_START + 500, outcome=PLAYER_OUTCOME_WIN)],
        )
        self.assertIn(
            "**Oracle I** · Ranked 1 W / 0 L (100.0%) · Partial history · Last ranked +120",
            embed_partial.description,
        )

        # 2. Empty history: Ranked history unavailable & No recent matches
        embed_empty = await self._run_profile(RANKED, history=[])
        self.assertIn("**Oracle I** · Ranked history unavailable", embed_empty.description)
        modes_field = next(f for f in embed_empty.fields if f.name == "Modes (recorded history)")
        self.assertEqual(
            modes_field.value,
            "Normal · No scored matches\nStreet Brawl · No scored matches",
        )
        recent_field = next(f for f in embed_empty.fields if f.name == "Recent matches")
        self.assertEqual(recent_field.value, "No recent matches")

        # 3. Full coverage reaching season start with zero eligible ranked outcomes
        embed_zero = await self._run_profile(
            RANKED,
            history=[
                _make_match(
                    202,
                    start_time=SEASON_START,
                    game_mode=GAME_MODE_NORMAL,
                    match_mode=MATCH_MODE_UNRANKED,
                    outcome=PLAYER_OUTCOME_WIN,
                ),
                _make_match(
                    203,
                    start_time=SEASON_START + 100,
                    game_mode=GAME_MODE_NORMAL,
                    match_mode=MATCH_MODE_RANKED,
                    outcome=5,  # not scored
                ),
            ],
        )
        self.assertIn("**Oracle I** · Ranked 0 W / 0 L (N/A)", embed_zero.description)
        self.assertNotIn("Partial history", embed_zero.description)

    async def test_percentile_and_eternus_in_embed(self) -> None:
        eternus_rank = {
            "badge": 116,
            "rank": 11,
            "subrank": 6,
            "last_match": {
                "match_id": 301,
                "start_time": FIXED_NOW - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 70_000,
            },
        }
        embed = await self._run_profile(eternus_rank)
        self.assertIn("**Eternus VI**", embed.description)
        self.assertIn("Top <1% of recently ranked players", embed.description)
        self.assertNotIn("Next subrank", [f.name for f in embed.fields])

        # Unranked omits top-percent line
        embed_unranked = await self._run_profile(UNRANKED)
        self.assertNotIn("Top ", embed_unranked.description)

    async def test_progress_bars_and_deltas_in_embed(self) -> None:
        # Synthetic older cap vector for the 2000 sixth-subrank cases.
        caps_2000_season = [_make_season(rank_info=[{"sub_rank_xp": list(CAPS_2000)}])]

        # Badge 86 with 2000 sixth-subrank cap -> 1400 / 2000
        rank_86_2000 = {
            "badge": 86,
            "rank": 8,
            "subrank": 6,
            "last_match": {
                "match_id": 401,
                "start_time": FIXED_NOW - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 55_400,
                "ranked_delta": -120,
            },
        }
        embed = await self._run_profile(
            rank_86_2000,
            seasons=caps_2000_season,
            seasons_set=True,
        )
        self.assertIn("Last ranked -120", embed.description)
        self.assertEqual(embed.fields[0].name, "Next subrank")
        self.assertEqual(embed.fields[0].value, "`[#######---]` 1400 / 2000")

        # Badge 82 promotion at 50000 -> 0 / 1000, delta 0
        rank_82_promo = {
            "badge": 82,
            "rank": 8,
            "subrank": 2,
            "last_match": {
                "match_id": 402,
                "start_time": FIXED_NOW - 10,
                "rank_interval": None,  # resolved from timestamp
                "player_rank_final_flat_progress": 50_000,
                "ranked_delta": 0,
            },
        }
        embed_promo = await self._run_profile(
            rank_82_promo,
            seasons=caps_2000_season,
            seasons_set=True,
        )
        self.assertIn("Last ranked 0", embed_promo.description)
        self.assertEqual(embed_promo.fields[0].name, "Next subrank")
        self.assertEqual(embed_promo.fields[0].value, "`[----------]` 0 / 1000")

        # Badge 86 with 1500 sixth-subrank cap -> 1400 / 1500
        season_1500 = [_make_season(rank_info=[{"sub_rank_xp": list(CAPS_1500)}])]
        rank_86_1500 = {
            "badge": 86,
            "rank": 8,
            "subrank": 6,
            "last_match": {
                "match_id": 403,
                "start_time": FIXED_NOW - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 51_900,
            },
        }
        embed_1500 = await self._run_profile(
            rank_86_1500,
            seasons=season_1500,
            seasons_set=True,
        )
        self.assertNotIn("Last ranked", embed_1500.description)
        self.assertEqual(embed_1500.fields[0].name, "Next subrank")
        self.assertEqual(embed_1500.fields[0].value, "`[#########-]` 1400 / 1500")

        # Live season 2 shape: badge 81 at 45,500 is the start of the tier -> 0 / 1000
        rank_81_live = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {
                "match_id": 404,
                "start_time": FIXED_NOW - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 45_500,
            },
        }
        embed_live = await self._run_profile(rank_81_live)
        self.assertEqual(embed_live.fields[0].name, "Next subrank")
        self.assertEqual(embed_live.fields[0].value, "`[----------]` 0 / 1000")

    async def test_optional_endpoint_degradation(self) -> None:
        rank_with_progress = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {
                "match_id": 501,
                "start_time": FIXED_NOW - 10,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 45_850,
            },
        }
        history = [_make_match(501, start_time=SEASON_START, outcome=PLAYER_OUTCOME_WIN)]

        # Seasons fails -> no season name, no ranked W/L, no bar; top-% and images remain
        embed_no_season = await self._run_profile(
            rank_with_progress,
            history=history,
            seasons_error=DeadlockAPIError("seasons failed"),
        )
        self.assertEqual(
            embed_no_season.description,
            "**Oracle I**\nTop 24% of recently ranked players",
        )
        self.assertNotIn("Next subrank", [f.name for f in embed_no_season.fields])
        self.assertEqual(embed_no_season.author.icon_url, AVATAR)
        self.assertEqual(embed_no_season.thumbnail.url, BADGE_URL)

        # Distribution fails -> only top-% removed; season name, ranked W/L, bar remain
        embed_no_dist = await self._run_profile(
            rank_with_progress,
            history=history,
            distribution_error=DeadlockAPIError("distribution failed"),
        )
        self.assertEqual(
            embed_no_dist.description,
            "Beta Season 2\n**Oracle I** · Ranked 1 W / 0 L (100.0%)",
        )
        self.assertEqual(embed_no_dist.fields[0].name, "Next subrank")
        self.assertEqual(embed_no_dist.author.icon_url, AVATAR)
        self.assertEqual(embed_no_dist.thumbnail.url, BADGE_URL)

        # Both fail -> profile still renders rank, modes, recent matches, 30d, and images
        embed_neither = await self._run_profile(
            rank_with_progress,
            history=history,
            matches_30d=0,
            seasons_error=DeadlockAPIError("seasons failed"),
            distribution_error=DeadlockAPIError("distribution failed"),
        )
        self.assertEqual(embed_neither.description, "**Oracle I**")
        self.assertEqual(
            [f.name for f in embed_neither.fields],
            ["Modes (recorded history)", "Recent matches", "Last 30 days"],
        )
        self.assertEqual(embed_neither.fields[2].value, "0 matches")
        self.assertEqual(embed_neither.author.icon_url, AVATAR)
        self.assertEqual(embed_neither.thumbnail.url, BADGE_URL)

    async def test_existing_error_paths_preserved(self) -> None:
        # Usage error (missing / blank player)
        interaction = await self._invoke_profile(query=None)
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            "Usage: `/dl profile <player>`. Pass a Steam name, 1-10 digit account ID, or 17-digit SteamID64.",
        )

        # Invalid numeric ID
        interaction = await self._invoke_profile(query="123456789012")
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            f'Invalid Steam account ID "123456789012". Pass a 1-10 digit account ID (up to {MAX_ACCOUNT_ID}), a 17-digit SteamID64, or a Steam name.',
        )

        # No matching player
        interaction = await self._invoke_profile(query="NobodyHere", name_search=[])
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            "No Steam player found for that query. Try another Steam name or a 17-digit SteamID64.",
        )

        # Ambiguous search
        ambiguous_rows = [
            {"account_id": 11, "personaname": "AlphaOne", "matches_played_last_30d": 5},
            {"account_id": 22, "personaname": "AlphaTwo", "matches_played_last_30d": 2},
        ]
        interaction = await self._invoke_profile(query="Alpha", name_search=ambiguous_rows)
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            "Multiple players matched. Please refine your Steam name or pass an account ID:\n"
            "- **AlphaOne** (ID `11`, 5 matches (30d))\n"
            "- **AlphaTwo** (ID `22`, 2 matches (30d))",
        )

        # Missing account ID on matched row
        interaction = await self._invoke_profile(
            query="Broken",
            name_search=[{"personaname": "Broken", "account_id": None}],
        )
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            "Could not read an account ID for that player. Try a 17-digit SteamID64.",
        )

        # Required API error
        interaction = await self._invoke_profile(
            rank_error=DeadlockAPIError("The Deadlock API is busy right now. Please try again shortly.")
        )
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(
            interaction.followup.messages[-1],
            "The Deadlock API is busy right now. Please try again shortly.",
        )

    async def test_rank_and_history_404_fall_back_gracefully(self) -> None:
        cog = Deadlock.__new__(Deadlock)

        async def not_found(template, path, *, params=None, timeout=None):
            raise DeadlockNotFoundError()

        cog._get_json = not_found
        self.assertIsNone(await cog._fetch_player_rank(42))
        self.assertEqual(await cog._fetch_match_history(42), [])

    async def test_oversized_external_strings_stay_within_discord_limits(self) -> None:
        long_persona = "A" * 400
        long_season_name = "*S*" * 300
        long_tier_name = "_Rank_" * 100
        long_hero_name = "_Hero_" * 100
        seasons = [_make_season(name=long_season_name)]
        ranks_map = {
            8: {
                "name": long_tier_name,
                "images": {"large_subrank1": BADGE_URL},
            }
        }
        heroes_list = [{"id": 1, "name": long_hero_name}]
        history = [
            _make_match(600 + i, start_time=SEASON_START + i, hero_id=1)
            for i in range(6)
        ]
        rank_data = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {
                "match_id": 605,
                "start_time": SEASON_START + 5,
                "rank_interval": 2,
                "player_rank_final_flat_progress": 49_350,
            },
        }
        embed = await self._run_profile(
            rank_data,
            persona=long_persona,
            seasons=seasons,
            seasons_set=True,
            ranks_map=ranks_map,
            heroes_list=heroes_list,
            history=history,
        )
        payload = embed.to_dict()
        self.assertNotIn("title", payload)
        self.assertNotIn("footer", payload)
        self.assertLessEqual(len(payload["author"]["name"]), EMBED_TITLE_LIMIT)
        self.assertLessEqual(len(payload["description"]), PROFILE_DESCRIPTION_LIMIT)
        for field in payload["fields"]:
            self.assertLessEqual(len(field["name"]), EMBED_FIELD_NAME_LIMIT)
            self.assertLessEqual(len(field["value"]), EMBED_FIELD_VALUE_LIMIT)
        self.assertLessEqual(len(embed), 6000)

    async def test_profile_sends_card_only_without_embed(self) -> None:
        interaction = await self._invoke_profile(RANKED)
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        attached = interaction.followup.files[0]
        self.assertEqual(attached.filename, "profile.png")
        png_bytes = attached.fp.read()
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(png_bytes), 10_240)

    async def test_profile_falls_back_to_embed_when_card_returns_none(self) -> None:
        with mock.patch.object(
            Deadlock,
            "_get_profile_card_png",
            new=mock.AsyncMock(return_value=None),
        ):
            interaction = await self._invoke_profile(RANKED)
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        embed = interaction.followup.embeds[0]
        self.assertIsNone(embed.image.url)
        self.assertNotIn("image", embed.to_dict())

    async def test_profile_card_cache_calls_renderer_once_within_window(self) -> None:
        render_calls = 0
        real_render = deadlock_cog.render_profile_card

        def counting_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=counting_render):
            first, second = await asyncio.gather(
                self._invoke_profile(RANKED),
                self._invoke_profile(RANKED),
            )
            third = await self._invoke_profile(RANKED)

        self.assertEqual(render_calls, 1)
        for interaction in (first, second, third):
            self.assertEqual(interaction.followup.embeds, [])
            self.assertEqual(len(interaction.followup.files), 1)

    async def test_profile_card_cache_evicts_lru_over_cap(self) -> None:
        render_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            return b"\x89PNG\r\n\x1a\n" + bytes(12_000)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render):
            for idx in range(PROFILE_CARD_CACHE_MAX_ENTRIES + 5):
                await self._invoke_profile(RANKED, query=str(1000 + idx))

        self.assertEqual(len(deadlock_cog._profile_card_cache), PROFILE_CARD_CACHE_MAX_ENTRIES)
        cached_pairs = {(key[0], key[1]) for key in deadlock_cog._profile_card_cache}
        self.assertNotIn((1000, 2), cached_pairs)
        self.assertIn((1000 + PROFILE_CARD_CACHE_MAX_ENTRIES + 4, 2), cached_pairs)

    async def test_profile_card_cache_rerenders_when_card_input_changes(self) -> None:
        render_calls = 0
        real_render = deadlock_cog.render_profile_card

        def counting_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        before_rank = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {"match_id": 701, "start_time": SEASON_START + 500, "ranked_delta": 120},
        }
        before_history = [
            _make_match(701, start_time=SEASON_START + 500, outcome=PLAYER_OUTCOME_WIN),
        ]
        after_rank = {
            "badge": 81,
            "rank": 8,
            "subrank": 1,
            "last_match": {"match_id": 702, "start_time": SEASON_START + 900, "ranked_delta": -35},
        }
        after_history = [
            _make_match(701, start_time=SEASON_START + 500, outcome=PLAYER_OUTCOME_WIN),
            _make_match(702, start_time=SEASON_START + 900, outcome=PLAYER_OUTCOME_LOSS),
        ]

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=counting_render):
            first = await self._invoke_profile(before_rank, history=before_history)
            second = await self._invoke_profile(after_rank, history=after_history)

        self.assertEqual(render_calls, 2)
        first_png = first.followup.files[0].fp.read()
        second_png = second.followup.files[0].fp.read()
        self.assertNotEqual(first_png, second_png)

        # Single-field changes (avatar URL, emblem URL, ranked_coverage) also miss cache
        cog = Deadlock.__new__(Deadlock)
        base_data = deadlock_cog.ProfileCardData(
            player_name="Seven",
            account_id=408107262,
            ranked_wins=1,
            ranked_losses=0,
            ranked_coverage="partial",
        )
        direct_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal direct_calls
            direct_calls += 1
            return b"\x89PNG\r\n\x1a\n" + f"direct-{direct_calls}".encode("ascii") + bytes(12_000)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render):
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=base_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=base_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 1)

            # Change ranked_coverage only
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=deadlock_cog.ProfileCardData(**{**base_data.__dict__, "ranked_coverage": "complete"}),
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 2)

            # Change avatar_url only
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=base_data,
                avatar_url="https://avatars.steamstatic.com/changed_medium.jpg",
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 3)

            # Change emblem_url only
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=base_data,
                avatar_url=AVATAR,
                emblem_url="https://assets-bucket.deadlock-api.com/assets-api-res/images/ranks/rank8/badge_lg_subrank2.png",
            )
            self.assertEqual(direct_calls, 4)

            # Change recent_matches only
            match_a = deadlock_cog.RecentMatch("Seven", True, 10, 2, 8, 32_000, 1_800)
            match_b = deadlock_cog.RecentMatch("Seven", False, 4, 6, 5, 24_000, 1_900)
            with_match_a = deadlock_cog.ProfileCardData(
                **{**base_data.__dict__, "recent_matches": (match_a,)}
            )
            with_match_b = deadlock_cog.ProfileCardData(
                **{**base_data.__dict__, "recent_matches": (match_b,)}
            )
            self.assertNotEqual(
                deadlock_cog._profile_card_input_digest(
                    with_match_a, avatar_url=AVATAR, emblem_url=BADGE_URL
                ),
                deadlock_cog._profile_card_input_digest(
                    with_match_b, avatar_url=AVATAR, emblem_url=BADGE_URL
                ),
            )
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=with_match_a,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 5)
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=with_match_b,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 6)

            # Change matches_last_30d only
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=deadlock_cog.ProfileCardData(
                    **{**with_match_b.__dict__, "matches_last_30d": 42}
                ),
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            self.assertEqual(direct_calls, 7)

    async def test_profile_card_failed_image_download_is_not_cached(self) -> None:
        render_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            tag = b"with-avatar" if avatar_png is not None else b"fallback"
            return b"\x89PNG\r\n\x1a\n" + tag + bytes(12_000)

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                if self._payload:
                    yield self._payload

        class _FakeResp:
            headers: dict[str, str] = {}

            def __init__(self, status: int, payload: bytes = b"") -> None:
                self.status = status
                self.content = _FakeContent(payload)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FlakyImageSession:
            closed = False

            def __init__(self) -> None:
                self.avatar_attempts = 0

            def get(self, url, *, timeout=None, allow_redirects=True):
                if url == AVATAR:
                    self.avatar_attempts += 1
                    if self.avatar_attempts == 1:
                        return _FakeResp(503)
                return _FakeResp(200, b"\x89PNG\r\n\x1a\n1234")

        cog = Deadlock.__new__(Deadlock)
        cog._image_session = _FlakyImageSession()
        card_data = deadlock_cog.ProfileCardData(player_name="Seven", account_id=408107262)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render):
            first = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=card_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            second = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=card_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            third = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=card_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )

        self.assertEqual(render_calls, 2)
        self.assertIn(b"fallback", first)
        self.assertIn(b"with-avatar", second)
        self.assertEqual(second, third)

    async def test_profile_card_concurrent_failed_image_download_shares_single_render(self) -> None:
        render_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            tag = b"with-avatar" if avatar_png is not None else b"fallback"
            return b"\x89PNG\r\n\x1a\n" + tag + bytes(12_000)

        avatar_fetch_started = asyncio.Event()
        release_avatar_fetch = asyncio.Event()

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                if self._payload:
                    yield self._payload

        class _GatedFailResp:
            status = 503
            headers: dict[str, str] = {}

            def __init__(self) -> None:
                self.content = _FakeContent(b"")

            async def __aenter__(self):
                avatar_fetch_started.set()
                await release_avatar_fetch.wait()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _OkResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self, payload: bytes) -> None:
                self.content = _FakeContent(payload)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FlakyConcurrentImageSession:
            closed = False

            def __init__(self) -> None:
                self.avatar_attempts = 0

            def get(self, url, *, timeout=None, allow_redirects=True):
                if url == AVATAR:
                    self.avatar_attempts += 1
                    if self.avatar_attempts == 1:
                        return _GatedFailResp()
                return _OkResp(b"\x89PNG\r\n\x1a\n1234")

        cog = Deadlock.__new__(Deadlock)
        session = _FlakyConcurrentImageSession()
        cog._image_session = session
        card_data = deadlock_cog.ProfileCardData(player_name="Seven", account_id=408107262)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render):
            first_task = asyncio.create_task(
                cog._get_profile_card_png(
                    account_id=408107262,
                    season_id=2,
                    card_data=card_data,
                    avatar_url=AVATAR,
                    emblem_url=BADGE_URL,
                )
            )
            await avatar_fetch_started.wait()
            second_task = asyncio.create_task(
                cog._get_profile_card_png(
                    account_id=408107262,
                    season_id=2,
                    card_data=card_data,
                    avatar_url=AVATAR,
                    emblem_url=BADGE_URL,
                )
            )
            await asyncio.sleep(0)
            release_avatar_fetch.set()
            first, second = await asyncio.gather(first_task, second_task)

            self.assertEqual(render_calls, 1)
            self.assertEqual(session.avatar_attempts, 1)
            self.assertEqual(first, second)
            self.assertIn(b"fallback", first)
            self.assertEqual(len(deadlock_cog._profile_card_cache), 0)
            self.assertEqual(len(deadlock_cog._profile_card_inflight), 0)

            third = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=card_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )

        self.assertEqual(render_calls, 2)
        self.assertEqual(session.avatar_attempts, 2)
        self.assertIn(b"with-avatar", third)
        self.assertEqual(len(deadlock_cog._profile_card_cache), 1)

    async def test_profile_card_concurrent_renderer_failure_runs_once(self) -> None:
        render_calls = 0

        def flaky_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            if render_calls == 1:
                raise RuntimeError("transient render failure")
            return b"\x89PNG\r\n\x1a\nrecovered" + bytes(12_000)

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                if self._payload:
                    yield self._payload

        class _GatedOkResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self, gate: bool) -> None:
                self._gate = gate
                self.content = _FakeContent(b"\x89PNG\r\n\x1a\n1234")

            async def __aenter__(self):
                if self._gate:
                    fetch_started.set()
                    await release_fetch.wait()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _GatedImageSession:
            closed = False

            def __init__(self) -> None:
                self.avatar_attempts = 0

            def get(self, url, *, timeout=None, allow_redirects=True):
                if url == AVATAR:
                    self.avatar_attempts += 1
                    return _GatedOkResp(gate=self.avatar_attempts == 1)
                return _GatedOkResp(gate=False)

        cog = Deadlock.__new__(Deadlock)
        cog._image_session = _GatedImageSession()
        card_data = deadlock_cog.ProfileCardData(player_name="Seven", account_id=408107262)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=flaky_render):
            first_task = asyncio.create_task(
                cog._get_profile_card_png(
                    account_id=408107262,
                    season_id=2,
                    card_data=card_data,
                    avatar_url=AVATAR,
                    emblem_url=BADGE_URL,
                )
            )
            await fetch_started.wait()
            second_task = asyncio.create_task(
                cog._get_profile_card_png(
                    account_id=408107262,
                    season_id=2,
                    card_data=card_data,
                    avatar_url=AVATAR,
                    emblem_url=BADGE_URL,
                )
            )
            await asyncio.sleep(0)
            release_fetch.set()
            results = await asyncio.gather(first_task, second_task, return_exceptions=True)

            self.assertEqual(render_calls, 1)
            self.assertTrue(all(isinstance(res, RuntimeError) for res in results))
            self.assertEqual(len(deadlock_cog._profile_card_cache), 0)
            self.assertEqual(len(deadlock_cog._profile_card_inflight), 0)

            recovered = await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=card_data,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )

        self.assertEqual(render_calls, 2)
        self.assertIn(b"recovered", recovered)
        self.assertEqual(len(deadlock_cog._profile_card_cache), 1)

    async def test_profile_card_cache_expires_after_ttl(self) -> None:
        now_mono = 1000.0
        render_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            return b"\x89PNG\r\n\x1a\n" + f"render-{render_calls}".encode("ascii") + bytes(12_000)

        fake_time = types.SimpleNamespace(
            monotonic=lambda: now_mono,
            time=deadlock_cog.time.time,
        )
        with (
            mock.patch.object(deadlock_cog, "time", fake_time),
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render),
        ):
            first = await self._invoke_profile(RANKED)
            now_mono += CACHE_TTL_PROFILE_CARD_S - 1.0
            second = await self._invoke_profile(RANKED)
            now_mono += 2.0  # past TTL
            third = await self._invoke_profile(RANKED)

        self.assertEqual(render_calls, 2)
        first_png = first.followup.files[0].fp.read()
        second_png = second.followup.files[0].fp.read()
        third_png = third.followup.files[0].fp.read()
        self.assertEqual(first_png, second_png)
        self.assertNotEqual(first_png, third_png)

    async def test_profile_upload_http_exception_falls_back_to_embed_without_file(self) -> None:
        secret_player = "SensitiveUploadPlayer"
        secret_detail = "secret-discord-upload-error-payload"
        attempts: list[tuple[bool, bool, str | None]] = []

        class _FailingUploadFollowup(_FakeFollowup):
            async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                attempts.append(
                    (
                        file is not None,
                        embed is not None,
                        embed.image.url if embed is not None else None,
                    )
                )
                if file is not None:
                    raise discord.HTTPException(
                        types.SimpleNamespace(status=413, reason="Payload Too Large"),
                        secret_detail,
                    )
                await super().send(
                    content,
                    embed=embed,
                    file=file,
                    allowed_mentions=allowed_mentions,
                )

        cog = Deadlock.__new__(Deadlock)

        async def player_rank(account_id):
            return RANKED

        async def match_history(account_id):
            return []

        async def ranks():
            return RANKS

        async def heroes():
            return list(HEROES)

        async def ranked_seasons():
            return DEFAULT_SEASONS

        async def rank_distribution():
            return DEFAULT_DISTRIBUTION

        async def steam_metadata(account_id):
            return (secret_player, 7, AVATAR)

        cog._fetch_player_rank = player_rank
        cog._fetch_match_history = match_history
        cog._get_ranks = ranks
        cog._get_heroes = heroes
        cog._get_ranked_seasons = ranked_seasons
        cog._get_rank_distribution = rank_distribution
        cog._fetch_steam_metadata = steam_metadata
        cog._utc_now = lambda: FIXED_NOW

        interaction = _FakeInteraction()
        interaction.followup = _FailingUploadFollowup()

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            await cog.profile.callback(cog, interaction, "408107262")

        self.assertEqual(
            attempts,
            [
                (True, False, None),
                (False, True, None),
            ],
        )
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(interaction.edited_original_responses, [])
        expected_embed = await self._baseline_embed_without_card(
            RANKED,
            persona=secret_player,
            query="408107262",
        )
        embed = interaction.followup.embeds[0]
        self.assertIsNone(embed.image.url)
        self.assertNotIn("image", embed.to_dict())
        self.assertEqual(embed.author.name, secret_player)
        self.assertEqual(embed.to_dict(), expected_embed)

        joined_logs = "\n".join(captured.output)
        self.assertIn("408107262", joined_logs)
        self.assertIn("HTTPException", joined_logs)
        self.assertNotIn(secret_detail, joined_logs)
        self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_transport_errors_log_without_resending(self) -> None:
        secret_player = "SensitiveTransportPlayer"
        secret_detail = "secret-transport-error-payload"
        failures = [
            ConnectionResetError(secret_detail),
            asyncio.TimeoutError(secret_detail),
            OSError(secret_detail),
            aiohttp.ServerDisconnectedError(secret_detail),
        ]

        for exc in failures:
            with self.subTest(error_class=type(exc).__name__):
                deadlock_cog._profile_card_cache.clear()
                attempts: list[tuple[bool, bool]] = []

                class _FailingUploadFollowup(_FakeFollowup):
                    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                        attempts.append((file is not None, embed is not None))
                        if file is not None:
                            raise exc
                        await super().send(
                            content,
                            embed=embed,
                            file=file,
                            allowed_mentions=allowed_mentions,
                        )

                cog = Deadlock.__new__(Deadlock)

                async def player_rank(account_id):
                    return RANKED

                async def match_history(account_id):
                    return []

                async def ranks():
                    return RANKS

                async def heroes():
                    return list(HEROES)

                async def ranked_seasons():
                    return DEFAULT_SEASONS

                async def rank_distribution():
                    return DEFAULT_DISTRIBUTION

                async def steam_metadata(account_id):
                    return (secret_player, 7, AVATAR)

                cog._fetch_player_rank = player_rank
                cog._fetch_match_history = match_history
                cog._get_ranks = ranks
                cog._get_heroes = heroes
                cog._get_ranked_seasons = ranked_seasons
                cog._get_rank_distribution = rank_distribution
                cog._fetch_steam_metadata = steam_metadata
                cog._utc_now = lambda: FIXED_NOW

                interaction = _FakeInteraction()
                interaction.followup = _FailingUploadFollowup()

                with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
                    await cog.profile.callback(cog, interaction, "408107262")

                self.assertEqual(
                    attempts,
                    [
                        (True, False),
                    ],
                )
                self.assertEqual(interaction.followup.embeds, [])
                self.assertEqual(interaction.followup.files, [])

                joined_logs = "\n".join(captured.output)
                self.assertIn("408107262", joined_logs)
                self.assertIn(type(exc).__name__, joined_logs)
                self.assertNotIn(secret_detail, joined_logs)
                self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_connector_error_falls_back_to_embed_without_file(self) -> None:
        secret_player = "SensitiveConnectorPlayer"
        secret_detail = "secret-connector-error-payload"
        attempts: list[tuple[bool, bool, str | None]] = []
        conn_key = ConnectionKey("discord.com", 443, True, True, None, None, None)
        exc = aiohttp.ClientConnectorError(conn_key, OSError(111, secret_detail))

        class _FailingUploadFollowup(_FakeFollowup):
            async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                attempts.append(
                    (
                        file is not None,
                        embed is not None,
                        embed.image.url if embed is not None else None,
                    )
                )
                if file is not None:
                    raise exc
                await super().send(
                    content,
                    embed=embed,
                    file=file,
                    allowed_mentions=allowed_mentions,
                )

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            interaction = await self._invoke_profile(
                RANKED,
                persona=secret_player,
                query="408107262",
                followup=_FailingUploadFollowup(),
            )

        self.assertEqual(
            attempts,
            [
                (True, False, None),
                (False, True, None),
            ],
        )
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(interaction.edited_original_responses, [])
        expected_embed = await self._baseline_embed_without_card(
            RANKED,
            persona=secret_player,
            query="408107262",
        )
        embed = interaction.followup.embeds[0]
        self.assertIsNone(embed.image.url)
        self.assertNotIn("image", embed.to_dict())
        self.assertEqual(embed.author.name, secret_player)
        self.assertEqual(embed.to_dict(), expected_embed)

        joined_logs = "\n".join(captured.output)
        self.assertIn("408107262", joined_logs)
        self.assertIn("ClientConnectorError", joined_logs)
        self.assertNotIn(secret_detail, joined_logs)
        self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_timeout_logs_without_resending(self) -> None:
        secret_player = "SensitiveTimeoutPlayer"
        secret_detail = "secret-timeout-error-payload"
        timeouts: list[Exception] = [
            asyncio.TimeoutError(secret_detail),
            aiohttp.ServerTimeoutError(secret_detail),
        ]

        for exc in timeouts:
            with self.subTest(error_class=type(exc).__name__):
                deadlock_cog._profile_card_cache.clear()
                attempts: list[tuple[bool, bool]] = []

                class _FailingUploadFollowup(_FakeFollowup):
                    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                        attempts.append((file is not None, embed is not None))
                        if file is not None:
                            raise exc
                        await super().send(
                            content,
                            embed=embed,
                            file=file,
                            allowed_mentions=allowed_mentions,
                        )

                with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
                    interaction = await self._invoke_profile(
                        RANKED,
                        persona=secret_player,
                        query="408107262",
                        followup=_FailingUploadFollowup(),
                    )

                self.assertEqual(
                    attempts,
                    [
                        (True, False),
                    ],
                )
                self.assertEqual(interaction.followup.embeds, [])
                self.assertEqual(interaction.followup.files, [])

                joined_logs = "\n".join(captured.output)
                self.assertIn("408107262", joined_logs)
                self.assertIn(type(exc).__name__, joined_logs)
                self.assertNotIn(secret_detail, joined_logs)
                self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_discord_server_error_logs_without_resending(self) -> None:
        secret_player = "SensitiveServerErrorPlayer"
        secret_detail = "secret-discord-5xx-payload"
        attempts: list[tuple[bool, bool]] = []
        exc = discord.DiscordServerError(
            types.SimpleNamespace(status=503, reason="Service Unavailable"),
            secret_detail,
        )

        class _FailingUploadFollowup(_FakeFollowup):
            async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                attempts.append((file is not None, embed is not None))
                if file is not None:
                    raise exc
                await super().send(
                    content,
                    embed=embed,
                    file=file,
                    allowed_mentions=allowed_mentions,
                )

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            interaction = await self._invoke_profile(
                RANKED,
                persona=secret_player,
                query="408107262",
                followup=_FailingUploadFollowup(),
            )

        self.assertEqual(
            attempts,
            [
                (True, False),
            ],
        )
        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(interaction.followup.files, [])

        joined_logs = "\n".join(captured.output)
        self.assertIn("408107262", joined_logs)
        self.assertIn("DiscordServerError", joined_logs)
        self.assertNotIn(secret_detail, joined_logs)
        self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_ambiguous_failure_edits_empty_placeholder_without_attachments(
        self,
    ) -> None:
        secret_player = "SensitiveAmbiguousEmptyPlayer"
        secret_detail = "secret-ambiguous-empty-payload"
        failures: list[Exception] = [
            discord.DiscordServerError(
                types.SimpleNamespace(status=503, reason="Service Unavailable"),
                secret_detail,
            ),
            asyncio.TimeoutError(secret_detail),
            aiohttp.ServerDisconnectedError(secret_detail),
            aiohttp.ServerTimeoutError(secret_detail),
            OSError(secret_detail),
        ]

        for exc in failures:
            with self.subTest(error_class=type(exc).__name__):
                deadlock_cog._profile_card_cache.clear()
                attempts: list[tuple[bool, bool]] = []

                class _FailingUploadFollowup(_FakeFollowup):
                    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                        attempts.append((file is not None, embed is not None))
                        if file is not None:
                            raise exc
                        await super().send(
                            content,
                            embed=embed,
                            file=file,
                            allowed_mentions=allowed_mentions,
                        )

                with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
                    interaction = await self._invoke_profile(
                        RANKED,
                        persona=secret_player,
                        query="408107262",
                        followup=_FailingUploadFollowup(),
                        original_response_message=_FakeOriginalResponse(embeds=[], attachments=[]),
                    )

                self.assertEqual(attempts, [(True, False)])
                self.assertEqual(interaction.followup.embeds, [])
                self.assertEqual(interaction.followup.files, [])
                self.assertEqual(interaction.original_response_calls, 1)
                self.assertEqual(len(interaction.edited_original_responses), 1)
                edit_call = interaction.edited_original_responses[0]
                self.assertEqual(edit_call["attachments"], [])
                expected_embed = await self._baseline_embed_without_card(
                    RANKED,
                    persona=secret_player,
                    query="408107262",
                )
                edited_embed = edit_call["embed"]
                self.assertIsInstance(edited_embed, discord.Embed)
                assert isinstance(edited_embed, discord.Embed)
                self.assertIsNone(edited_embed.image.url)
                self.assertNotIn("image", edited_embed.to_dict())
                self.assertEqual(edited_embed.author.name, secret_player)
                self.assertEqual(edited_embed.to_dict(), expected_embed)

                joined_logs = "\n".join(captured.output)
                self.assertIn("408107262", joined_logs)
                self.assertIn(type(exc).__name__, joined_logs)
                self.assertNotIn(secret_detail, joined_logs)
                self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_ambiguous_failure_skips_edit_when_original_already_has_card(
        self,
    ) -> None:
        secret_player = "SensitiveAmbiguousDeliveredPlayer"
        secret_detail = "secret-ambiguous-delivered-payload"
        failures: list[Exception] = [
            discord.DiscordServerError(
                types.SimpleNamespace(status=503, reason="Service Unavailable"),
                secret_detail,
            ),
            asyncio.TimeoutError(secret_detail),
            aiohttp.ServerDisconnectedError(secret_detail),
            aiohttp.ServerTimeoutError(secret_detail),
            OSError(secret_detail),
        ]

        delivered_attachment = types.SimpleNamespace(filename="profile.png")

        for exc in failures:
            with self.subTest(error_class=type(exc).__name__):
                deadlock_cog._profile_card_cache.clear()
                attempts: list[tuple[bool, bool]] = []

                class _FailingUploadFollowup(_FakeFollowup):
                    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                        attempts.append((file is not None, embed is not None))
                        if file is not None:
                            raise exc
                        await super().send(
                            content,
                            embed=embed,
                            file=file,
                            allowed_mentions=allowed_mentions,
                        )

                with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
                    interaction = await self._invoke_profile(
                        RANKED,
                        persona=secret_player,
                        query="408107262",
                        followup=_FailingUploadFollowup(),
                        original_response_message=_FakeOriginalResponse(
                            embeds=[],
                            attachments=[delivered_attachment],
                        ),
                    )

                self.assertEqual(attempts, [(True, False)])
                self.assertEqual(interaction.followup.embeds, [])
                self.assertEqual(interaction.followup.files, [])
                self.assertEqual(interaction.original_response_calls, 1)
                self.assertEqual(interaction.edited_original_responses, [])

                joined_logs = "\n".join(captured.output)
                self.assertIn("408107262", joined_logs)
                self.assertIn(type(exc).__name__, joined_logs)
                self.assertNotIn(secret_detail, joined_logs)
                self.assertNotIn(secret_player, joined_logs)

    async def test_profile_upload_ambiguous_failure_logs_and_stops_when_recovery_fails(
        self,
    ) -> None:
        secret_player = "SensitiveRecoveryFailurePlayer"
        secret_detail = "secret-recovery-error-payload"
        upload_exc = asyncio.TimeoutError(secret_detail)
        recovery_exc = discord.HTTPException(
            types.SimpleNamespace(status=500, reason="Internal Server Error"),
            secret_detail,
        )

        for stage in ("fetch", "edit"):
            with self.subTest(stage=stage):
                deadlock_cog._profile_card_cache.clear()
                attempts: list[tuple[bool, bool]] = []

                class _FailingUploadFollowup(_FakeFollowup):
                    async def send(self, content=None, *, embed=None, file=None, allowed_mentions=None):
                        attempts.append((file is not None, embed is not None))
                        if file is not None:
                            raise upload_exc
                        await super().send(
                            content,
                            embed=embed,
                            file=file,
                            allowed_mentions=allowed_mentions,
                        )

                with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
                    interaction = await self._invoke_profile(
                        RANKED,
                        persona=secret_player,
                        query="408107262",
                        followup=_FailingUploadFollowup(),
                        original_response_error=recovery_exc if stage == "fetch" else None,
                        edit_original_response_error=recovery_exc if stage == "edit" else None,
                    )

                self.assertEqual(attempts, [(True, False)])
                self.assertEqual(interaction.followup.embeds, [])
                self.assertEqual(interaction.followup.files, [])
                self.assertEqual(interaction.original_response_calls, 1)

                joined_logs = "\n".join(captured.output)
                self.assertIn("408107262", joined_logs)
                self.assertIn(f"stage={stage}", joined_logs)
                self.assertIn("HTTPException", joined_logs)
                self.assertNotIn(secret_detail, joined_logs)
                self.assertNotIn(secret_player, joined_logs)

    async def test_profile_passes_ranked_coverage_to_card_renderer(self) -> None:
        captured: list[deadlock_cog.ProfileCardData] = []
        real_render = deadlock_cog.render_profile_card

        def capturing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            partial_interaction = await self._invoke_profile(
                RANKED,
                history=[_make_match(801, start_time=SEASON_START + 500, outcome=PLAYER_OUTCOME_WIN)],
            )
            complete_interaction = await self._invoke_profile(
                RANKED,
                history=[
                    _make_match(800, start_time=SEASON_START, outcome=PLAYER_OUTCOME_LOSS),
                    _make_match(801, start_time=SEASON_START + 500, outcome=PLAYER_OUTCOME_WIN),
                ],
            )
            empty_interaction = await self._invoke_profile(RANKED, history=[])

        self.assertEqual([d.ranked_coverage for d in captured], ["partial", "complete", "unavailable"])
        for interaction in (partial_interaction, complete_interaction, empty_interaction):
            self.assertEqual(interaction.followup.embeds, [])
            self.assertEqual(len(interaction.followup.files), 1)
        self.assertIsNone(captured[2].ranked_wins)
        self.assertIsNone(captured[2].ranked_losses)

    async def test_profile_passes_recent_matches_and_30d_count_to_card_renderer(self) -> None:
        captured: list[deadlock_cog.ProfileCardData] = []
        real_render = deadlock_cog.render_profile_card

        def capturing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        history = [
            _make_match(
                901,
                start_time=SEASON_START + 100,
                hero_id=6,
                outcome=PLAYER_OUTCOME_WIN,
                kills=1,
                deaths=2,
                assists=3,
                net_worth=10_000,
                duration_s=1_000,
            ),
            _make_match(
                902,
                start_time=SEASON_START + 200,
                game_mode=99,
                match_mode=MATCH_MODE_RANKED,
                hero_id=5,
                outcome=PLAYER_OUTCOME_LOSS,
                kills=2,
                deaths=5,
                assists=4,
                net_worth=18_000,
                duration_s=1_200,
            ),
            {
                "match_id": 903,
                "start_time": SEASON_START + 300,
                "hero_id": None,
                "player_team": 0,
                "match_result": None,
                "player_kills": None,
                "player_deaths": 4,
                "player_assists": 6,
                "net_worth": None,
                "match_duration_s": None,
            },
            _make_match(
                904,
                start_time=SEASON_START + 400,
                game_mode=GAME_MODE_STREET_BRAWL,
                match_mode=MATCH_MODE_UNRANKED,
                hero_id=99,
                outcome=PLAYER_OUTCOME_WIN,
                kills=9,
                deaths=2,
                assists=11,
                net_worth=35_000,
                duration_s=1_900,
            ),
            _make_match(
                905,
                start_time=SEASON_START + 500,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_UNRANKED,
                hero_id=2,
                outcome=PLAYER_OUTCOME_LOSS,
                kills=3,
                deaths=7,
                assists=6,
                net_worth=28_000,
                duration_s=2_100,
            ),
            _make_match(
                906,
                start_time=SEASON_START + 600,
                game_mode=GAME_MODE_NORMAL,
                match_mode=MATCH_MODE_RANKED,
                hero_id=1,
                outcome=PLAYER_OUTCOME_WIN,
                kills=12,
                deaths=1,
                assists=9,
                net_worth=41_500,
                duration_s=1_865,
            ),
        ]

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            interaction = await self._invoke_profile(
                RANKED,
                matches_30d=89,
                history=[history[2], history[5], history[0], history[4], history[1], history[3]],
            )

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(captured), 1)
        card_data = captured[0]
        self.assertEqual(card_data.matches_last_30d, 89)
        self.assertEqual(
            card_data.recent_matches,
            (
                deadlock_cog.RecentMatch("Seven", True, 12, 1, 9, 41_500, 1_865, mode_initial="R"),
                deadlock_cog.RecentMatch("Infernus", False, 3, 7, 6, 28_000, 2_100, mode_initial="S"),
                deadlock_cog.RecentMatch("Hero #99", True, 9, 2, 11, 35_000, 1_900, mode_initial="B"),
                deadlock_cog.RecentMatch("unknown", None, None, 4, 6, None, None, mode_initial="?"),
                deadlock_cog.RecentMatch("Wraith", False, 2, 5, 4, 18_000, 1_200, mode_initial="?"),
            ),
        )

    def test_profile_match_mode_initial_mapping(self) -> None:
        self.assertEqual(
            deadlock_cog._profile_match_mode_initial(GAME_MODE_STREET_BRAWL, MATCH_MODE_UNRANKED),
            "B",
        )
        self.assertEqual(
            deadlock_cog._profile_match_mode_initial(GAME_MODE_STREET_BRAWL, MATCH_MODE_RANKED),
            "B",
        )
        self.assertEqual(
            deadlock_cog._profile_match_mode_initial(GAME_MODE_STREET_BRAWL, None),
            "B",
        )
        self.assertEqual(
            deadlock_cog._profile_match_mode_initial(GAME_MODE_NORMAL, MATCH_MODE_RANKED),
            "R",
        )
        self.assertEqual(
            deadlock_cog._profile_match_mode_initial(GAME_MODE_NORMAL, MATCH_MODE_UNRANKED),
            "S",
        )
        for game_mode, match_mode in (
            (GAME_MODE_NORMAL, None),
            (GAME_MODE_NORMAL, 99),
            (GAME_MODE_NORMAL, True),
            (None, MATCH_MODE_RANKED),
            (99, MATCH_MODE_UNRANKED),
            (True, MATCH_MODE_UNRANKED),
        ):
            self.assertEqual(
                deadlock_cog._profile_match_mode_initial(game_mode, match_mode),
                "?",
                msg=f"game_mode={game_mode!r}, match_mode={match_mode!r}",
            )

    def test_profile_card_digest_changes_when_mode_initial_changes(self) -> None:
        match_r = deadlock_cog.RecentMatch("Seven", True, 10, 2, 8, 32_000, 1_800, mode_initial="R")
        match_s = deadlock_cog.RecentMatch("Seven", True, 10, 2, 8, 32_000, 1_800, mode_initial="S")
        data_r = deadlock_cog.ProfileCardData(
            player_name="Seven", account_id=408107262, recent_matches=(match_r,)
        )
        data_s = deadlock_cog.ProfileCardData(
            player_name="Seven", account_id=408107262, recent_matches=(match_s,)
        )
        self.assertNotEqual(
            deadlock_cog._profile_card_input_digest(data_r, avatar_url=AVATAR, emblem_url=BADGE_URL),
            deadlock_cog._profile_card_input_digest(data_s, avatar_url=AVATAR, emblem_url=BADGE_URL),
        )

    async def test_profile_passes_ordered_api_tier_labels_to_card_renderer(self) -> None:
        captured_data = None
        real_render = deadlock_cog.render_profile_card

        def capturing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal captured_data
            captured_data = data
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        unsorted_ranks = {
            9: {"name": "CustomNine"},
            7: {"name": "CustomSeven"},
            8: {"name": "CustomEight", "images": {"large_subrank1": BADGE_URL}},
        }
        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            await self._invoke_profile(RANKED, ranks_map=unsorted_ranks)

        self.assertIsNotNone(captured_data)
        assert captured_data is not None
        self.assertEqual(
            list(captured_data.tier_labels.items()),
            [(7, "CustomSeven"), (8, "CustomEight"), (9, "CustomNine")],
        )

    async def test_profile_renderer_error_falls_back_to_embed_without_file(self) -> None:
        secret_player = "SensitivePlayerName"
        secret_detail = "internal-renderer-stack-secret"

        def failing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            raise RuntimeError(secret_detail)

        with (
            mock.patch.object(deadlock_cog, "render_profile_card", side_effect=failing_render),
            self.assertLogs("modules.deadlock.cog", level="WARNING") as captured,
        ):
            interaction = await self._invoke_profile(
                RANKED,
                persona=secret_player,
                query="408107262",
            )

        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(interaction.edited_original_responses, [])
        expected_embed = await self._baseline_embed_without_card(
            RANKED,
            persona=secret_player,
            query="408107262",
        )
        embed = interaction.followup.embeds[0]
        self.assertIsNone(embed.image.url)
        self.assertNotIn("image", embed.to_dict())
        self.assertEqual(embed.author.name, secret_player)
        self.assertEqual(embed.to_dict(), expected_embed)

        joined_logs = "\n".join(captured.output)
        self.assertIn("408107262", joined_logs)
        self.assertIn("RuntimeError", joined_logs)
        self.assertNotIn(secret_detail, joined_logs)
        self.assertNotIn(secret_player, joined_logs)

    async def test_fetch_image_bytes_enforces_allowlist_and_size_limit(self) -> None:
        cog = Deadlock.__new__(Deadlock)

        class _FakeContent:
            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = chunks

            async def iter_chunked(self, size: int):
                for chunk in self._chunks:
                    yield chunk

        class _FakeResp:
            def __init__(self, status: int, chunks: list[bytes], headers: dict[str, str] | None = None):
                self.status = status
                self.content = _FakeContent(chunks)
                self.headers = headers or {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FakeSession:
            closed = False

            def __init__(self, resp: _FakeResp, headers: dict[str, str] | None = None) -> None:
                self.resp = resp
                self.headers = headers or {}
                self.calls: list[tuple[str, bool]] = []

            def get(self, url, *, timeout=None, allow_redirects=True):
                self.calls.append((url, allow_redirects))
                return self.resp

        # Oversized streamed response rejected with redirects disabled
        oversized = _FakeSession(_FakeResp(200, [b"a" * (CARD_IMAGE_MAX_BYTES + 1)]))
        cog._image_session = oversized
        self.assertIsNone(
            await cog._fetch_image_bytes(AVATAR, allow_steam_avatar=True)
        )
        self.assertEqual(oversized.calls, [(AVATAR, False)])

        # Redirect response rejected with redirects disabled
        redirect = _FakeSession(_FakeResp(302, [], headers={"Location": "https://evil.example/x"}))
        cog._image_session = redirect
        self.assertIsNone(
            await cog._fetch_image_bytes(AVATAR, allow_steam_avatar=True)
        )
        self.assertEqual(redirect.calls, [(AVATAR, False)])

        # Disallowed host rejected without hitting session
        valid = _FakeSession(_FakeResp(200, [b"\x89PNG\r\n\x1a\n1234"]))
        cog._image_session = valid
        self.assertIsNone(
            await cog._fetch_image_bytes("https://evil.example/avatar.png", allow_steam_avatar=True)
        )
        self.assertEqual(valid.calls, [])

        # Allowed host within cap succeeds with allow_redirects=False
        self.assertEqual(
            await cog._fetch_image_bytes(BADGE_URL, allowed_hosts=deadlock_cog._RANK_IMAGE_HOSTS),
            b"\x89PNG\r\n\x1a\n1234",
        )
        self.assertEqual(valid.calls, [(BADGE_URL, False)])

    async def test_image_requests_use_unkeyed_image_session_not_keyed_session(self) -> None:
        # 1. Verify cog_load puts X-API-KEY only on self.session and never on self._image_session
        loaded_cog = Deadlock(bot=mock.MagicMock())
        with mock.patch.dict(os.environ, {"DEADLOCK_API_KEY": "secret-deadlock-key"}):
            await loaded_cog.cog_load()
            try:
                self.assertIsNotNone(loaded_cog.session)
                self.assertIsNotNone(loaded_cog._image_session)
                assert loaded_cog.session is not None
                assert loaded_cog._image_session is not None
                self.assertEqual(loaded_cog.session.headers.get("X-API-KEY"), "secret-deadlock-key")
                image_header_keys = {k.casefold() for k in loaded_cog._image_session.headers}
                self.assertNotIn("x-api-key", image_header_keys)
            finally:
                await loaded_cog.cog_unload()

        # 2. Verify avatar and emblem fetches during card rendering use only _image_session
        class _FakeContent:
            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = chunks

            async def iter_chunked(self, size: int):
                for chunk in self._chunks:
                    yield chunk

        class _FakeResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self, payload: bytes) -> None:
                self.content = _FakeContent([payload])

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _RecordingSession:
            closed = False

            def __init__(self, headers: dict[str, str], *, fail_on_get: bool = False) -> None:
                self.headers = headers
                self.fail_on_get = fail_on_get
                self.calls: list[tuple[str, bool]] = []

            def get(self, url, *, timeout=None, allow_redirects=True):
                self.calls.append((url, allow_redirects))
                if self.fail_on_get:
                    raise AssertionError("Keyed session must never be used for image downloads")
                return _FakeResp(b"\x89PNG\r\n\x1a\n1234")

        cog = Deadlock.__new__(Deadlock)
        keyed_session = _RecordingSession({"X-API-KEY": "secret-deadlock-key"}, fail_on_get=True)
        image_session = _RecordingSession({"User-Agent": "aibot-deadlock-cog/1.0"})
        cog.session = keyed_session
        cog._image_session = image_session

        card_data = deadlock_cog.ProfileCardData(player_name="Seven", account_id=408107262)
        await cog._get_profile_card_png(
            account_id=408107262,
            season_id=2,
            card_data=card_data,
            avatar_url=AVATAR,
            emblem_url=BADGE_URL,
        )

        self.assertEqual(keyed_session.calls, [])
        self.assertEqual(
            sorted(image_session.calls),
            sorted([(AVATAR, False), (BADGE_URL, False)]),
        )
        self.assertNotIn("x-api-key", {k.casefold() for k in image_session.headers})

        # 3. Verify _fetch_image_bytes never falls back to keyed self.session when _image_session is None
        cog._image_session = None
        self.assertIsNone(await cog._fetch_image_bytes(AVATAR, allow_steam_avatar=True))
        self.assertIsNone(
            await cog._fetch_image_bytes(BADGE_URL, allowed_hosts=deadlock_cog._RANK_IMAGE_HOSTS)
        )
        self.assertEqual(keyed_session.calls, [])

    async def test_profile_fetches_five_hero_icons_via_image_session_with_allowlist_and_404_fallback(
        self,
    ) -> None:
        icon_urls = {
            hero_id: f"https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/hero{hero_id}_sm.png"
            for hero_id in range(1, 7)
        }
        heroes_with_icons = [
            {"id": hero_id, "name": f"Hero{hero_id}", "images": {"icon_image_small": url}}
            for hero_id, url in icon_urls.items()
        ]
        # Newest 5 matches use heroes 1..5; oldest 6th match uses hero 6 (must not be fetched)
        history = [
            _make_match(700 + i, start_time=SEASON_START + i * 100, hero_id=7 - i)
            for i in range(1, 7)
        ]

        all_five_started = asyncio.Event()
        in_flight_icons: set[str] = set()

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                if self._payload:
                    yield self._payload

        class _ConcurrentIconResp:
            headers: dict[str, str] = {}

            def __init__(self, url: str, status: int, payload: bytes) -> None:
                self._url = url
                self.status = status
                self.content = _FakeContent(payload)

            async def __aenter__(self):
                if self._url in icon_urls.values():
                    in_flight_icons.add(self._url)
                    if len(in_flight_icons) == 5:
                        all_five_started.set()
                    await asyncio.wait_for(all_five_started.wait(), timeout=2.0)
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _RecordingSession:
            closed = False

            def __init__(self, headers: dict[str, str], *, fail_on_get: bool = False) -> None:
                self.headers = headers
                self.fail_on_get = fail_on_get
                self.calls: list[tuple[str, bool, float | None]] = []

            def get(self, url, *, timeout=None, allow_redirects=True):
                total = getattr(timeout, "total", None)
                self.calls.append((url, allow_redirects, total))
                if self.fail_on_get:
                    raise AssertionError("Keyed session must never be used for hero icons")
                if url == icon_urls[3]:
                    return _ConcurrentIconResp(url, 404, b"")
                return _ConcurrentIconResp(url, 200, b"\x89PNG\r\n\x1a\n" + url.encode("ascii"))

        keyed_session = _RecordingSession({"X-API-KEY": "secret-deadlock-key"}, fail_on_get=True)
        image_session = _RecordingSession({"User-Agent": "aibot-deadlock-cog/1.0"})
        captured_data: list[deadlock_cog.ProfileCardData] = []
        real_render = deadlock_cog.render_profile_card

        def capturing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured_data.append(data)
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            interaction = await self._invoke_profile(
                RANKED,
                history=history,
                heroes_list=heroes_with_icons,
                image_session=image_session,
                session=keyed_session,
            )

        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(keyed_session.calls, [])
        self.assertNotIn("x-api-key", {k.casefold() for k in image_session.headers})
        expected_urls = {AVATAR, BADGE_URL, *(icon_urls[i] for i in range(1, 6))}
        self.assertEqual({url for url, _, _ in image_session.calls}, expected_urls)
        self.assertNotIn(icon_urls[6], {url for url, _, _ in image_session.calls})
        for _, allow_redirects, total_timeout in image_session.calls:
            self.assertFalse(allow_redirects)
            self.assertEqual(total_timeout, CARD_IMAGE_TIMEOUT_S)

        self.assertEqual(len(captured_data), 1)
        rendered_matches = captured_data[0].recent_matches
        self.assertEqual(len(rendered_matches), 5)
        # Sorted newest-first: heroes 1, 2, 3, 4, 5
        self.assertEqual(
            [m.hero_icon_png for m in rendered_matches],
            [
                b"\x89PNG\r\n\x1a\n" + icon_urls[1].encode("ascii"),
                b"\x89PNG\r\n\x1a\n" + icon_urls[2].encode("ascii"),
                None,  # 404 leaves portrait None
                b"\x89PNG\r\n\x1a\n" + icon_urls[4].encode("ascii"),
                b"\x89PNG\r\n\x1a\n" + icon_urls[5].encode("ascii"),
            ],
        )

        # Disallowed host in heroes asset list is rejected before hitting _image_session
        deadlock_cog._profile_card_cache.clear()
        captured_data.clear()
        disallowed_url = "https://evil.example/hero1_sm.png"
        disallowed_heroes = [
            {"id": 1, "name": "Hero1", "images": {"icon_image_small": disallowed_url}},
        ]

        class _SimpleOkSession:
            closed = False
            headers = {"User-Agent": "aibot-deadlock-cog/1.0"}

            def __init__(self) -> None:
                self.urls: list[str] = []

            def get(self, url, *, timeout=None, allow_redirects=True):
                self.urls.append(url)
                return _ConcurrentIconResp(url, 200, b"\x89PNG\r\n\x1a\nok")

        allowlist_session = _SimpleOkSession()
        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            await self._invoke_profile(
                RANKED,
                history=[_make_match(799, start_time=SEASON_START + 900, hero_id=1)],
                heroes_list=disallowed_heroes,
                image_session=allowlist_session,
                session=keyed_session,
            )
        self.assertNotIn(disallowed_url, allowlist_session.urls)
        self.assertEqual(keyed_session.calls, [])
        self.assertIsNone(captured_data[0].recent_matches[0].hero_icon_png)

    async def test_profile_card_renders_when_one_icon_fetch_raises_unexpected_exception(
        self,
    ) -> None:
        icon_urls = {
            hero_id: f"https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/hero{hero_id}_sm.png"
            for hero_id in (1, 2, 3)
        }
        heroes_with_icons = [
            {"id": hero_id, "name": f"Hero{hero_id}", "images": {"icon_image_small": url}}
            for hero_id, url in icon_urls.items()
        ]
        # Newest-first order: heroes 1, 2, 3
        history = [
            _make_match(711, start_time=SEASON_START + 300, hero_id=1),
            _make_match(712, start_time=SEASON_START + 200, hero_id=2),
            _make_match(713, start_time=SEASON_START + 100, hero_id=3),
        ]

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                yield self._payload

        class _OkResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self, payload: bytes) -> None:
                self.content = _FakeContent(payload)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _ExplodingResp:
            async def __aenter__(self):
                raise RuntimeError("unexpected non-ClientError icon failure")

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _PartiallyFailingSession:
            closed = False
            headers = {"User-Agent": "aibot-deadlock-cog/1.0"}

            def get(self, url, *, timeout=None, allow_redirects=True):
                if url == icon_urls[2]:
                    return _ExplodingResp()
                return _OkResp(b"\x89PNG\r\n\x1a\n" + url.encode("ascii"))

        captured: list[tuple[deadlock_cog.ProfileCardData, bytes | None, bytes | None]] = []
        real_render = deadlock_cog.render_profile_card

        def capturing_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            captured.append((data, avatar_png, emblem_png))
            return real_render(data, avatar_png=avatar_png, emblem_png=emblem_png, theme=theme)

        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_render):
            interaction = await self._invoke_profile(
                RANKED,
                history=history,
                heroes_list=heroes_with_icons,
                image_session=_PartiallyFailingSession(),
            )

        self.assertEqual(interaction.followup.embeds, [])
        self.assertEqual(len(interaction.followup.files), 1)
        self.assertEqual(len(captured), 1)
        card_data, avatar_png, emblem_png = captured[0]
        self.assertEqual(avatar_png, b"\x89PNG\r\n\x1a\n" + AVATAR.encode("ascii"))
        self.assertEqual(emblem_png, b"\x89PNG\r\n\x1a\n" + BADGE_URL.encode("ascii"))
        self.assertEqual(
            [m.hero_icon_png for m in card_data.recent_matches],
            [
                b"\x89PNG\r\n\x1a\n" + icon_urls[1].encode("ascii"),
                None,
                b"\x89PNG\r\n\x1a\n" + icon_urls[3].encode("ascii"),
            ],
        )
        self.assertEqual(len(deadlock_cog._profile_card_cache), 0)

    async def test_profile_card_digest_invalidates_on_portrait_and_hero_id_change(self) -> None:
        base_match = deadlock_cog.RecentMatch("Seven", True, 10, 2, 8, 32_000, 1_800)
        match_icon_a = deadlock_cog.RecentMatch(
            "Seven", True, 10, 2, 8, 32_000, 1_800, hero_icon_png=b"\x89PNG\r\n\x1a\nicon-a"
        )
        match_icon_b = deadlock_cog.RecentMatch(
            "Seven", True, 10, 2, 8, 32_000, 1_800, hero_icon_png=b"\x89PNG\r\n\x1a\nicon-b"
        )
        data_none = deadlock_cog.ProfileCardData(
            player_name="Seven", account_id=408107262, recent_matches=(base_match,)
        )
        data_a = deadlock_cog.ProfileCardData(
            player_name="Seven", account_id=408107262, recent_matches=(match_icon_a,)
        )
        data_b = deadlock_cog.ProfileCardData(
            player_name="Seven", account_id=408107262, recent_matches=(match_icon_b,)
        )

        # 1. Portrait bytes are hashed in the digest (never raising TypeError) and invalidate cache
        d_none = deadlock_cog._profile_card_input_digest(
            data_none, avatar_url=AVATAR, emblem_url=BADGE_URL
        )
        d_a = deadlock_cog._profile_card_input_digest(
            data_a, avatar_url=AVATAR, emblem_url=BADGE_URL
        )
        d_b = deadlock_cog._profile_card_input_digest(
            data_b, avatar_url=AVATAR, emblem_url=BADGE_URL
        )
        self.assertEqual(len({d_none, d_a, d_b}), 3)

        render_calls = 0

        def stub_render(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal render_calls
            render_calls += 1
            return b"\x89PNG\r\n\x1a\n" + f"render-{render_calls}".encode("ascii") + bytes(12_000)

        cog = Deadlock.__new__(Deadlock)
        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=stub_render):
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data_a,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data_b,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
            # Repeat data_b hits cache
            await cog._get_profile_card_png(
                account_id=408107262,
                season_id=2,
                card_data=data_b,
                avatar_url=AVATAR,
                emblem_url=BADGE_URL,
            )
        self.assertEqual(render_calls, 2)

        # 2. Two profile lookups whose recent match portrait URL differs render twice
        deadlock_cog._profile_card_cache.clear()
        lookup_renders: list[bytes | None] = []

        class _FakeContent:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            async def iter_chunked(self, size: int):
                yield self._payload

        class _FakeResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self, payload: bytes) -> None:
                self.content = _FakeContent(payload)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _UrlEchoSession:
            closed = False
            headers = {"User-Agent": "aibot-deadlock-cog/1.0"}

            def get(self, url, *, timeout=None, allow_redirects=True):
                return _FakeResp(b"\x89PNG\r\n\x1a\n" + url.encode("ascii"))

        def capturing_stub(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            lookup_renders.append(data.recent_matches[0].hero_icon_png if data.recent_matches else None)
            return b"\x89PNG\r\n\x1a\n" + f"lookup-{len(lookup_renders)}".encode("ascii") + bytes(12_000)

        icon_v1 = "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/seven_v1.png"
        icon_v2 = "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/seven_v2.png"
        match_row = [_make_match(901, start_time=SEASON_START + 500, hero_id=1)]
        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=capturing_stub):
            await self._invoke_profile(
                RANKED,
                history=match_row,
                heroes_list=[{"id": 1, "name": "Seven", "images": {"icon_image_small": icon_v1}}],
                image_session=_UrlEchoSession(),
            )
            await self._invoke_profile(
                RANKED,
                history=match_row,
                heroes_list=[{"id": 1, "name": "Seven", "images": {"icon_image_small": icon_v2}}],
                image_session=_UrlEchoSession(),
            )
        self.assertEqual(len(lookup_renders), 2)
        self.assertNotEqual(lookup_renders[0], lookup_renders[1])

        # 3. Two profile lookups whose recent match hero_id differs (same name, no icon) render twice
        deadlock_cog._profile_card_cache.clear()
        hero_id_renders = 0

        def counting_stub(data, *, avatar_png=None, emblem_png=None, theme=DEFAULT_THEME):
            nonlocal hero_id_renders
            hero_id_renders += 1
            return b"\x89PNG\r\n\x1a\n" + f"hid-{hero_id_renders}".encode("ascii") + bytes(12_000)

        same_name_heroes = [
            {"id": 1, "name": "Seven"},
            {"id": 2, "name": "Seven"},
        ]
        with mock.patch.object(deadlock_cog, "render_profile_card", side_effect=counting_stub):
            await self._invoke_profile(
                RANKED,
                history=[_make_match(901, start_time=SEASON_START + 500, hero_id=1)],
                heroes_list=same_name_heroes,
            )
            await self._invoke_profile(
                RANKED,
                history=[_make_match(901, start_time=SEASON_START + 500, hero_id=2)],
                heroes_list=same_name_heroes,
            )
        self.assertEqual(hero_id_renders, 2)


class CounterCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_counter_sends_embed_without_card_attachment(self) -> None:
        cog = Deadlock.__new__(Deadlock)

        async def heroes():
            return list(HEROES)

        async def counter_stats():
            return [
                {
                    "hero_id": 1,
                    "enemy_hero_id": 2,
                    "matches_played": 200,
                    "wins": 120,
                    "kills": 1200,
                    "deaths": 600,
                },
                {
                    "hero_id": 1,
                    "enemy_hero_id": 3,
                    "matches_played": 180,
                    "wins": 72,
                    "kills": 700,
                    "deaths": 700,
                },
            ]

        cog._get_heroes = heroes
        cog._get_counter_stats = counter_stats

        interaction = _FakeInteraction()
        await cog.counter.callback(cog, interaction, "Seven")

        self.assertTrue(interaction.response.deferred)
        self.assertEqual(len(interaction.followup.embeds), 1)
        self.assertEqual(interaction.followup.files, [])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(interaction.edited_original_responses, [])
        embed = interaction.followup.embeds[0]
        self.assertEqual(embed.title, "Seven counters")
        self.assertIsNone(embed.image.url)
        self.assertNotIn("image", embed.to_dict())
        field_names = [f.name for f in embed.fields]
        self.assertIn("Strong against", field_names)
        self.assertIn("Weak against", field_names)
        strong_field = next(f for f in embed.fields if f.name == "Strong against")
        weak_field = next(f for f in embed.fields if f.name == "Weak against")
        self.assertIn("Infernus", strong_field.value)
        self.assertIn("Haze", weak_field.value)


class ChartPointAggregationTests(unittest.TestCase):
    def test_chart_points_ordered_and_limited_to_active_season(self) -> None:
        season = ActiveSeason(
            name="Beta Season 2",
            interval=2,
            start_timestamp=SEASON_START,
            end_timestamp=SEASON_END,
            sub_rank_xp=tuple(CAPS_1500),
        )
        history = [
            # Valid active-season ranked matches intentionally out of order
            _make_match(103, start_time=SEASON_START + 900, ranked_display_badge=84),
            _make_match(101, start_time=SEASON_START + 100, ranked_display_badge=81),
            _make_match(102, start_time=SEASON_START + 500, ranked_display_badge=82),
            # Duplicate of match 102 -> excluded
            _make_match(102, start_time=SEASON_START + 500, ranked_display_badge=95),
            # Exact season start -> included
            _make_match(100, start_time=SEASON_START, ranked_display_badge=76),
            # Before season start -> excluded
            _make_match(90, start_time=SEASON_START - 1, ranked_display_badge=71),
            # At/after season end -> excluded
            _make_match(200, start_time=SEASON_END, ranked_display_badge=91),
            # Future-dated -> excluded
            _make_match(201, start_time=FIXED_NOW + 60, ranked_display_badge=92),
            # Unranked in season -> excluded
            _make_match(104, start_time=SEASON_START + 200, match_mode=MATCH_MODE_UNRANKED, ranked_display_badge=83),
            # Street brawl in season -> excluded
            _make_match(105, start_time=SEASON_START + 250, game_mode=GAME_MODE_STREET_BRAWL, ranked_display_badge=83),
            # Calibration match without badge -> excluded from chart points
            _make_match(106, start_time=SEASON_START + 300, ranked_display_badge=None),
            # Unscored outcome -> excluded
            _make_match(107, start_time=SEASON_START + 350, outcome=5, ranked_display_badge=85),
        ]
        stats = aggregate_profile_history(history, season, now=FIXED_NOW)
        self.assertEqual(
            stats.chart_points,
            (
                (SEASON_START, 76),
                (SEASON_START + 100, 81),
                (SEASON_START + 500, 82),
                (SEASON_START + 900, 84),
            ),
        )

    def test_profile_history_stats_preserves_legacy_four_arg_construction(self) -> None:
        legacy = ProfileHistoryStats((2, 1), "complete", (5, 3), (1, 1))
        self.assertEqual(legacy.chart_points, ())


class SeasonSelectionHelperTests(unittest.TestCase):
    def test_selects_latest_normal_interval_with_tie_breakers(self) -> None:
        seasons = [
            # Past interval
            _make_season(
                class_name="season_0",
                name="Past Season",
                intervals=[{"interval": 1, "start_timestamp": 100, "end_timestamp": 200}],
            ),
            # Future interval
            _make_season(
                class_name="season_9",
                name="Future Season",
                intervals=[{"interval": 9, "start_timestamp": 900, "end_timestamp": 1000}],
            ),
            # Non-normal ranked_type overlapping with later start -> must be ignored
            _make_season(
                class_name="brawl_season",
                name="Brawl Ranked",
                ranked_type="street_brawl",
                intervals=[{"interval": 99, "start_timestamp": 450, "end_timestamp": 600}],
            ),
            # Earlier overlapping start
            _make_season(
                class_name="season_early",
                name="Early Overlap",
                intervals=[{"interval": 50, "start_timestamp": 300, "end_timestamp": 700}],
            ),
            # Latest start, lower interval ID
            _make_season(
                class_name="season_z",
                name="Lower ID",
                intervals=[{"interval": 4, "start_timestamp": 400, "end_timestamp": 700}],
            ),
            # Latest start, higher interval ID, lower class_name
            _make_season(
                class_name="season_a",
                name="Lower Class",
                intervals=[{"interval": 5, "start_timestamp": 400, "end_timestamp": 700}],
            ),
            # Latest start, higher interval ID, higher class_name -> winner
            _make_season(
                class_name="season_b",
                name="Winner Season",
                intervals=[{"interval": 5, "start_timestamp": 400, "end_timestamp": 700}],
            ),
        ]
        selected = select_active_season(seasons, now=500)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected.name, "Winner Season")
        self.assertEqual(selected.interval, 5)
        self.assertEqual(selected.start_timestamp, 400)
        self.assertEqual(selected.end_timestamp, 700)
        self.assertEqual(selected.sub_rank_xp, tuple(CAPS_1500))

    def test_start_inclusive_end_exclusive_and_earlier_same_name_interval(self) -> None:
        seasons = [
            _make_season(
                class_name="season_2",
                name="Beta Season 2",
                intervals=[
                    {"interval": 2, "start_timestamp": 1000, "end_timestamp": 2000},
                    {"interval": 3, "start_timestamp": 2000, "end_timestamp": 3000},
                ],
            )
        ]
        selected = select_active_season(seasons, now=2000)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected.interval, 3)

        history = [
            _make_match(1, start_time=1500, outcome=PLAYER_OUTCOME_WIN),  # earlier interval, same name
            _make_match(2, start_time=2000, outcome=PLAYER_OUTCOME_WIN),  # exact start -> counts
            _make_match(3, start_time=3000, outcome=PLAYER_OUTCOME_WIN),  # exact end -> excluded
        ]
        stats = aggregate_profile_history(history, selected, now=3500)
        self.assertEqual(stats.ranked, (1, 0))
        self.assertEqual(stats.ranked_coverage, "complete")

        # At exact end with no successor -> None
        self.assertIsNone(select_active_season(seasons, now=3000))

    def test_rejects_booleans_and_ambiguous_caps(self) -> None:
        bool_season = [
            _make_season(
                intervals=[{"interval": True, "start_timestamp": 100, "end_timestamp": 500}],
            )
        ]
        self.assertIsNone(select_active_season(bool_season, now=200))

        ambiguous_caps = [
            _make_season(
                rank_info=[
                    {"sub_rank_xp": list(CAPS_2000)},
                    {"sub_rank_xp": list(CAPS_1500)},
                ]
            )
        ]
        selected = select_active_season(ambiguous_caps, now=FIXED_NOW)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertIsNone(selected.sub_rank_xp)


class PercentileHelperTests(unittest.TestCase):
    def test_inclusive_complement_with_tied_bucket(self) -> None:
        self.assertEqual(top_ranked_percent(81, DEFAULT_DISTRIBUTION), 24)

    def test_half_up_rounding_and_sub_one_percent(self) -> None:
        # 245 above out of 1000 -> 24.5% -> 25 (half rounds up, not banker's 24)
        dist_half = [
            {"badge": 81, "players": 755},
            {"badge": 91, "players": 245},
        ]
        self.assertEqual(top_ranked_percent(81, dist_half), 25)

        # 5 above out of 1000 -> 0.5% -> 1
        dist_half_pct = [
            {"badge": 106, "players": 995},
            {"badge": 111, "players": 5},
        ]
        self.assertEqual(top_ranked_percent(106, dist_half_pct), 1)

        # 4 above out of 1000 -> 0.4% -> 0 (renders Top <1%)
        dist_sub_one = [
            {"badge": 115, "players": 996},
            {"badge": 116, "players": 4},
        ]
        self.assertEqual(top_ranked_percent(115, dist_sub_one), 0)
        self.assertEqual(top_ranked_percent(116, dist_sub_one), 0)

    def test_omits_for_unranked_zero_total_and_malformed_distribution(self) -> None:
        self.assertIsNone(top_ranked_percent(0, DEFAULT_DISTRIBUTION))
        self.assertIsNone(top_ranked_percent(None, DEFAULT_DISTRIBUTION))
        self.assertIsNone(top_ranked_percent(True, DEFAULT_DISTRIBUTION))
        self.assertIsNone(top_ranked_percent(81, [{"badge": 0, "players": 100}]))
        self.assertIsNone(top_ranked_percent(81, [{"badge": 81, "players": 0}]))
        # Malformed distributions rejected as a unit
        for bad in (
            [],
            None,
            "not a list",
            [{"badge": 81, "players": 10}, {"badge": 81, "players": 20}],  # duplicate badge
            [{"badge": 81, "players": -1}, {"badge": 91, "players": 100}],  # negative
            [{"badge": 81, "players": True}, {"badge": 91, "players": 100}],  # boolean
            [{"badge": 81, "players": 100}, "corrupt-row"],  # non-dict row
        ):
            self.assertIsNone(top_ranked_percent(81, bad), msg=repr(bad))


class SubrankProgressHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.season_2000 = ActiveSeason(
            name="Beta Season 1",
            interval=1,
            start_timestamp=SEASON_START,
            end_timestamp=SEASON_END,
            sub_rank_xp=tuple(CAPS_2000),
        )
        self.season_1500 = ActiveSeason(
            name="Beta Season 2",
            interval=2,
            start_timestamp=SEASON_START,
            end_timestamp=SEASON_END,
            sub_rank_xp=tuple(CAPS_1500),
        )

    def test_fixed_point_progress_cases(self) -> None:
        def make_rank(badge: int, xp: int, interval: int | None = 1) -> dict[str, object]:
            return {
                "badge": badge,
                "rank": badge // 10,
                "subrank": badge % 10,
                "last_match": {
                    "match_id": 1,
                    "start_time": FIXED_NOW - 10,
                    "rank_interval": interval,
                    "player_rank_final_flat_progress": xp,
                },
            }

        self.assertEqual(subrank_progress(make_rank(81, 49_350), self.season_2000, FIXED_NOW), (350, 1000))
        self.assertEqual(subrank_progress(make_rank(86, 55_400), self.season_2000, FIXED_NOW), (1400, 2000))
        self.assertEqual(subrank_progress(make_rank(82, 50_000), self.season_2000, FIXED_NOW), (0, 1000))
        self.assertEqual(subrank_progress(make_rank(86, 51_900, interval=2), self.season_1500, FIXED_NOW), (1400, 1500))
        # Missing interval resolved from timestamp
        self.assertEqual(subrank_progress(make_rank(81, 49_350, interval=None), self.season_2000, FIXED_NOW), (350, 1000))

    def test_omits_for_invalid_or_out_of_scope_cases(self) -> None:
        valid_last = {
            "match_id": 1,
            "start_time": FIXED_NOW - 10,
            "rank_interval": 1,
            "player_rank_final_flat_progress": 49_350,
        }
        # Null last_match
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": None}, self.season_2000, FIXED_NOW))
        # Mismatched interval
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": {**valid_last, "rank_interval": 2}}, self.season_2000, FIXED_NOW))
        # Boolean interval
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": {**valid_last, "rank_interval": True}}, self.season_2000, FIXED_NOW))
        # Stale timestamp (before interval start)
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": {**valid_last, "start_time": SEASON_START - 1}}, self.season_2000, FIXED_NOW))
        # Out-of-band XP (below and at/above cap)
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": {**valid_last, "player_rank_final_flat_progress": 48_999}}, self.season_2000, FIXED_NOW))
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": {**valid_last, "player_rank_final_flat_progress": 50_000}}, self.season_2000, FIXED_NOW))
        # Missing caps
        no_caps = ActiveSeason("Beta", 1, SEASON_START, SEASON_END, None)
        self.assertIsNone(subrank_progress({"badge": 81, "rank": 8, "subrank": 1, "last_match": valid_last}, no_caps, FIXED_NOW))
        # Eternus & Unranked
        self.assertIsNone(subrank_progress({"badge": 111, "rank": 11, "subrank": 1, "last_match": {**valid_last, "player_rank_final_flat_progress": 70_100}}, self.season_2000, FIXED_NOW))
        self.assertIsNone(subrank_progress({"badge": 0, "rank": 0, "subrank": 0, "last_match": valid_last}, self.season_2000, FIXED_NOW))


class OptionalCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_caches_ranked_seasons_and_distribution_with_ttls(self) -> None:
        cog = Deadlock.__new__(Deadlock)
        cog._cache = {}
        cog._inflight = {}
        calls: list[str] = []

        async def fake_get_json(template, path, *, params=None, timeout=None):
            calls.append(path)
            if path == "/v1/assets/ranked-seasons":
                return DEFAULT_SEASONS
            if path == "/v1/players/rank/distribution":
                return DEFAULT_DISTRIBUTION
            raise AssertionError(f"Unexpected path {path}")

        cog._get_json = fake_get_json

        s1 = await cog._get_ranked_seasons()
        s2 = await cog._get_ranked_seasons()
        d1 = await cog._get_rank_distribution()
        d2 = await cog._get_rank_distribution()

        self.assertEqual(s1, DEFAULT_SEASONS)
        self.assertEqual(s2, DEFAULT_SEASONS)
        self.assertEqual(d1, DEFAULT_DISTRIBUTION)
        self.assertEqual(d2, DEFAULT_DISTRIBUTION)
        self.assertEqual(calls, ["/v1/assets/ranked-seasons", "/v1/players/rank/distribution"])
        self.assertIn("ranked-seasons", cog._cache)
        self.assertIn("rank-distribution", cog._cache)
        self.assertEqual(CACHE_TTL_RANKED_SEASONS_S, 3600.0)
        self.assertEqual(CACHE_TTL_RANK_DISTRIBUTION_S, 900.0)

    async def test_distribution_cache_rejects_malformed_payload(self) -> None:
        cog = Deadlock.__new__(Deadlock)
        cog._cache = {}
        cog._inflight = {}

        async def bad_dist(template, path, *, params=None, timeout=None):
            return [{"badge": 81, "players": 10}, {"badge": 81, "players": 5}]

        cog._get_json = bad_dist
        with self.assertRaises(DeadlockAPIError):
            await cog._get_rank_distribution()
        self.assertNotIn("rank-distribution", cog._cache)


if __name__ == "__main__":
    unittest.main()
