"""Tests for the Deadlock profile embed, helpers, caching, and error paths."""

from __future__ import annotations

import unittest

from modules.deadlock.cog import (
    CACHE_TTL_RANK_DISTRIBUTION_S,
    CACHE_TTL_RANKED_SEASONS_S,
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
    PROFILE_DESCRIPTION_LIMIT,
    ActiveSeason,
    Deadlock,
    DeadlockAPIError,
    DeadlockNotFoundError,
    _plain_author_name,
    _steam_avatar_url,
    aggregate_profile_history,
    rank_image_url,
    select_active_season,
    subrank_progress,
    top_ranked_percent,
)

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

    async def send(self, content=None, *, embed=None, allowed_mentions=None):
        self.messages.append(content)
        if embed is not None:
            self.embeds.append(embed)


class _FakeInteraction:
    def __init__(self) -> None:
        self.response = _FakeResponse()
        self.followup = _FakeFollowup()


class ProfileEmbedTests(unittest.IsolatedAsyncioTestCase):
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
    ) -> _FakeInteraction:
        cog = Deadlock.__new__(Deadlock)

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

        interaction = _FakeInteraction()
        await cog.profile.callback(cog, interaction, query)
        return interaction

    async def _run_profile(self, rank_data, **kwargs):
        interaction = await self._invoke_profile(rank_data, **kwargs)
        self.assertEqual(len(interaction.followup.embeds), 1)
        return interaction.followup.embeds[0]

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
        # Intentionally pass history out of order to verify newest-5 sorting
        interaction = await self._invoke_profile(
            rank_data,
            persona="xX_Sniper_Xx",
            avatar=AVATAR,
            matches_30d=7,
            history=list(reversed(history[2:])) + history[:2],
        )
        self.assertEqual(len(interaction.followup.embeds), 1)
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
