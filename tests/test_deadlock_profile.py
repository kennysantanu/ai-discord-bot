"""Tests for the Deadlock profile avatar and rank badge rendering."""

from __future__ import annotations

import unittest

from modules.deadlock.cog import (
    Deadlock,
    DeadlockAPIError,
    _plain_author_name,
    _steam_avatar_url,
    rank_image_url,
)

AVATAR = "https://avatars.steamstatic.com/abc_medium.jpg"
BADGE_URL = "https://assets-bucket.deadlock-api.com/rank08_sub1_lg.png"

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
    async def _run_profile(
        self,
        rank_data,
        *,
        persona: str | None = "Seven",
        avatar: str | None = AVATAR,
        query: str = "408107262",
        name_search: list[object] | None = None,
        metadata_error: bool = False,
    ):
        cog = Deadlock.__new__(Deadlock)

        async def player_rank(account_id):
            return rank_data

        async def no_history(account_id):
            return []

        async def ranks():
            return RANKS

        async def heroes():
            return []

        async def steam_metadata(account_id):
            if metadata_error:
                raise DeadlockAPIError("steam lookup failed")
            return (persona, 7, avatar)

        async def name_search_json(template, path, *, params=None, timeout=None):
            return name_search or []

        cog._fetch_player_rank = player_rank
        cog._fetch_match_history = no_history
        cog._get_ranks = ranks
        cog._get_heroes = heroes
        cog._fetch_steam_metadata = steam_metadata
        cog._get_json = name_search_json

        interaction = _FakeInteraction()
        await cog.profile.callback(cog, interaction, query)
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
        self.assertIn("Unranked", embed.description)

    async def test_missing_avatar_keeps_plain_title(self) -> None:
        embed = await self._run_profile(RANKED, avatar=None)
        self.assertFalse(embed.author)
        self.assertIsNone(embed.author.name)
        self.assertEqual(embed.title, "Seven")
        self.assertEqual(embed.thumbnail.url, BADGE_URL)

    async def test_avatar_without_steam_name_uses_account_label(self) -> None:
        embed = await self._run_profile(RANKED, persona=None)
        self.assertEqual(embed.author.name, "account 408107262")
        self.assertEqual(embed.author.icon_url, AVATAR)

    async def test_steam_lookup_failure_still_renders(self) -> None:
        embed = await self._run_profile(RANKED, metadata_error=True)
        self.assertFalse(embed.author)
        self.assertIsNone(embed.author.name)
        self.assertEqual(embed.title, "account 408107262")
        self.assertEqual(embed.thumbnail.url, BADGE_URL)


if __name__ == "__main__":
    unittest.main()
