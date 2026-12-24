"""Tests for the /dl last command, metadata/items caching, image security, and fallback embed."""

from __future__ import annotations

import asyncio
import io
import types
import unittest
from unittest import mock

import aiohttp
from aiohttp.client_reqrep import ConnectionKey
import discord
from PIL import Image

import modules.deadlock.cog as deadlock_cog
from modules.deadlock.cog import (
    CACHE_TTL_HERO_ICON_S,
    CACHE_TTL_ITEM_ICON_S,
    CACHE_TTL_MATCH_METADATA_S,
    GAME_MODE_NORMAL,
    MATCH_METADATA_CACHE_MAX_ENTRIES,
    MATCH_MODE_RANKED,
    PLAYER_OUTCOME_LOSS,
    PLAYER_OUTCOME_WIN,
    Deadlock,
    DeadlockAPIError,
    DeadlockNotFoundError,
    item_icon_url,
)
from modules.deadlock.matchcard import MatchCardData
from modules.deadlock.theme import DEFAULT_THEME

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_sample_png(color: tuple[int, int, int, int] = (80, 140, 220, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


SAMPLE_ICON = _make_sample_png()

HEROES = [
    {
        "id": hid,
        "name": name,
        "images": {
            "icon_image_small": f"https://assets-bucket.deadlock-api.com/hero_{hid}_sm.png",
        },
    }
    for hid, name in (
        (1, "Infernus"),
        (10, "Haze"),
        (18, "Wraith"),
        (27, "Lash"),
        (31, "Pocket"),
        (35, "Dynamo"),
        (58, "Paradox"),
        (63, "Vindicta"),
        (65, "Mirage"),
        (72, "Abrams"),
        (76, "Seven"),
        (79, "Calico"),
    )
]

ITEMS = [
    {
        "id": 9001,
        "name": "Ability Base",
        "item_slot_type": None,
        "image": "https://assets-bucket.deadlock-api.com/ability_9001.png",
    },
    {
        "id": 1001,
        "name": "Grit",
        "item_slot_type": "vitality",
        "shop_image": "https://assets-bucket.deadlock-api.com/shop_1001.png",
        "image": "https://assets-bucket.deadlock-api.com/item_1001.png",
    },
    {
        "id": 1002,
        "name": "Extra Charge",
        "item_slot_type": "spirit",
        "image": "https://assets-bucket.deadlock-api.com/item_1002.png",
    },
    {
        "id": 1003,
        "name": "Sold Blade",
        "item_slot_type": "weapon",
        "shop_image": "https://assets-bucket.deadlock-api.com/shop_1003.png",
        "image": "https://assets-bucket.deadlock-api.com/item_1003.png",
    },
]

RANKS = [
    {"tier": 0, "name": "Obscurus"},
    {"tier": 3, "name": "Acolyte"},
    {"tier": 4, "name": "Sentinel"},
]

PATRON_HIDDENKING_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/images/npcs/patron_hiddenking.png"
)
PATRON_ARCHMOTHER_URL = (
    "https://assets-bucket.deadlock-api.com/assets-api-res/images/npcs/patron_archmother.png"
)

NPC_UNITS = [
    {
        "id": 100,
        "class_name": "npc_trooper",
        "image": "https://assets-bucket.deadlock-api.com/assets-api-res/images/npcs/trooper.png",
    },
    {
        "id": 4137263170,
        "class_name": "npc_boss_tier3",
        "image": PATRON_HIDDENKING_URL,
    },
    {
        "id": 2372954235,
        "class_name": "alt_npc_boss_tier3",
        "image": PATRON_ARCHMOTHER_URL,
    },
]

ACCOUNT_IDS = (
    193776855,
    345905094,
    1226011993,
    1430371214,
    1517807042,
    1128758087,
    92624427,
    104251344,
    72261033,
    1157698425,
    362295365,
    1721263244,
)


def _make_metadata(match_id: int = 155284374) -> dict[str, object]:
    players = [
        {
            "account_id": 193776855,
            "team": 0,
            "hero_id": 79,
            "kills": 1,
            "deaths": 13,
            "assists": 7,
            "net_worth": 25882,
            "level": 27,
            "assigned_lane": 4,
            "player_slot": 1,
            "mvp_rank": None,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "player_rank_data": {
                "initial_display_rank": 41,
                "initial_flat_progress": 19850,
                "final_flat_progress": 19500,
                "desired_progress_change": -350,
            },
            "stats": [
                {
                    "time_stamp_s": 180,
                    "net_worth": 1760,
                    "level": 4,
                    "player_damage": 838,
                    "player_damage_taken": 1210,
                    "player_healing": 260,
                },
                {
                    "time_stamp_s": 1988,
                    "net_worth": 25882,
                    "level": 27,
                    "player_damage": 16948,
                    "boss_damage": 3412,
                    "player_damage_taken": 22169,
                    "player_healing": 6815,
                },
            ],
            "death_details": [
                {"game_time_s": 57},
                {"game_time_s": 488},
                {"game_time_s": 1864},
            ],
            "items": [
                {"item_id": 9001, "game_time_s": 15, "sold_time_s": 0},
                {"item_id": 1003, "game_time_s": 120, "sold_time_s": 900},
                {"item_id": 1001, "game_time_s": 228, "sold_time_s": 0},
                {"item_id": 1002, "game_time_s": 383, "sold_time_s": 0},
            ],
        },
        {
            "account_id": 345905094,
            "team": 0,
            "hero_id": 76,
            "kills": 4,
            "deaths": 6,
            "assists": 3,
            "net_worth": 29086,
            "level": 29,
            "assigned_lane": 4,
            "player_slot": 4,
            "mvp_rank": 3,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1800},
                {
                    "time_stamp_s": 1988,
                    "net_worth": 29086,
                    "player_damage": 33400,
                    "boss_damage": 177,
                    "player_healing": 6050,
                },
            ],
        },
        {
            "account_id": 1226011993,
            "team": 0,
            "hero_id": 72,
            "kills": 4,
            "deaths": 4,
            "assists": 2,
            "net_worth": 34668,
            "level": 31,
            "assigned_lane": 6,
            "player_slot": 6,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1900},
                {"time_stamp_s": 1988, "net_worth": 34668},
            ],
        },
        {
            "account_id": 1430371214,
            "team": 0,
            "hero_id": 1,
            "kills": 1,
            "deaths": 9,
            "assists": 5,
            "net_worth": 25860,
            "level": 28,
            "assigned_lane": 1,
            "player_slot": 2,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1700},
                {"time_stamp_s": 1988, "net_worth": 25860},
            ],
        },
        {
            "account_id": 1517807042,
            "team": 0,
            "hero_id": 10,
            "kills": 3,
            "deaths": 9,
            "assists": 2,
            "net_worth": 30481,
            "level": 30,
            "assigned_lane": 6,
            "player_slot": 5,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1850},
                {"time_stamp_s": 1988, "net_worth": 30481},
            ],
        },
        {
            "account_id": 1128758087,
            "team": 0,
            "hero_id": 27,
            "kills": 1,
            "deaths": 7,
            "assists": 5,
            "net_worth": 27401,
            "level": 28,
            "assigned_lane": 1,
            "player_slot": 3,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1708},
                {"time_stamp_s": 1988, "net_worth": 27401},
            ],
        },
        {
            "account_id": 92624427,
            "team": 1,
            "hero_id": 18,
            "kills": 3,
            "deaths": 1,
            "assists": 21,
            "net_worth": 41039,
            "level": 33,
            "assigned_lane": 1,
            "player_slot": 9,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 41039},
            ],
        },
        {
            "account_id": 104251344,
            "team": 1,
            "hero_id": 63,
            "kills": 14,
            "deaths": 1,
            "assists": 12,
            "net_worth": 40090,
            "level": 33,
            "assigned_lane": 6,
            "player_slot": 10,
            "mvp_rank": 2,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 40090},
            ],
        },
        {
            "account_id": 72261033,
            "team": 1,
            "hero_id": 58,
            "kills": 11,
            "deaths": 5,
            "assists": 13,
            "net_worth": 37788,
            "level": 32,
            "assigned_lane": 4,
            "player_slot": 12,
            "mvp_rank": 1,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 37788},
            ],
        },
        {
            "account_id": 1157698425,
            "team": 1,
            "hero_id": 65,
            "kills": 6,
            "deaths": 1,
            "assists": 15,
            "net_worth": 39726,
            "level": 33,
            "assigned_lane": 1,
            "player_slot": 8,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 39726},
            ],
        },
        {
            "account_id": 362295365,
            "team": 1,
            "hero_id": 31,
            "kills": 9,
            "deaths": 5,
            "assists": 20,
            "net_worth": 39747,
            "level": 33,
            "assigned_lane": 4,
            "player_slot": 11,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 39747},
            ],
        },
        {
            "account_id": 1721263244,
            "team": 1,
            "hero_id": 35,
            "kills": 5,
            "deaths": 1,
            "assists": 22,
            "net_worth": 40729,
            "level": 33,
            "assigned_lane": 6,
            "player_slot": 7,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "stats": [
                {"time_stamp_s": 180, "net_worth": 1750},
                {"time_stamp_s": 1988, "net_worth": 40729},
            ],
        },
    ]
    return {
        "match_info": {
            "match_id": match_id,
            "duration_s": 1988,
            "winning_team": 1,
            "start_time": 1797410645,
            "game_mode": GAME_MODE_NORMAL,
            "match_mode": MATCH_MODE_RANKED,
            "players": players,
        }
    }


def _make_steam_batch(
    *,
    queried_avatar: str = "https://avatars.steamstatic.com/zoidus_full.jpg",
) -> list[dict[str, object]]:
    return [
        {
            "account_id": aid,
            "personaname": "Zoidus" if aid == 193776855 else f"Player_{idx}",
            **(
                {"avatarfull": queried_avatar}
                if aid == 193776855 and queried_avatar
                else {}
            ),
        }
        for idx, aid in enumerate(ACCOUNT_IDS)
    ]


def _make_history() -> list[dict[str, object]]:
    # Intentionally unsorted so the command must pick the newest by start_time.
    return [
        {
            "match_id": 100000001,
            "start_time": 1797000000,
            "hero_id": 1,
            "player_team": 0,
            "player_kills": 5,
            "player_deaths": 5,
            "player_assists": 5,
            "net_worth": 20000,
            "match_duration_s": 1500,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "game_mode": GAME_MODE_NORMAL,
            "match_mode": MATCH_MODE_RANKED,
        },
        {
            "match_id": 155284374,
            "start_time": 1797410645,
            "hero_id": 79,
            "player_team": 0,
            "player_kills": 1,
            "player_deaths": 13,
            "player_assists": 7,
            "net_worth": 25882,
            "match_duration_s": 1988,
            "player_match_outcome": PLAYER_OUTCOME_LOSS,
            "game_mode": GAME_MODE_NORMAL,
            "match_mode": MATCH_MODE_RANKED,
        },
        {
            "match_id": 100000002,
            "start_time": 1797200000,
            "hero_id": 10,
            "player_team": 1,
            "player_kills": 8,
            "player_deaths": 2,
            "player_assists": 4,
            "net_worth": 31000,
            "match_duration_s": 1700,
            "player_match_outcome": PLAYER_OUTCOME_WIN,
            "game_mode": GAME_MODE_NORMAL,
            "match_mode": MATCH_MODE_RANKED,
        },
    ]


class _FakeResponse:
    def __init__(self) -> None:
        self.deferred = False
        self.defer_kwargs: dict[str, object] = {}

    async def defer(self, **kwargs: object) -> None:
        self.deferred = True
        self.defer_kwargs = kwargs


class _FakeFollowup:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def send(self, content: object = None, **kwargs: object) -> None:
        payload = dict(kwargs)
        if content is not None:
            payload["content"] = content
        self.calls.append(payload)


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
        original_response_message: object | None = None,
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

    async def original_response(self) -> object:
        self.original_response_calls += 1
        if self._original_response_error is not None:
            raise self._original_response_error
        return self._original_response_message

    async def edit_original_response(self, **kwargs: object) -> None:
        if self._edit_original_response_error is not None:
            raise self._edit_original_response_error
        self.edited_original_responses.append(dict(kwargs))


class _FakeImageResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status
        self.headers = {"Content-Length": str(len(body))}
        self.content = self

    async def __aenter__(self) -> _FakeImageResp:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def iter_chunked(self, _size: int):
        if self._body:
            yield self._body


class _FakeImageSession:
    def __init__(self, body: bytes = SAMPLE_ICON) -> None:
        self.closed = False
        self.body = body
        self.urls: list[str] = []

    def get(self, url: str, **_kwargs: object) -> _FakeImageResp:
        self.urls.append(url)
        return _FakeImageResp(self.body)


def _make_cog(
    *,
    search_rows: list[dict[str, object]] | Exception | None = None,
    history: list[dict[str, object]] | Exception | None = None,
    metadata: dict[str, object] | Exception | None = None,
    steam_batch: list[dict[str, object]] | Exception | None = None,
    heroes: list[dict[str, object]] | Exception | None = None,
    items: list[dict[str, object]] | Exception | None = None,
    ranks: list[dict[str, object]] | Exception | None = None,
    npc_units: list[dict[str, object]] | Exception | None = None,
    icon_bytes: bytes | None = SAMPLE_ICON,
    use_real_fetch_image: bool = False,
) -> tuple[Deadlock, list[tuple[str, str, object]], list[str]]:
    cog = Deadlock(bot=mock.MagicMock())
    get_json_calls: list[tuple[str, str, object]] = []
    icon_calls: list[str] = []

    resolved_search = (
        [{"account_id": 193776855, "personaname": "Zoidus", "matches_played_last_30d": 87}]
        if search_rows is None
        else search_rows
    )
    resolved_history = _make_history() if history is None else history
    resolved_metadata = _make_metadata() if metadata is None else metadata
    resolved_steam = _make_steam_batch() if steam_batch is None else steam_batch
    resolved_heroes = HEROES if heroes is None else heroes
    resolved_items = ITEMS if items is None else items
    resolved_ranks = RANKS if ranks is None else ranks
    resolved_npc_units = NPC_UNITS if npc_units is None else npc_units

    async def _fake_get_json(endpoint_template, path, *, params=None, timeout=15.0):
        get_json_calls.append((endpoint_template, path, params))
        if endpoint_template == "/v1/players/steam-search":
            if isinstance(resolved_search, Exception):
                raise resolved_search
            return resolved_search
        if endpoint_template == "/v1/players/{account_id}/match-history":
            if isinstance(resolved_history, Exception):
                raise resolved_history
            return resolved_history
        if endpoint_template == "/v1/matches/{match_id}/metadata":
            if isinstance(resolved_metadata, Exception):
                raise resolved_metadata
            return resolved_metadata
        if endpoint_template == "/v1/players/steam":
            if isinstance(resolved_steam, Exception):
                raise resolved_steam
            return resolved_steam
        if endpoint_template == "/v1/assets/heroes":
            if isinstance(resolved_heroes, Exception):
                raise resolved_heroes
            return resolved_heroes
        if endpoint_template == "/v1/assets/items":
            if isinstance(resolved_items, Exception):
                raise resolved_items
            return resolved_items
        if endpoint_template == "/v1/assets/ranks":
            if isinstance(resolved_ranks, Exception):
                raise resolved_ranks
            return resolved_ranks
        if endpoint_template == "/v1/assets/npc-units":
            if isinstance(resolved_npc_units, Exception):
                raise resolved_npc_units
            return resolved_npc_units
        raise AssertionError(f"Unexpected endpoint: {endpoint_template} ({path})")

    cog._get_json = _fake_get_json  # type: ignore[method-assign]
    if use_real_fetch_image:
        image_session = _FakeImageSession(icon_bytes or SAMPLE_ICON)
        cog._image_session = image_session  # type: ignore[assignment]
        icon_calls = image_session.urls
    else:
        async def _fake_fetch_image(url, *, allowed_hosts=None, allow_steam_avatar=False):
            icon_calls.append(str(url))
            return icon_bytes

        cog._fetch_image_bytes = _fake_fetch_image  # type: ignore[method-assign]
    return cog, get_json_calls, icon_calls


class DeadlockLastCommandTests(unittest.IsolatedAsyncioTestCase):
    def _assert_no_mentions(self, allowed_mentions: object) -> None:
        self.assertIsInstance(allowed_mentions, discord.AllowedMentions)
        assert isinstance(allowed_mentions, discord.AllowedMentions)
        self.assertFalse(allowed_mentions.everyone)
        self.assertFalse(allowed_mentions.users)
        self.assertFalse(allowed_mentions.roles)
        self.assertFalse(allowed_mentions.replied_user)

    def test_dl_group_exposes_last_alongside_existing_commands(self) -> None:
        names = {cmd.name for cmd in Deadlock.dl.commands}
        self.assertTrue({"profile", "last", "counter", "patch", "voice"}.issubset(names))
        last_cmd = Deadlock.dl.get_command("last")
        self.assertIsNotNone(last_cmd)
        assert last_cmd is not None
        self.assertEqual([p.name for p in last_cmd.parameters], ["player"])

    async def test_no_player_replies_with_usage_line(self) -> None:
        cog, get_json_calls, _ = _make_cog()
        interaction = _FakeInteraction()

        await cog.last.callback(cog, interaction, None)

        self.assertEqual(get_json_calls, [])
        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertEqual(
            call["content"],
            "Usage: `/dl last <player>`. Pass a Steam name, 1-10 digit account ID, or 17-digit SteamID64.",
        )
        self._assert_no_mentions(call["allowed_mentions"])

    async def test_resolves_name_fetches_match_data_and_sends_card_only(self) -> None:
        cog, get_json_calls, icon_calls = _make_cog()
        interaction = _FakeInteraction()
        captured_data: list[MatchCardData] = []
        orig_render = deadlock_cog.render_match_card

        def _spy_render(card_data: MatchCardData, *, theme=DEFAULT_THEME) -> bytes:
            captured_data.append(card_data)
            return orig_render(card_data, theme=theme)

        with mock.patch.object(deadlock_cog, "render_match_card", side_effect=_spy_render):
            await cog.last.callback(cog, interaction, "Zoidus")

        self.assertTrue(interaction.response.deferred)
        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]

        self.assertNotIn("content", call)
        self.assertNotIn("embed", call)
        self._assert_no_mentions(call["allowed_mentions"])
        uploaded = call["file"]
        self.assertIsInstance(uploaded, discord.File)
        uploaded_bytes = uploaded.fp.read()
        self.assertTrue(uploaded_bytes.startswith(PNG_SIGNATURE))
        self.assertGreater(len(uploaded_bytes), 10_240)

        # Verify newest match id (155284374) was requested, not older ones.
        metadata_calls = [
            path for tpl, path, _ in get_json_calls if tpl == "/v1/matches/{match_id}/metadata"
        ]
        self.assertEqual(metadata_calls, ["/v1/matches/155284374/metadata"])

        # Verify all 12 account IDs were fetched in ONE batch /v1/players/steam call.
        steam_calls = [
            params for tpl, _, params in get_json_calls if tpl == "/v1/players/steam"
        ]
        self.assertEqual(len(steam_calls), 1)
        sent_pairs = steam_calls[0]
        self.assertIsInstance(sent_pairs, list)
        self.assertEqual(len(sent_pairs), 12)
        self.assertTrue(all(k == "account_ids" for k, _ in sent_pairs))
        self.assertEqual({int(v) for _, v in sent_pairs}, set(ACCOUNT_IDS))

        # Verify /v1/assets/items and /v1/assets/npc-units were fetched once.
        items_calls = [tpl for tpl, _, _ in get_json_calls if tpl == "/v1/assets/items"]
        self.assertEqual(items_calls, ["/v1/assets/items"])
        npc_calls = [tpl for tpl, _, _ in get_json_calls if tpl == "/v1/assets/npc-units"]
        self.assertEqual(npc_calls, ["/v1/assets/npc-units"])

        # Verify 12 hero portraits + 2 unsold slotted item icons + 1 avatar + 2 patron icons = 17 image fetches.
        self.assertEqual(len(icon_calls), 17)
        self.assertIn("https://avatars.steamstatic.com/zoidus_full.jpg", icon_calls)
        # Item 1001 has shop_image -> uses coloured shop art instead of mono image.
        self.assertIn("https://assets-bucket.deadlock-api.com/shop_1001.png", icon_calls)
        self.assertNotIn("https://assets-bucket.deadlock-api.com/item_1001.png", icon_calls)
        # Item 1002 has no shop_image -> falls back to image.
        self.assertIn("https://assets-bucket.deadlock-api.com/item_1002.png", icon_calls)
        self.assertIn(PATRON_HIDDENKING_URL, icon_calls)
        self.assertIn(PATRON_ARCHMOTHER_URL, icon_calls)
        # Sold item (1003) and non-slot ability (9001) must not be fetched.
        self.assertNotIn("https://assets-bucket.deadlock-api.com/shop_1003.png", icon_calls)
        self.assertNotIn("https://assets-bucket.deadlock-api.com/item_1003.png", icon_calls)
        self.assertNotIn("https://assets-bucket.deadlock-api.com/ability_9001.png", icon_calls)

        # Verify MatchCardData received parsed match fields, start time, death times, combat stats, and patron icons.
        self.assertEqual(len(captured_data), 1)
        cd = captured_data[0]
        self.assertEqual(cd.start_time, 1797410645)
        self.assertIsInstance(cd.now, int)
        self.assertEqual(cd.death_times, (57, 488, 1864))
        self.assertEqual(cd.rank_change, -350)
        self.assertEqual(cd.initial_rank_label, "Sentinel I")
        self.assertEqual(cd.queried_stats.player_damage, 16948)  # type: ignore[union-attr]
        self.assertEqual(cd.queried_stats.player_damage_taken, 22169)  # type: ignore[union-attr]
        self.assertEqual(cd.queried_stats.player_healing, 6815)  # type: ignore[union-attr]
        queried_mp = next(p for p in cd.players if p.is_queried)
        self.assertEqual(queried_mp.player_damage, 16948)
        self.assertEqual(queried_mp.boss_damage, 3412)
        self.assertEqual(queried_mp.player_healing, 6815)
        ally_mp = next(p for p in cd.players if p.account_id == 345905094)
        self.assertEqual(ally_mp.player_damage, 33400)
        self.assertEqual(ally_mp.boss_damage, 177)
        self.assertEqual(ally_mp.player_healing, 6050)
        self.assertEqual([it.item_id for it in cd.items], [1001, 1002])
        self.assertEqual(len(cd.soul_lead_series), 2)
        self.assertIsNotNone(cd.avatar_png)
        self.assertIsNotNone(cd.team0_icon_png)
        self.assertIsNotNone(cd.team1_icon_png)

    async def test_caches_metadata_items_and_icons_across_second_call(self) -> None:
        cog, get_json_calls, icon_calls = _make_cog()
        first = _FakeInteraction()
        second = _FakeInteraction()

        await cog.last.callback(cog, first, "193776855")
        await cog.last.callback(cog, second, "193776855")

        metadata_calls = [
            path for tpl, path, _ in get_json_calls if tpl == "/v1/matches/{match_id}/metadata"
        ]
        self.assertEqual(metadata_calls, ["/v1/matches/155284374/metadata"])

        items_calls = [tpl for tpl, _, _ in get_json_calls if tpl == "/v1/assets/items"]
        self.assertEqual(items_calls, ["/v1/assets/items"])
        npc_calls = [tpl for tpl, _, _ in get_json_calls if tpl == "/v1/assets/npc-units"]
        self.assertEqual(npc_calls, ["/v1/assets/npc-units"])

        # 12 hero icons + 2 item icons + 2 patron icons cached after first call; only the Steam avatar re-fetches.
        self.assertEqual(len(icon_calls), 18)
        self.assertEqual(len(second.followup.calls), 1)
        self.assertIn("file", second.followup.calls[0])

    async def test_item_icon_prefers_shop_image_and_falls_back_to_image(self) -> None:
        self.assertEqual(
            item_icon_url(
                {
                    "shop_image": "https://assets-bucket.deadlock-api.com/shop_grit.png",
                    "image": "https://assets-bucket.deadlock-api.com/mod_grit.png",
                }
            ),
            "https://assets-bucket.deadlock-api.com/shop_grit.png",
        )
        self.assertEqual(
            item_icon_url(
                {
                    "image": "https://assets-bucket.deadlock-api.com/mod_only.png",
                }
            ),
            "https://assets-bucket.deadlock-api.com/mod_only.png",
        )
        self.assertEqual(
            item_icon_url(
                {
                    "shop_image": "https://evil.example/shop_evil.png",
                    "image": "https://assets-bucket.deadlock-api.com/mod_fallback.png",
                }
            ),
            "https://assets-bucket.deadlock-api.com/mod_fallback.png",
        )
        self.assertIsNone(
            item_icon_url(
                {
                    "shop_image": "http://assets-bucket.deadlock-api.com/insecure.png",
                    "image": "https://evil.example/mod_evil.png",
                }
            )
        )
        self.assertIsNone(item_icon_url(None))

        mixed_items = [
            {
                "id": 1001,
                "name": "Grit",
                "item_slot_type": "vitality",
                "shop_image": "https://assets-bucket.deadlock-api.com/shop_1001.png",
                "image": "https://assets-bucket.deadlock-api.com/item_1001.png",
            },
            {
                "id": 1002,
                "name": "Extra Charge",
                "item_slot_type": "spirit",
                "shop_image": "https://evil.example/shop_1002.png",
                "image": "https://assets-bucket.deadlock-api.com/item_1002.png",
            },
        ]
        cog, _, image_session_urls = _make_cog(
            items=mixed_items,
            use_real_fetch_image=True,
        )
        cog.session = mock.MagicMock()
        cog.session.closed = False
        cog.session.get.side_effect = AssertionError("keyed API session must not fetch images")

        interaction = _FakeInteraction()
        await cog.last.callback(cog, interaction, "193776855")

        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertIn("file", interaction.followup.calls[0])
        self.assertIn("https://assets-bucket.deadlock-api.com/shop_1001.png", image_session_urls)
        self.assertNotIn("https://assets-bucket.deadlock-api.com/item_1001.png", image_session_urls)
        self.assertIn("https://assets-bucket.deadlock-api.com/item_1002.png", image_session_urls)
        self.assertFalse(any("evil.example" in url for url in image_session_urls))

    async def test_avatar_and_item_icons_use_image_session_and_refuse_other_hosts(self) -> None:
        evil_items = [
            {
                "id": 1001,
                "name": "Grit",
                "item_slot_type": "vitality",
                "image": "https://assets-bucket.deadlock-api.com/item_1001.png",
            },
            {
                "id": 1002,
                "name": "Evil Item",
                "item_slot_type": "spirit",
                "image": "https://evil.example/steal.png",
            },
        ]
        evil_steam = _make_steam_batch(queried_avatar="https://evil.example/avatar.jpg")
        cog, _, image_session_urls = _make_cog(
            items=evil_items,
            steam_batch=evil_steam,
            use_real_fetch_image=True,
        )
        # Ensure keyed API session is never used for image downloads.
        cog.session = mock.MagicMock()
        cog.session.closed = False
        cog.session.get.side_effect = AssertionError("keyed API session must not fetch images")

        interaction = _FakeInteraction()
        await cog.last.callback(cog, interaction, "193776855")

        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertIn("file", interaction.followup.calls[0])
        self.assertIn("https://assets-bucket.deadlock-api.com/item_1001.png", image_session_urls)
        self.assertFalse(any("evil.example" in url for url in image_session_urls))

        # Now confirm valid Steam avatar uses the unkeyed image session too.
        cog2, _, image_session_urls2 = _make_cog(
            items=evil_items,
            steam_batch=_make_steam_batch(
                queried_avatar="https://avatars.steamstatic.com/good_full.jpg"
            ),
            use_real_fetch_image=True,
        )
        cog2.session = mock.MagicMock()
        cog2.session.closed = False
        cog2.session.get.side_effect = AssertionError("keyed API session must not fetch images")

        interaction2 = _FakeInteraction()
        await cog2.last.callback(cog2, interaction2, "193776855")

        self.assertIn("https://avatars.steamstatic.com/good_full.jpg", image_session_urls2)
        self.assertIn("https://assets-bucket.deadlock-api.com/item_1001.png", image_session_urls2)
        self.assertIn(PATRON_HIDDENKING_URL, image_session_urls2)
        self.assertIn(PATRON_ARCHMOTHER_URL, image_session_urls2)
        self.assertFalse(any("evil.example" in url for url in image_session_urls2))

    async def test_patron_icons_enforce_allowlist_and_tolerate_npc_units_failure(self) -> None:
        evil_npcs = [
            {
                "id": 1,
                "class_name": "npc_boss_tier3",
                "image": "https://evil.example/patron_hiddenking.png",
            },
            {
                "id": 2,
                "class_name": "alt_npc_boss_tier3",
                "image": PATRON_ARCHMOTHER_URL,
            },
        ]
        cog, _, image_session_urls = _make_cog(
            npc_units=evil_npcs,
            use_real_fetch_image=True,
        )
        cog.session = mock.MagicMock()
        cog.session.closed = False
        cog.session.get.side_effect = AssertionError("keyed API session must not fetch images")

        captured: list[MatchCardData] = []
        orig_render = deadlock_cog.render_match_card

        def _spy_render(card_data: MatchCardData, *, theme=DEFAULT_THEME) -> bytes:
            captured.append(card_data)
            return orig_render(card_data, theme=theme)

        interaction = _FakeInteraction()
        with mock.patch.object(deadlock_cog, "render_match_card", side_effect=_spy_render):
            await cog.last.callback(cog, interaction, "193776855")

        self.assertEqual(len(interaction.followup.calls), 1)
        self.assertIn("file", interaction.followup.calls[0])
        self.assertIn(PATRON_ARCHMOTHER_URL, image_session_urls)
        self.assertFalse(any("evil.example" in url for url in image_session_urls))
        self.assertIsNone(captured[0].team0_icon_png)
        self.assertIsNotNone(captured[0].team1_icon_png)

        # Failed /v1/assets/npc-units lookup still renders card with None patron icons.
        cog_fail, _, _ = _make_cog(
            npc_units=DeadlockAPIError("npc-units unavailable", status=503),
            use_real_fetch_image=True,
        )
        captured_fail: list[MatchCardData] = []

        def _spy_render_fail(card_data: MatchCardData, *, theme=DEFAULT_THEME) -> bytes:
            captured_fail.append(card_data)
            return orig_render(card_data, theme=theme)

        interaction_fail = _FakeInteraction()
        with mock.patch.object(deadlock_cog, "render_match_card", side_effect=_spy_render_fail):
            await cog_fail.last.callback(cog_fail, interaction_fail, "193776855")

        self.assertEqual(len(interaction_fail.followup.calls), 1)
        self.assertIn("file", interaction_fail.followup.calls[0])
        self.assertIsNone(captured_fail[0].team0_icon_png)
        self.assertIsNone(captured_fail[0].team1_icon_png)

    async def test_failed_metadata_fetch_is_not_cached_and_lru_caps_at_8(self) -> None:
        cog, _, _ = _make_cog(metadata=DeadlockAPIError("API unavailable.", status=503))
        interaction = _FakeInteraction()

        await cog.last.callback(cog, interaction, "193776855")

        self.assertEqual(interaction.followup.calls[0]["content"], "API unavailable.")
        self.assertEqual(len(cog._match_metadata_cache), 0)

        # Verify LRU eviction at MATCH_METADATA_CACHE_MAX_ENTRIES (8).
        cog2 = Deadlock(bot=mock.MagicMock())
        fetched_ids: list[int] = []

        async def _fake_meta(endpoint_template, path, *, params=None, timeout=15.0):
            mid = int(path.split("/")[3])
            fetched_ids.append(mid)
            return _make_metadata(match_id=mid)

        cog2._get_json = _fake_meta  # type: ignore[method-assign]
        for mid in range(1, MATCH_METADATA_CACHE_MAX_ENTRIES + 3):
            await cog2._get_match_metadata(mid)

        self.assertEqual(len(cog2._match_metadata_cache), MATCH_METADATA_CACHE_MAX_ENTRIES)
        self.assertNotIn(1, cog2._match_metadata_cache)
        self.assertNotIn(2, cog2._match_metadata_cache)
        self.assertIn(MATCH_METADATA_CACHE_MAX_ENTRIES + 2, cog2._match_metadata_cache)

    async def test_empty_history_replies_no_matches_found(self) -> None:
        cog, _, _ = _make_cog(history=[])
        interaction = _FakeInteraction()

        await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertEqual(call["content"], "No matches found for Zoidus.")
        self._assert_no_mentions(call["allowed_mentions"])

    async def test_render_failure_sends_short_text_embed_instead_of_error(self) -> None:
        cog, _, _ = _make_cog()
        interaction = _FakeInteraction()

        with mock.patch.object(
            deadlock_cog,
            "render_match_card",
            side_effect=RuntimeError("pillow boom"),
        ):
            await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertNotIn("file", call)
        self.assertNotIn("content", call)
        self._assert_no_mentions(call["allowed_mentions"])

        embed = call["embed"]
        self.assertIsInstance(embed, discord.Embed)
        self.assertIn("Zoidus", embed.title or "")
        self.assertIn("Defeat", embed.title or "")
        self.assertIn("Calico", embed.description or "")
        self.assertIn("1/13/7", embed.description or "")
        self.assertIn("25,882 souls", embed.description or "")
        self.assertIn("33:08", embed.description or "")

        fields_by_name = {f.name: f.value for f in embed.fields}
        # Team 0 total: 25882 + 29086 + 34668 + 25860 + 30481 + 27401 = 173,378
        # Team 1 total: 41039 + 40090 + 37788 + 39726 + 39747 + 40729 = 239,119
        self.assertEqual(fields_by_name.get("Your team"), "173,378 souls")
        self.assertEqual(fields_by_name.get("Enemy team"), "239,119 souls")

    async def test_metadata_not_found_replies_with_history_fallback_embed(self) -> None:
        cog, _, _ = _make_cog(metadata=DeadlockNotFoundError())
        interaction = _FakeInteraction()

        await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertNotIn("file", call)
        self.assertNotIn("content", call)
        self._assert_no_mentions(call["allowed_mentions"])
        self.assertEqual(len(cog._match_metadata_cache), 0)

        embed = call["embed"]
        self.assertIsInstance(embed, discord.Embed)
        self.assertEqual(embed.title, "Zoidus: Defeat")
        self.assertIn("Calico", embed.description or "")
        self.assertIn("1/13/7", embed.description or "")
        self.assertIn("25,882 souls", embed.description or "")
        self.assertIn("33:08", embed.description or "")
        fields_by_name = {f.name: f.value for f in embed.fields}
        self.assertEqual(fields_by_name.get("Your team"), "Hidden King")
        self.assertEqual(fields_by_name.get("Enemy team"), "Archmother")
        self.assertEqual(embed.footer.text, "Match #155284374 \u00b7 Normal \u00b7 Ranked")

    async def test_fallback_embed_escapes_markdown_in_title(self) -> None:
        cog, _, _ = _make_cog(
            search_rows=[
                {
                    "account_id": 193776855,
                    "personaname": "*Zoidus_1*",
                    "matches_played_last_30d": 12,
                }
            ],
            metadata=DeadlockNotFoundError(),
        )
        interaction = _FakeInteraction()

        await cog.last.callback(cog, interaction, "*Zoidus_1*")

        embed = interaction.followup.calls[0]["embed"]
        self.assertIsInstance(embed, discord.Embed)
        self.assertEqual(embed.title, r"\*Zoidus\_1\*: Defeat")

    async def test_upload_discord_server_error_recovers_with_match_log_names(self) -> None:
        server_err = discord.DiscordServerError(
            types.SimpleNamespace(status=503, reason="Service Unavailable"),
            "upstream 503",
        )

        # Case 1: Empty placeholder -> edits original response with fallback embed, no resend.
        cog, _, _ = _make_cog()
        attempts: list[tuple[bool, bool]] = []

        class _FailingServerFollowup(_FakeFollowup):
            async def send(self, content=None, **kwargs):
                attempts.append(("file" in kwargs, "embed" in kwargs))
                if "file" in kwargs:
                    raise server_err
                await super().send(content, **kwargs)

        interaction = _FakeInteraction(
            original_response_message=_FakeOriginalResponse(embeds=[], attachments=[])
        )
        interaction.followup = _FailingServerFollowup()

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(attempts, [(True, False)])
        self.assertEqual(interaction.followup.calls, [])
        self.assertEqual(interaction.original_response_calls, 1)
        self.assertEqual(len(interaction.edited_original_responses), 1)
        edit_call = interaction.edited_original_responses[0]
        self.assertIsInstance(edit_call["embed"], discord.Embed)
        self.assertEqual(edit_call["attachments"], [])
        self._assert_no_mentions(edit_call["allowed_mentions"])
        joined = "\n".join(captured.output)
        self.assertIn("deadlock_match_card_upload_failed", joined)
        self.assertIn("DiscordServerError", joined)
        self.assertNotIn("deadlock_profile_card_upload", joined)

        # Case 2: Card already delivered -> skips edit and logs match-specific already_delivered.
        delivered_interaction = _FakeInteraction(
            original_response_message=_FakeOriginalResponse(
                embeds=[],
                attachments=[types.SimpleNamespace(filename="match_155284374.png")],
            )
        )
        delivered_interaction.followup = _FailingServerFollowup()
        with self.assertLogs("modules.deadlock.cog", level="WARNING") as delivered_logs:
            await cog.last.callback(cog, delivered_interaction, "Zoidus")

        self.assertEqual(delivered_interaction.original_response_calls, 1)
        self.assertEqual(delivered_interaction.edited_original_responses, [])
        delivered_joined = "\n".join(delivered_logs.output)
        self.assertIn("deadlock_match_card_upload_already_delivered", delivered_joined)
        self.assertNotIn("deadlock_profile_card_upload", delivered_joined)

        # Case 3: Recovery fetch fails -> logs match-specific recovery_failed.
        recovery_err = discord.HTTPException(
            types.SimpleNamespace(status=500, reason="Internal Server Error"),
            "fetch boom",
        )
        failed_recovery_interaction = _FakeInteraction(original_response_error=recovery_err)
        failed_recovery_interaction.followup = _FailingServerFollowup()
        with self.assertLogs("modules.deadlock.cog", level="WARNING") as failed_logs:
            await cog.last.callback(cog, failed_recovery_interaction, "Zoidus")

        failed_joined = "\n".join(failed_logs.output)
        self.assertIn("deadlock_match_card_upload_recovery_failed", failed_joined)
        self.assertIn("stage=fetch", failed_joined)
        self.assertNotIn("deadlock_profile_card_upload", failed_joined)

    async def test_upload_http_exception_falls_back_to_embed(self) -> None:
        cog, _, _ = _make_cog()
        attempts: list[tuple[bool, bool]] = []
        http_err = discord.HTTPException(
            types.SimpleNamespace(status=413, reason="Payload Too Large"),
            "file too large",
        )

        class _FailingHTTPFollowup(_FakeFollowup):
            async def send(self, content=None, **kwargs):
                attempts.append(("file" in kwargs, "embed" in kwargs))
                if "file" in kwargs:
                    raise http_err
                await super().send(content, **kwargs)

        interaction = _FakeInteraction()
        interaction.followup = _FailingHTTPFollowup()

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(attempts, [(True, False), (False, True)])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertNotIn("file", call)
        self.assertIsInstance(call["embed"], discord.Embed)
        self._assert_no_mentions(call["allowed_mentions"])
        joined = "\n".join(captured.output)
        self.assertIn("deadlock_match_card_upload_failed", joined)
        self.assertIn("HTTPException", joined)

    async def test_upload_client_connector_error_falls_back_to_embed(self) -> None:
        cog, _, _ = _make_cog()
        attempts: list[tuple[bool, bool]] = []
        conn_key = ConnectionKey("discord.com", 443, True, True, None, None, None)
        conn_err = aiohttp.ClientConnectorError(conn_key, OSError(111, "connection refused"))

        class _FailingConnectorFollowup(_FakeFollowup):
            async def send(self, content=None, **kwargs):
                attempts.append(("file" in kwargs, "embed" in kwargs))
                if "file" in kwargs:
                    raise conn_err
                await super().send(content, **kwargs)

        interaction = _FakeInteraction()
        interaction.followup = _FailingConnectorFollowup()

        with self.assertLogs("modules.deadlock.cog", level="WARNING") as captured:
            await cog.last.callback(cog, interaction, "Zoidus")

        self.assertEqual(attempts, [(True, False), (False, True)])
        self.assertEqual(interaction.original_response_calls, 0)
        self.assertEqual(len(interaction.followup.calls), 1)
        call = interaction.followup.calls[0]
        self.assertNotIn("file", call)
        self.assertIsInstance(call["embed"], discord.Embed)
        self._assert_no_mentions(call["allowed_mentions"])
        joined = "\n".join(captured.output)
        self.assertIn("deadlock_match_card_upload_failed", joined)
        self.assertIn("ClientConnectorError", joined)

    async def test_concurrent_first_calls_share_single_metadata_fetch(self) -> None:
        raw = _make_metadata(match_id=155284374)
        raw_info = raw["match_info"]
        assert isinstance(raw_info, dict)
        raw_info["damage_matrix"] = {"huge": [1, 2, 3]}
        cog, get_json_calls, _ = _make_cog(metadata=raw)
        orig_get_json = cog._get_json
        meta_started = asyncio.Event()
        meta_release = asyncio.Event()

        async def _blocking_get_json(endpoint_template, path, *, params=None, timeout=15.0):
            if endpoint_template == "/v1/matches/{match_id}/metadata":
                meta_started.set()
                await meta_release.wait()
            return await orig_get_json(endpoint_template, path, params=params, timeout=timeout)

        cog._get_json = _blocking_get_json  # type: ignore[method-assign]

        async def _release_after_start() -> None:
            await meta_started.wait()
            await asyncio.sleep(0)
            meta_release.set()

        first_result, second_result, _ = await asyncio.gather(
            cog._get_match_metadata(155284374),
            cog._get_match_metadata(155284374),
            _release_after_start(),
        )

        metadata_calls = [
            path for tpl, path, _ in get_json_calls if tpl == "/v1/matches/{match_id}/metadata"
        ]
        self.assertEqual(metadata_calls, ["/v1/matches/155284374/metadata"])
        expected_trimmed = deadlock_cog._trim_match_metadata(raw)
        self.assertEqual(first_result, expected_trimmed)
        self.assertEqual(second_result, expected_trimmed)
        self.assertNotIn("damage_matrix", first_result["match_info"])

    async def test_metadata_cache_expiry_refetches(self) -> None:
        cog, get_json_calls, _ = _make_cog()
        now_mono = 1000.0
        fake_time = types.SimpleNamespace(
            monotonic=lambda: now_mono,
            time=deadlock_cog.time.time,
        )

        with mock.patch.object(deadlock_cog, "time", fake_time):
            await cog._get_match_metadata(155284374)
            now_mono += CACHE_TTL_MATCH_METADATA_S - 1.0
            await cog._get_match_metadata(155284374)
            now_mono += 2.0
            await cog._get_match_metadata(155284374)

        metadata_calls = [
            path for tpl, path, _ in get_json_calls if tpl == "/v1/matches/{match_id}/metadata"
        ]
        self.assertEqual(
            metadata_calls,
            ["/v1/matches/155284374/metadata", "/v1/matches/155284374/metadata"],
        )

    async def test_metadata_cache_trims_unused_fields(self) -> None:
        raw = _make_metadata(match_id=155284374)
        raw_info = raw["match_info"]
        assert isinstance(raw_info, dict)
        raw_info["damage_matrix"] = {"huge": [1, 2, 3]}
        raw_info["match_paths"] = [{"x": 1, "y": 2}]
        raw_info["objectives"] = [{"team": 0, "destroyed_time_s": 500}]
        raw_info["mid_boss"] = [{"team_killed": 1, "destroyed_time_s": 900}]
        p0 = raw_info["players"][0]
        p0["custom_user_stats"] = {"unused": 999}
        p0["stats"][0]["shots_hit"] = 42
        p0["stats"][1]["shots_hit"] = 123
        p0["death_details"][0]["killer_player_slot"] = 7
        p0["items"][0]["upgrade_id"] = 55
        p0["player_rank_data"]["extra_rank_blob"] = "drop-me"

        cog, _, _ = _make_cog(metadata=raw)
        await cog._get_match_metadata(155284374)

        _, cached = cog._match_metadata_cache[155284374]
        cached_info = cached["match_info"]
        self.assertNotIn("damage_matrix", cached_info)
        self.assertNotIn("match_paths", cached_info)
        self.assertEqual(cached_info["objectives"], [{"team": 0, "destroyed_time_s": 500}])
        self.assertEqual(cached_info["mid_boss"], [{"team_killed": 1, "destroyed_time_s": 900}])
        cached_p0 = cached_info["players"][0]
        self.assertNotIn("custom_user_stats", cached_p0)
        self.assertEqual(cached_p0["stats"][0], {"time_stamp_s": 180, "net_worth": 1760})
        self.assertNotIn("shots_hit", cached_p0["stats"][1])
        self.assertEqual(cached_p0["stats"][1]["player_damage"], 16948)
        self.assertEqual(cached_p0["death_details"][0], {"game_time_s": 57})
        self.assertNotIn("upgrade_id", cached_p0["items"][0])
        self.assertNotIn("extra_rank_blob", cached_p0["player_rank_data"])

    async def test_hero_and_item_icon_caches_bound_capacity_and_drop_expired_on_write(self) -> None:
        cog, _, _ = _make_cog()
        now_mono = 500.0
        fake_time = types.SimpleNamespace(
            monotonic=lambda: now_mono,
            time=deadlock_cog.time.time,
        )

        with (
            mock.patch.object(deadlock_cog, "HERO_ICON_CACHE_MAX_ENTRIES", 3),
            mock.patch.object(deadlock_cog, "ITEM_ICON_CACHE_MAX_ENTRIES", 3),
            mock.patch.object(deadlock_cog, "time", fake_time),
        ):
            for hid in (1, 2, 3, 4):
                await cog._get_hero_icon(
                    hid,
                    f"https://assets-bucket.deadlock-api.com/hero_{hid}.png",
                )
            self.assertEqual(list(cog._hero_icon_cache.keys()), [2, 3, 4])

            # Advance past TTL and write one new entry -> expired entries are dropped on write.
            now_mono += CACHE_TTL_HERO_ICON_S + 1.0
            await cog._get_hero_icon(
                5,
                "https://assets-bucket.deadlock-api.com/hero_5.png",
            )
            self.assertEqual(list(cog._hero_icon_cache.keys()), [5])

            for iid in (10, 11, 12, 13):
                await cog._get_item_icon(
                    iid,
                    f"https://assets-bucket.deadlock-api.com/item_{iid}.png",
                )
            self.assertEqual(list(cog._item_icon_cache.keys()), [11, 12, 13])

            now_mono += CACHE_TTL_ITEM_ICON_S + 1.0
            await cog._get_item_icon(
                14,
                "https://assets-bucket.deadlock-api.com/item_14.png",
            )
            self.assertEqual(list(cog._item_icon_cache.keys()), [14])

    async def test_failed_hero_and_item_icon_fetches_are_not_cached(self) -> None:
        cog, _, _ = _make_cog()
        hero_url = "https://assets-bucket.deadlock-api.com/hero_79.png"
        item_url = "https://assets-bucket.deadlock-api.com/item_1001.png"
        hero_responses = iter([None, SAMPLE_ICON])
        item_responses = iter([None, SAMPLE_ICON])
        fetch_calls: list[str] = []

        async def _flaky_fetch_image(url, *, allowed_hosts=None, allow_steam_avatar=False):
            fetch_calls.append(str(url))
            if url == hero_url:
                return next(hero_responses)
            if url == item_url:
                return next(item_responses)
            raise AssertionError(f"Unexpected icon URL: {url}")

        cog._fetch_image_bytes = _flaky_fetch_image  # type: ignore[method-assign]

        self.assertIsNone(await cog._get_hero_icon(79, hero_url))
        self.assertNotIn(79, cog._hero_icon_cache)
        self.assertEqual(await cog._get_hero_icon(79, hero_url), SAMPLE_ICON)
        self.assertIn(79, cog._hero_icon_cache)
        self.assertEqual(await cog._get_hero_icon(79, hero_url), SAMPLE_ICON)

        self.assertIsNone(await cog._get_item_icon(1001, item_url))
        self.assertNotIn(1001, cog._item_icon_cache)
        self.assertEqual(await cog._get_item_icon(1001, item_url), SAMPLE_ICON)
        self.assertIn(1001, cog._item_icon_cache)
        self.assertEqual(await cog._get_item_icon(1001, item_url), SAMPLE_ICON)

        self.assertEqual(fetch_calls, [hero_url, hero_url, item_url, item_url])

    async def test_concurrent_hero_and_item_icon_fetches_share_single_fetch(self) -> None:
        cog, _, _ = _make_cog()
        hero_url = "https://assets-bucket.deadlock-api.com/hero_79.png"
        item_url = "https://assets-bucket.deadlock-api.com/item_1001.png"
        fetch_calls: list[str] = []
        started: dict[str, asyncio.Event] = {
            hero_url: asyncio.Event(),
            item_url: asyncio.Event(),
        }
        release: dict[str, asyncio.Event] = {
            hero_url: asyncio.Event(),
            item_url: asyncio.Event(),
        }

        async def _blocking_fetch_image(url, *, allowed_hosts=None, allow_steam_avatar=False):
            fetch_calls.append(str(url))
            started[str(url)].set()
            await release[str(url)].wait()
            return SAMPLE_ICON

        cog._fetch_image_bytes = _blocking_fetch_image  # type: ignore[method-assign]

        async def _release_after_start(url: str) -> None:
            await started[url].wait()
            await asyncio.sleep(0)
            release[url].set()

        hero_first, hero_second, _ = await asyncio.gather(
            cog._get_hero_icon(79, hero_url),
            cog._get_hero_icon(79, hero_url),
            _release_after_start(hero_url),
        )
        item_first, item_second, _ = await asyncio.gather(
            cog._get_item_icon(1001, item_url),
            cog._get_item_icon(1001, item_url),
            _release_after_start(item_url),
        )

        self.assertEqual(hero_first, SAMPLE_ICON)
        self.assertEqual(hero_second, SAMPLE_ICON)
        self.assertEqual(item_first, SAMPLE_ICON)
        self.assertEqual(item_second, SAMPLE_ICON)
        self.assertEqual(fetch_calls, [hero_url, item_url])


if __name__ == "__main__":
    unittest.main()
