"""Tests for modules.reaction_roles.cog and modules.reaction_roles.discord_ops."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import aiohttp
    import discord
    from discord.enums import ReactionType

    from aibot.core.channels import ChannelRecord, sync_guild_channels
    from aibot.core.config import Config
    from aibot.core.db import connect, transaction
    from aibot.core.migrate import migrate
    from aibot.core.reaction_roles import (
        KIND_BOTH,
        KIND_BURST,
        KIND_NORMAL,
        BindingInput,
        StagedBinding,
        compute_board_embed_length,
        create_board,
        enable_board,
        finalize_role_grant,
        get_board,
        get_catalog_status,
        get_member_role,
        list_bindings,
        list_guild_emojis,
        list_guild_roles,
        list_sources_for_board,
        pause_board,
        promote_board_bindings,
        record_confirmed_post_message,
        record_reaction_add,
        request_board_delete,
        request_board_retry,
        stage_board_edit,
        update_board_status,
    )
    from aibot.core.registry import MANIFESTS, seed_features, set_desired
    from modules.reaction_roles.cog import ReactionRoles
    from modules.reaction_roles.discord_ops import (
        build_board_embed,
        compute_live_board_embed_length,
        compute_unlocked_channels,
        evaluate_role_eligibility,
        footer_marker,
    )

    HAS_BOT_DEPS = True
except ModuleNotFoundError:
    HAS_BOT_DEPS = False


def _make_not_found(code: int, text: str = "Not Found") -> discord.NotFound:
    resp = SimpleNamespace(status=404, reason="Not Found")
    return discord.NotFound(resp, {"code": code, "message": text})


def _make_forbidden(text: str = "Forbidden") -> discord.Forbidden:
    resp = SimpleNamespace(status=403, reason="Forbidden")
    return discord.Forbidden(resp, {"code": 50013, "message": text})


def _make_http_error(status: int = 500, text: str = "Server Error") -> discord.HTTPException:
    resp = SimpleNamespace(status=status, reason="Error")
    return discord.HTTPException(resp, {"code": 0, "message": text})


class _FakeRole:
    def __init__(
        self,
        role_id: int,
        name: str,
        *,
        position: int = 1,
        permissions: int = 0,
        managed: bool = False,
        default: bool = False,
        color: int = 0,
    ) -> None:
        self.id = role_id
        self.name = name
        self.position = position
        self.permissions = discord.Permissions(permissions)
        self.managed = managed
        self._default = default
        self.color = SimpleNamespace(value=color)

    def is_default(self) -> bool:
        return self._default

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return getattr(other, "id", None) == self.id


class _FakeEmoji:
    def __init__(
        self,
        emoji_id: int,
        name: str,
        *,
        animated: bool = False,
        available: bool = True,
        usable: bool = True,
    ) -> None:
        self.id = emoji_id
        self.name = name
        self.animated = animated
        self.available = available
        self._usable = usable

    def is_usable(self) -> bool:
        return self._usable


class _FakeMember:
    def __init__(
        self,
        user_id: int,
        *,
        roles: list[_FakeRole] | None = None,
        joined_at: datetime | None = None,
        bot: bool = False,
        guild: object | None = None,
        guild_permissions: discord.Permissions | None = None,
    ) -> None:
        self.id = user_id
        self.roles: list[_FakeRole] = list(roles or [])
        self.joined_at = joined_at or datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.bot = bot
        self.guild = guild
        self.guild_permissions = guild_permissions or discord.Permissions.none()
        self.add_calls: list[int] = []
        self.remove_calls: list[int] = []
        self.add_hook = None
        self.remove_hook = None

    @property
    def top_role(self) -> _FakeRole:
        if not self.roles:
            return _FakeRole(0, "@everyone", position=0, default=True)
        return max(self.roles, key=lambda r: r.position)

    async def add_roles(self, *roles, reason=None) -> None:
        _ = reason
        for role in roles:
            self.add_calls.append(int(role.id))
            if self.add_hook is not None:
                await self.add_hook(self, role)
            if not any(r.id == role.id for r in self.roles):
                self.roles.append(role)

    async def remove_roles(self, *roles, reason=None) -> None:
        _ = reason
        for role in roles:
            self.remove_calls.append(int(role.id))
            if self.remove_hook is not None:
                await self.remove_hook(self, role)
            self.roles = [r for r in self.roles if r.id != role.id]


class _FakeReaction:
    def __init__(
        self,
        emoji: object,
        *,
        normal_users: list[object] | None = None,
        burst_users: list[object] | None = None,
        me: bool = False,
        users_hook=None,
    ) -> None:
        self.emoji = emoji
        self.normal_users = list(normal_users or [])
        self.burst_users = list(burst_users or [])
        self.me = me
        self.users_hook = users_hook
        self.users_calls: list[object] = []
        self.users_page_calls: list[dict[str, object]] = []

    @property
    def normal_count(self) -> int:
        return len(self.normal_users)

    @property
    def burst_count(self) -> int:
        return len(self.burst_users)

    def users(self, *, limit=None, after=None, type=None):
        self.users_calls.append(type)
        after_id = getattr(after, "id", after)
        self.users_page_calls.append({"limit": limit, "after": after_id, "type": type})

        async def _gen():
            if self.users_hook is not None:
                await self.users_hook(self, type)
            items = list(
                self.burst_users
                if type == ReactionType.burst
                else self.normal_users
            )
            items.sort(key=lambda u: int(getattr(u, "id", 0)))
            if after_id is not None:
                items = [u for u in items if int(getattr(u, "id", 0)) > int(after_id)]
            if limit is not None:
                items = items[: int(limit)]
            # Mirror discord.py Reaction.users which yields each page in reversed order.
            for u in reversed(items):
                yield u

        return _gen()


class _FakeMessage:
    def __init__(
        self,
        msg_id: int,
        author_id: int,
        *,
        embeds: list[object] | None = None,
        reactions: list[_FakeReaction] | None = None,
    ) -> None:
        self.id = msg_id
        self.author = SimpleNamespace(id=author_id)
        self.embeds = list(embeds or [])
        self.reactions: list[_FakeReaction] = list(reactions or [])
        self.edited_embeds: list[object] = []
        self.added_reactions: list[object] = []
        self.removed_reactions: list[tuple[object, object]] = []
        self.deleted = False
        self.edit_hook = None
        self.delete_hook = None
        self.add_reaction_hook = None
        self.remove_reaction_hook = None

    async def edit(self, *, embed=None, allowed_mentions=None) -> None:
        _ = allowed_mentions
        if self.edit_hook is not None:
            await self.edit_hook(self, embed)
        if embed is not None:
            self.embeds = [embed]
            self.edited_embeds.append(embed)

    async def delete(self) -> None:
        if self.delete_hook is not None:
            await self.delete_hook(self)
        self.deleted = True

    async def add_reaction(self, emoji: object) -> None:
        if self.add_reaction_hook is not None:
            await self.add_reaction_hook(self, emoji)
        self.added_reactions.append(emoji)
        self.reactions.append(_FakeReaction(emoji, me=True))

    async def remove_reaction(self, emoji: object, member: object) -> None:
        if self.remove_reaction_hook is not None:
            await self.remove_reaction_hook(self, emoji, member)
        self.removed_reactions.append((emoji, member))


class _FakeChannel:
    def __init__(
        self,
        channel_id: int,
        name: str,
        *,
        kind: str = "text",
        overwrites: dict | None = None,
        category: object | None = None,
        permissions_synced: bool = False,
        bot_perms: discord.Permissions | None = None,
    ) -> None:
        self.id = channel_id
        self.name = name
        self.type = SimpleNamespace(name=kind)
        self.overwrites = dict(overwrites or {})
        self.category = category
        self.permissions_synced = permissions_synced
        self._bot_perms = (
            bot_perms
            if bot_perms is not None
            else discord.Permissions(
                view_channel=True,
                send_messages=True,
                embed_links=True,
                read_message_history=True,
                add_reactions=True,
            )
        )
        self.messages: dict[int, _FakeMessage] = {}
        self.history_messages: list[_FakeMessage] = []
        self.history_calls: list[dict] = []
        self.history_error: Exception | None = None
        self.fetch_error: Exception | None = None

    def permissions_for(self, _member: object) -> discord.Permissions:
        return self._bot_perms

    async def fetch_message(self, msg_id: int) -> _FakeMessage:
        if self.fetch_error is not None:
            raise self.fetch_error
        msg = self.messages.get(int(msg_id))
        if msg is None:
            raise _make_not_found(10008, "Unknown Message")
        return msg

    def history(self, *, limit=None, after=None, oldest_first=False):
        self.history_calls.append(
            {"limit": limit, "after": getattr(after, "id", None), "oldest_first": oldest_first}
        )

        async def _gen():
            if self.history_error is not None:
                raise self.history_error
            after_id = int(after.id) if after is not None else 0
            for m in list(self.history_messages):
                if m.id > after_id:
                    yield m

        return _gen()


class _FakeGuild:
    def __init__(self, guild_id: int = 1001, bot_user_id: int = 999) -> None:
        self.id = guild_id
        self.unavailable = False
        self.default_role = _FakeRole(
            guild_id,
            "@everyone",
            position=0,
            permissions=discord.Permissions(view_channel=True, send_messages=True).value,
            default=True,
        )
        self.bot_role = _FakeRole(
            9000,
            "BotRole",
            position=50,
            permissions=discord.Permissions(manage_roles=True).value,
        )
        self.me = _FakeMember(
            bot_user_id,
            roles=[self.default_role, self.bot_role],
            bot=True,
            guild=self,
            guild_permissions=discord.Permissions(manage_roles=True),
        )
        self.roles: list[_FakeRole] = [self.default_role, self.bot_role]
        self.channels: list[_FakeChannel] = []
        self.categories: list[_FakeChannel] = []
        self.emojis: list[_FakeEmoji] = []
        self.members: dict[int, _FakeMember] = {bot_user_id: self.me}
        self.fetch_member_errors: dict[int, Exception] = {}
        self.fetch_channel_errors: dict[int, Exception] = {}

    def get_role(self, role_id: int) -> _FakeRole | None:
        for r in self.roles:
            if r.id == int(role_id):
                return r
        return None

    def get_channel(self, channel_id: int) -> _FakeChannel | None:
        for c in self.channels:
            if c.id == int(channel_id):
                return c
        return None

    async def fetch_channel(self, channel_id: int) -> _FakeChannel:
        err = self.fetch_channel_errors.get(int(channel_id))
        if err is not None:
            raise err
        ch = self.get_channel(channel_id)
        if ch is None:
            raise _make_not_found(10003, "Unknown Channel")
        return ch

    def get_member(self, user_id: int) -> _FakeMember | None:
        return self.members.get(int(user_id))

    async def fetch_member(self, user_id: int) -> _FakeMember:
        err = self.fetch_member_errors.get(int(user_id))
        if err is not None:
            raise err
        m = self.members.get(int(user_id))
        if m is None:
            raise _make_not_found(10007, "Unknown Member")
        return m


class _FakeHTTP:
    def __init__(self, guild: _FakeGuild, bot_user_id: int) -> None:
        self.guild = guild
        self.bot_user_id = bot_user_id
        self.requests: list[tuple[object, dict]] = []
        self.next_msg_id = 50000
        self.hook = None

    async def request(self, route: object, *, json: dict | None = None):
        self.requests.append((route, dict(json or {})))
        if self.hook is not None:
            return await self.hook(route, json)
        self.next_msg_id += 1
        mid = self.next_msg_id
        ch_id = getattr(route, "channel_id", None)
        ch = self.guild.get_channel(int(ch_id)) if ch_id is not None else None
        embeds = [discord.Embed.from_dict(e) for e in (json or {}).get("embeds", [])]
        msg = _FakeMessage(mid, self.bot_user_id, embeds=embeds)
        if ch is not None:
            ch.messages[mid] = msg
            ch.history_messages.insert(0, msg)
        return {"id": str(mid)}


class _FakeBot:
    def __init__(self, conn, guild: _FakeGuild, *, members_intent_status: str = "off") -> None:
        self.conn = conn
        self.config = Config(
            env="test",
            db_path=Path(":memory:"),
            guild_id=guild.id,
            discord_token=None,
            log_level="WARNING",
        )
        self.guild = guild
        self.user = SimpleNamespace(id=guild.me.id)
        self.http = _FakeHTTP(guild, guild.me.id)
        self.started_at = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
        self.members_intent_status = members_intent_status
        self.members_intent_enabled = members_intent_status == "enabled"
        self._ready = True
        self._closed = False

    def get_guild(self, guild_id: int) -> _FakeGuild | None:
        return self.guild if int(guild_id) == self.guild.id else None

    def is_ready(self) -> bool:
        return self._ready

    def is_closed(self) -> bool:
        return self._closed


def _raw_payload(
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    user_id: int,
    emoji_name: str,
    emoji_id: int | None = None,
    member: object | None = None,
    burst: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        emoji=SimpleNamespace(name=emoji_name, id=emoji_id),
        member=member,
        burst=burst,
        type=ReactionType.burst if burst else ReactionType.normal,
    )


@unittest.skipUnless(HAS_BOT_DEPS, "discord.py is not installed")
class TestReactionRolesCog(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmp.name) / "cog.db")
        migrate(self.conn)
        seed_features(self.conn, MANIFESTS)
        set_desired(self.conn, "reaction_roles", True, actor="test", manifests=MANIFESTS)

        self.guild = _FakeGuild(guild_id=1001, bot_user_id=999)
        self.role_a = _FakeRole(3001, "Alpha", position=5)
        self.role_b = _FakeRole(3002, "Beta", position=4)
        self.guild.roles.extend([self.role_a, self.role_b])
        self.channel = _FakeChannel(2001, "roles", kind="text")
        self.guild.channels.append(self.channel)
        self.emoji_party = _FakeEmoji(4001, "party")
        self.guild.emojis.append(self.emoji_party)

        self.bot = _FakeBot(self.conn, self.guild)
        self.cog = ReactionRoles(self.bot, worker_interval=60.0)
        self.cog._gateway_connected = True
        self.cog.publish_catalogs()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _create_and_apply_board(
        self,
        bindings: list[BindingInput] | None = None,
        *,
        create_key: str = "ck_default_001",
    ):
        board, _ = create_board(
            self.conn,
            guild_id=self.guild.id,
            channel_id=self.channel.id,
            title="Roles",
            description="React to pick a role.",
            bindings=bindings or [BindingInput(0, "👍", "3001")],
            create_key=create_key,
            actor="admin",
        )
        return board

    async def test_role_eligibility_permissions_overwrites_and_unlocked_channels(self) -> None:
        # @everyone already has mention_everyone (non-allowlisted) at guild level.
        self.guild.default_role.permissions = discord.Permissions(
            view_channel=True,
            send_messages=True,
            mention_everyone=True,
        )
        # Role repeating @everyone's mention_everyone bit is ACCEPTED.
        role_repeat = _FakeRole(
            3100,
            "RepeatsEveryone",
            position=3,
            permissions=discord.Permissions(mention_everyone=True, send_messages=True).value,
        )
        ok, reason = evaluate_role_eligibility(self.guild, role_repeat)
        self.assertTrue(ok, msg=reason)

        # Role adding a disallowed guild bit (kick_members) is REJECTED.
        role_kick = _FakeRole(
            3101,
            "AddsKick",
            position=3,
            permissions=discord.Permissions(kick_members=True).value,
        )
        ok_kick, reason_kick = evaluate_role_eligibility(self.guild, role_kick)
        self.assertFalse(ok_kick)
        self.assertIn("kick_members", reason_kick or "")

        # Role adding an unknown bit (1 << 60) is REJECTED.
        role_unknown = _FakeRole(3102, "UnknownBit", position=3, permissions=(1 << 60))
        ok_unk, reason_unk = evaluate_role_eligibility(self.guild, role_unknown)
        self.assertFalse(ok_unk)
        self.assertIn("unknown_bits", reason_unk or "")

        # Role whose direct channel overwrite allows mention_everyone (even though @everyone has it at guild level) is REJECTED.
        ch_ow = _FakeChannel(
            2050,
            "ann",
            kind="text",
            overwrites={
                role_repeat: discord.PermissionOverwrite(mention_everyone=True),
            },
        )
        self.guild.channels.append(ch_ow)
        ok_ow, reason_ow = evaluate_role_eligibility(self.guild, role_repeat)
        self.assertFalse(ok_ow)
        self.assertIn("mention_everyone", reason_ow or "")
        self.guild.channels.remove(ch_ow)

        # Unlocked channels: private channel hidden from @everyone, unlocked by role_a via synced category.
        cat = _FakeChannel(
            2900,
            "SecretCat",
            kind="category",
            overwrites={
                self.guild.default_role: discord.PermissionOverwrite(view_channel=False),
                self.role_a: discord.PermissionOverwrite(view_channel=True),
            },
        )
        ch_secret = _FakeChannel(
            2901,
            "alpha-secret",
            kind="text",
            category=cat,
            permissions_synced=True,
        )
        self.guild.channels.append(ch_secret)
        unlocked = compute_unlocked_channels(self.guild, self.role_a)
        self.assertEqual(unlocked, ({"id": "2901", "name": "alpha-secret"},))

        # Make previously eligible role_a unsafe (via guild perm or direct overwrite): add, retry, rejoin all skip grant.
        board = self._create_and_apply_board(create_key="ck_elig_runtime")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None

        member = _FakeMember(7001, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7001] = member

        # First confirm a grant on role_a so we can test rejoin skip later too.
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7001,
                emoji_name="👍",
                member=member,
            )
        )
        self.assertEqual(member.add_calls, [3001])

        # Now add a disallowed direct channel overwrite to role_a.
        self.channel.overwrites[self.role_a] = discord.PermissionOverwrite(manage_messages=True)
        member2 = _FakeMember(7002, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7002] = member2
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7002,
                emoji_name="👍",
                member=member2,
            )
        )
        self.assertEqual(member2.add_calls, [])
        self.assertEqual(list_bindings(self.conn, board.id)[0].warning_code, "role_ineligible")

        # Rejoin for member 7001 also skips grant when role_a is unsafe.
        member_rejoin = _FakeMember(
            7001,
            roles=[self.guild.default_role],
            joined_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            guild=self.guild,
        )
        self.guild.members[7001] = member_rejoin
        restored = await self.cog.reconcile_member_rejoin(member_rejoin)
        self.assertEqual(restored, 0)
        self.assertEqual(member_rejoin.add_calls, [])

    async def test_missed_opt_out_reconciled_before_rejoin_and_resume_skips_sweep(self) -> None:
        board = self._create_and_apply_board(create_key="ck_rejoin_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m1 = _FakeMember(
            7101,
            roles=[self.guild.default_role],
            joined_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            guild=self.guild,
        )
        m2 = _FakeMember(
            7102,
            roles=[self.guild.default_role],
            joined_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            guild=self.guild,
        )
        self.guild.members[7101] = m1
        self.guild.members[7102] = m2

        for m in (m1, m2):
            await self.cog.on_raw_reaction_add(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg.id,
                    user_id=m.id,
                    emoji_name="👍",
                    member=m,
                )
            )
        self.assertEqual(m1.add_calls, [3001])
        self.assertEqual(m2.add_calls, [3001])

        # While disconnected/paused: m1 removes reaction (still holds role); m2 keeps reaction, leaves & rejoins (lost role).
        m2.roles = [self.guild.default_role]
        m2.joined_at = datetime(2026, 3, 1, tzinfo=timezone.utc)
        msg.reactions = [_FakeReaction("👍", normal_users=[m2], me=True)]

        # READY triggers lifecycle sync: catch-up retires m1 & removes role, then rejoin sweep restores m2!
        await self.cog.on_ready()
        self.assertEqual(m1.remove_calls, [3001])
        self.assertIsNone(get_member_role(self.conn, "7101", "3001"))
        self.assertEqual(m2.add_calls, [3001, 3001])
        self.assertEqual(get_member_role(self.conn, "7102", "3001").joined_at, "2026-03-01T00:00:00.000000+00:00")

        # Disconnect invalidates catalog readiness; RESUME restores readiness WITHOUT a new scan or sweep.
        await self.cog.on_disconnect()
        self.assertFalse(get_catalog_status(self.conn).ready)
        users_before = len(msg.reactions[0].users_calls)
        await self.cog.on_resumed()
        self.assertTrue(get_catalog_status(self.conn).ready)
        self.assertFalse(self.cog._rejoin_sweep_pending)
        self.assertEqual(len(msg.reactions[0].users_calls), users_before)

    async def test_interleaved_sqlite_writer_commits_independently(self) -> None:
        board = self._create_and_apply_board(create_key="ck_tx_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None

        started = asyncio.Event()
        release = asyncio.Event()

        async def _hold_add(_member, _role) -> None:
            started.set()
            await release.wait()
            raise _make_http_error(500, "discord failed")

        member = _FakeMember(7201, roles=[self.guild.default_role], guild=self.guild)
        member.add_hook = _hold_add
        self.guild.members[7201] = member

        task = asyncio.create_task(
            self.cog.on_raw_reaction_add(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=int(board.message_id),
                    user_id=7201,
                    emoji_name="👍",
                    member=member,
                )
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Shared connection MUST NOT be inside an active transaction during the Discord await!
        self.assertFalse(self.conn.in_transaction)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO config (key, value_json) VALUES ('interleaved_key', '\"ok\"')"
            )

        release.set()
        await task

        # Independent write survived failure during reaction finalization.
        row = self.conn.execute(
            "SELECT value_json FROM config WHERE key = 'interleaved_key'"
        ).fetchone()
        self.assertEqual(row["value_json"], '"ok"')

    async def test_definitive_member_and_role_404_end_pending_work(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_404_001",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None

        # Departed first-grant candidate gets member 404 (10007): provisional row & sources deleted!
        m_depart = _FakeMember(7301, roles=[self.guild.default_role], guild=self.guild)

        async def _member_404(_m, _r) -> None:
            raise _make_not_found(10007, "Unknown Member")

        m_depart.add_hook = _member_404
        self.guild.members[7301] = m_depart
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7301,
                emoji_name="👍",
                member=m_depart,
            )
        )
        self.assertIsNone(get_member_role(self.conn, "7301", "3001"))
        self.assertEqual(list_sources_for_board(self.conn, board.id), [])

        # Rerun drain: no repeated writes!
        await self.cog.drain_pending_role_writes()
        self.assertEqual(len(m_depart.add_calls), 1)

        # Rejoin performs NO restore because first grant was never confirmed.
        m_depart.add_hook = None
        m_depart.joined_at = datetime(2026, 5, 1, tzinfo=timezone.utc)
        self.assertEqual(await self.cog.reconcile_member_rejoin(m_depart), 0)
        self.assertEqual(len(m_depart.add_calls), 1)

        # Later eligible add grants normally.
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7301,
                emoji_name="👍",
                member=m_depart,
            )
        )
        self.assertEqual(len(m_depart.add_calls), 2)
        self.assertTrue(get_member_role(self.conn, "7301", "3001").confirmed)

        # Remove 404 (member left before opt-out removal) ends pending remove cleanly.
        self.guild.members.pop(7301)
        await self.cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7301,
                emoji_name="👍",
            )
        )
        self.assertIsNone(get_member_role(self.conn, "7301", "3001"))

        # Role 404 (10011) invalidates binding & deletes member_role row.
        m_role404 = _FakeMember(7302, roles=[self.guild.default_role], guild=self.guild)

        async def _role_404(_m, _r) -> None:
            raise _make_not_found(10011, "Unknown Role")

        m_role404.add_hook = _role_404
        self.guild.members[7302] = m_role404
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
                user_id=7302,
                emoji_name="🔥",
                member=m_role404,
            )
        )
        self.assertIsNone(get_member_role(self.conn, "7302", "3002"))
        b_fire = [b for b in list_bindings(self.conn, board.id) if b.role_id == "3002"][0]
        self.assertEqual(b_fire.warning_code, "role_missing")

    async def test_uncertain_post_recovery_nonce_payload_and_retry(self) -> None:
        # 1. Ordinary post performs NO pre-send history fetch and sends enforce_nonce payload.
        board_ok = self._create_and_apply_board(create_key="ck_post_ok_01")
        await self.cog.reconcile_board(board_ok.id)
        self.assertEqual(self.channel.history_calls, [])
        self.assertEqual(len(self.bot.http.requests), 1)
        route, payload = self.bot.http.requests[0]
        self.assertEqual(route.method, "POST")
        self.assertEqual(route.path, "/channels/{channel_id}/messages")
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        self.assertTrue(payload["enforce_nonce"])
        self.assertLessEqual(len(payload["nonce"]), 25)
        saved_ok = get_board(self.conn, board_ok.id)
        assert saved_ok is not None
        self.assertIsNotNone(saved_ok.post_history_after)
        self.assertEqual(saved_ok.post_nonce, payload["nonce"])

        # 2. Uncertain post: remote creates message, local times out -> recovery adopts matching bot post past look-alike!
        board_unc = self._create_and_apply_board(create_key="ck_post_unc_01")
        remote_created_id = discord.utils.time_snowflake(datetime.now(timezone.utc)) + 100

        async def _timeout_after_remote(_route, req_json):
            embeds = [discord.Embed.from_dict(e) for e in req_json["embeds"]]
            real_msg = _FakeMessage(remote_created_id, self.bot.user.id, embeds=embeds)
            lookalike = _FakeMessage(remote_created_id + 1, 77777, embeds=embeds)
            unrelated = _FakeMessage(remote_created_id + 2, self.bot.user.id, embeds=[])
            self.channel.messages[remote_created_id] = real_msg
            self.channel.history_messages = [unrelated, lookalike, real_msg]
            raise asyncio.TimeoutError("simulated local timeout")

        self.bot.http.hook = _timeout_after_remote
        await self.cog.reconcile_board(board_unc.id)
        mid_state = get_board(self.conn, board_unc.id)
        assert mid_state is not None
        self.assertIsNone(mid_state.message_id)
        self.assertEqual(mid_state.post_attempt_state, "uncertain")
        self.assertEqual(mid_state.state, "error")

        # Lost history access CANNOT authorize a second POST!
        self.bot.http.hook = None
        orig_perms = self.channel._bot_perms
        self.channel._bot_perms = discord.Permissions(view_channel=True, send_messages=True, embed_links=True)
        http_count_before = len(self.bot.http.requests)
        await self.cog.reconcile_board(board_unc.id)
        self.assertEqual(len(self.bot.http.requests), http_count_before)
        self.assertEqual(get_board(self.conn, board_unc.id).warning_code, "history_unavailable")

        # Restore access: restart/recovery adopts exact bot message (ignoring look-alike) & finishes seeding!
        self.channel._bot_perms = orig_perms
        await self.cog.run_lifecycle_sync()
        recovered = get_board(self.conn, board_unc.id)
        assert recovered is not None
        self.assertEqual(recovered.message_id, str(remote_created_id))
        self.assertEqual(recovered.applied_revision, 1)
        self.assertEqual(len(self.bot.http.requests), http_count_before)
        self.assertEqual(len(self.channel.messages[remote_created_id].added_reactions), 1)

        # 3. Complete authorized lookup finding NO match lets explicit Retry post with new nonce & same footer.
        board_miss = self._create_and_apply_board(create_key="ck_post_miss_01")

        async def _timeout_no_remote(_route, _req_json):
            raise asyncio.TimeoutError("lost before remote")

        self.bot.http.hook = _timeout_no_remote
        await self.cog.reconcile_board(board_miss.id)
        first_nonce = get_board(self.conn, board_miss.id).post_nonce
        self.bot.http.hook = None
        self.channel.history_messages = []

        # Recovery lookup completes with no match -> lookup_empty, NO automatic re-post!
        http_before_lookup = len(self.bot.http.requests)
        await self.cog.reconcile_board(board_miss.id)
        self.assertEqual(len(self.bot.http.requests), http_before_lookup)
        after_lookup = get_board(self.conn, board_miss.id)
        assert after_lookup is not None
        self.assertEqual(after_lookup.post_attempt_state, "lookup_empty")

        # Explicit Retry posts with new nonce and same footer marker!
        request_board_retry(self.conn, board_id=board_miss.id, guild_id=self.guild.id, expected_revision=1)
        await self.cog.reconcile_board(board_miss.id)
        self.assertEqual(len(self.bot.http.requests), http_before_lookup + 1)
        _, retry_payload = self.bot.http.requests[-1]
        self.assertNotEqual(retry_payload["nonce"], first_nonce)
        self.assertEqual(retry_payload["embeds"][0]["footer"]["text"], footer_marker("ck_post_miss_01"))
        self.assertIsNotNone(get_board(self.conn, board_miss.id).message_id)

    async def test_pending_edit_unreact_pause_wins_and_superseding_save_wins(self) -> None:
        board = self._create_and_apply_board(create_key="ck_races_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m1 = _FakeMember(7401, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7401] = m1
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7401,
                emoji_name="👍",
                member=m1,
            )
        )
        self.assertEqual(m1.add_calls, [3001])

        # Stage edit rev 2 and hold message.edit in flight.
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Desc v2",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )
        edit_started = asyncio.Event()
        edit_release = asyncio.Event()

        async def _hold_edit(_msg, _embed) -> None:
            edit_started.set()
            await edit_release.wait()

        msg.edit_hook = _hold_edit
        apply_task = asyncio.create_task(self.cog.reconcile_board(board.id))
        await asyncio.wait_for(edit_started.wait(), timeout=2.0)

        # Unreact during pending edit removes last-source role against applied binding.
        await self.cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7401,
                emoji_name="👍",
            )
        )
        self.assertEqual(m1.remove_calls, [3001])

        # Superseding Save (rev 3) arrives between Discord edit and promotion.
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=2,
            title="Roles v3",
            description="Desc v3",
            bindings=[BindingInput(0, "👍", "3001")],
            actor="admin",
        )
        edit_release.set()
        await apply_task

        # Stale rev 2 MUST NOT have promoted applied_revision or added 🔥!
        after_stale = get_board(self.conn, board.id)
        assert after_stale is not None
        self.assertEqual(after_stale.applied_revision, 1)
        self.assertEqual([b.emoji_key for b in list_bindings(self.conn, board.id)], ["unicode:👍"])

        # Pause arrives while rev 3 is editing.
        edit_started.clear()
        edit_release.clear()
        apply_v3 = asyncio.create_task(self.cog.reconcile_board(board.id))
        await asyncio.wait_for(edit_started.wait(), timeout=2.0)
        paused = pause_board(self.conn, board_id=board.id, guild_id=self.guild.id, actor="admin")
        self.assertEqual(paused.revision, 4)
        self.assertFalse(paused.enabled)
        edit_release.set()
        await apply_v3

        # Stale rev 3 MUST NOT have promoted or reversed Pause!
        after_pause = get_board(self.conn, board.id)
        assert after_pause is not None
        self.assertFalse(after_pause.enabled)
        self.assertEqual(after_pause.applied_revision, 1)
        self.assertTrue(after_pause.has_pending_edit)

        # Next pass applies preserved staged edit rev 3 under revision 4 while remaining paused!
        msg.edit_hook = None
        # Also simulate partial seed failure on add_reaction -> catch-up still runs!
        await self.cog.reconcile_board(board.id)
        final_board = get_board(self.conn, board.id)
        assert final_board is not None
        self.assertEqual(final_board.applied_revision, 4)
        self.assertEqual(final_board.state, "paused")
        self.assertEqual(final_board.catchup_revision, 4)

    async def test_scan_concurrency_add_remove_and_clear_invalidation(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_scan_001",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m_add = _FakeMember(7501, roles=[self.guild.default_role], guild=self.guild)
        m_rem = _FakeMember(7502, roles=[self.guild.default_role], guild=self.guild)
        m_clear_known = _FakeMember(7503, roles=[self.guild.default_role], guild=self.guild)
        m_clear_cand = _FakeMember(7504, roles=[self.guild.default_role], guild=self.guild)
        for m in (m_add, m_rem, m_clear_known, m_clear_cand):
            self.guild.members[m.id] = m

        # m_rem and m_clear_known already have confirmed sources.
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7502,
                emoji_name="👍",
                member=m_rem,
            )
        )
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7503,
                emoji_name="🔥",
                member=m_clear_known,
            )
        )

        # Hold scan mid-paging on 👍:
        # - page shows m_rem present, m_add absent
        # - while paused: m_add reacts (raw add), m_rem unreacts (raw remove)
        # - scan finishes -> m_add survives, m_rem stays retired (not resurrected)!
        scan_paused = asyncio.Event()
        scan_resume = asyncio.Event()

        async def _hook_thumb(_rxn, r_type) -> None:
            if r_type == ReactionType.normal:
                scan_paused.set()
                await scan_resume.wait()

        rxn_thumb = _FakeReaction("👍", normal_users=[m_rem], me=True, users_hook=_hook_thumb)
        rxn_fire = _FakeReaction("🔥", normal_users=[m_clear_known, m_clear_cand], me=True)
        msg.reactions = [rxn_thumb, rxn_fire]

        scan_task = asyncio.create_task(self.cog.run_board_catchup(board.id))
        await asyncio.wait_for(scan_paused.wait(), timeout=2.0)

        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7501,
                emoji_name="👍",
                member=m_add,
            )
        )
        await self.cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7502,
                emoji_name="👍",
            )
        )
        # Clear-emoji on 🔥 while scan is in progress.
        await self.cog.on_raw_reaction_clear_emoji(
            SimpleNamespace(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                emoji=SimpleNamespace(name="🔥", id=None),
            )
        )
        scan_resume.set()
        await scan_task

        # m_add survived! m_rem stayed retired!
        self.assertIsNotNone(get_member_role(self.conn, "7501", "3001"))
        self.assertIsNone(get_member_role(self.conn, "7502", "3001"))
        # 🔥 was invalidated by clear-emoji: m_clear_known was removed and NOT resurrected, m_clear_cand NOT granted!
        self.assertEqual(m_clear_known.remove_calls, [3002])
        self.assertIsNone(get_member_role(self.conn, "7503", "3002"))
        self.assertEqual(m_clear_cand.add_calls, [])
        self.assertIsNone(get_member_role(self.conn, "7504", "3002"))

        # Fresh scan after clear can process later reactions on 🔥.
        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_add], me=True),
            _FakeReaction("🔥", normal_users=[m_clear_cand], me=True),
        ]
        await self.cog.run_board_catchup(board.id)
        self.assertEqual(m_clear_cand.add_calls, [3002])

    async def test_catchup_ordinary_vs_fresh_add_and_incomplete_promotion_check(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_fresh_001",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m_missed = _FakeMember(7601, roles=[self.guild.default_role], guild=self.guild)
        m_preexisting = _FakeMember(7602, roles=[self.guild.default_role], guild=self.guild)
        m_other_bot = _FakeMember(7603, roles=[self.guild.default_role], bot=True, guild=self.guild)
        for m in (m_missed, m_preexisting, m_other_bot):
            self.guild.members[m.id] = m

        # Ordinary binding with ZERO prior sources grants missed opt-in during catch-up!
        msg.reactions = [_FakeReaction("👍", normal_users=[m_missed], me=True)]
        await self.cog.run_board_catchup(board.id)
        self.assertEqual(m_missed.add_calls, [3001])

        # Stage Save that:
        # 1. Remaps 👍 -> 3002
        # 2. Adds 🔥 -> 3001 where 🔥 ALREADY has a burst-only non-bot reaction (m_preexisting)
        # 3. Adds ⭐ -> 3001 where ⭐ only has another bot's reaction (m_other_bot) -> flag stays UNSET!
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Updated",
            bindings=[
                BindingInput(0, "👍", "3002"),
                BindingInput(1, "🔥", "3001"),
                BindingInput(2, "⭐", "3001"),
            ],
            actor="admin",
        )

        # If promotion-time reaction check fails, treat as retryable failure before promotion.
        async def _fail_check(_rxn, _rtype) -> None:
            raise _make_http_error(500, "users failed")

        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_missed], me=True),
            _FakeReaction("🔥", burst_users=[m_preexisting], users_hook=_fail_check),
            _FakeReaction("⭐", normal_users=[m_other_bot]),
        ]
        await self.cog.reconcile_board(board.id)
        failed = get_board(self.conn, board.id)
        assert failed is not None
        self.assertEqual(failed.state, "error")
        self.assertEqual(failed.applied_revision, 1)  # Applied bindings stayed untouched!

        # Now allow reaction check to succeed and Retry.
        msg.reactions[1].users_hook = None
        request_board_retry(self.conn, board_id=board.id, guild_id=self.guild.id, expected_revision=2)
        await self.cog.reconcile_board(board.id)

        promoted = get_board(self.conn, board.id)
        assert promoted is not None
        self.assertEqual(promoted.applied_revision, 2)
        by_key = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        self.assertTrue(by_key["unicode:👍"].require_fresh_add)   # remapped
        self.assertTrue(by_key["unicode:🔥"].require_fresh_add)   # had burst-only non-bot reaction
        self.assertFalse(by_key["unicode:⭐"].require_fresh_add)  # only other bot reacted

        # Catch-up skipped pre-remap m_missed on 👍 and pre-existing m_preexisting on 🔥!
        self.assertEqual(m_preexisting.add_calls, [])
        self.assertIsNone(get_member_role(self.conn, "7601", "3002"))

        # Fresh gateway add grants and records only its qualifying bit!
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=7602,
                emoji_name="🔥",
                member=m_preexisting,
                burst=True,
            )
        )
        self.assertEqual(m_preexisting.add_calls, [3001])
        src_fire = [s for s in list_sources_for_board(self.conn, board.id) if s.member_id == "7602"][0]
        self.assertEqual(src_fire.kinds, KIND_BURST)

        # Reorder preserves require_fresh_add permanently!
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=2,
            title="Roles v3",
            description="Reordered",
            bindings=[
                BindingInput(0, "🔥", "3001"),
                BindingInput(1, "👍", "3002"),
                BindingInput(2, "⭐", "3001"),
            ],
            actor="admin",
        )
        await self.cog.reconcile_board(board.id)
        by_key_v3 = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        self.assertTrue(by_key_v3["unicode:🔥"].require_fresh_add)
        self.assertTrue(by_key_v3["unicode:👍"].require_fresh_add)

    async def test_opt_out_ownership_and_reaction_kinds_no_rest_scan(self) -> None:
        board = self._create_and_apply_board(create_key="ck_kinds_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # Preexisting holder who reacts then un-reacts loses the role (no grant on add).
        m_pre = _FakeMember(7701, roles=[self.guild.default_role, self.role_a], guild=self.guild)
        m_mod = _FakeMember(7702, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7701] = m_pre
        self.guild.members[7702] = m_mod

        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7701, emoji_name="👍", member=m_pre)
        )
        self.assertEqual(m_pre.add_calls, [])
        mr_pre = get_member_role(self.conn, "7701", "3001")
        assert mr_pre is not None
        self.assertEqual(mr_pre.ownership, "preexisting")
        await self.cog.on_raw_reaction_remove(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7701, emoji_name="👍")
        )
        self.assertEqual(m_pre.remove_calls, [3001])
        self.assertNotIn(self.role_a, m_pre.roles)
        self.assertIsNone(get_member_role(self.conn, "7701", "3001"))

        # Module-owned member adds normal + burst, removes burst (keeps role), removes normal (removes role), zero REST scans.
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7702, emoji_name="👍", member=m_mod, burst=False)
        )
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7702, emoji_name="👍", member=m_mod, burst=True)
        )
        rxn = msg.reactions[0]
        calls_before = len(rxn.users_calls)

        await self.cog.on_raw_reaction_remove(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7702, emoji_name="👍", burst=True)
        )
        self.assertEqual(m_mod.remove_calls, [])
        self.assertEqual(len(rxn.users_calls), calls_before)

        await self.cog.on_raw_reaction_remove(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7702, emoji_name="👍", burst=False)
        )
        self.assertEqual(m_mod.remove_calls, [3001])
        self.assertEqual(len(rxn.users_calls), calls_before)

    async def test_board_deletion_deletes_message_keeps_role_and_handles_retry(self) -> None:
        b1 = self._create_and_apply_board(create_key="ck_del_b1")
        b2 = self._create_and_apply_board(create_key="ck_del_b2")
        await self.cog.reconcile_board(b1.id)
        await self.cog.reconcile_board(b2.id)
        b1 = get_board(self.conn, b1.id)
        b2 = get_board(self.conn, b2.id)
        assert b1 is not None and b1.message_id is not None
        assert b2 is not None and b2.message_id is not None

        m_single = _FakeMember(7801, roles=[self.guild.default_role], guild=self.guild)
        m_shared = _FakeMember(7802, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7801] = m_single
        self.guild.members[7802] = m_shared

        # m_single reacts only on b1; m_shared reacts on both b1 and b2.
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=int(b1.message_id), user_id=7801, emoji_name="👍", member=m_single)
        )
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=int(b1.message_id), user_id=7802, emoji_name="👍", member=m_shared)
        )
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=int(b2.message_id), user_id=7802, emoji_name="👍", member=m_shared)
        )

        # Stage deletion of b1 and fail message.delete first with Forbidden.
        request_board_delete(self.conn, board_id=b1.id, guild_id=self.guild.id, expected_revision=1, actor="admin")
        msg1 = self.channel.messages[int(b1.message_id)]

        async def _deny_delete(_m) -> None:
            raise _make_forbidden("cannot delete")

        msg1.delete_hook = _deny_delete
        await self.cog.reconcile_board(b1.id)
        errored = get_board(self.conn, b1.id)
        assert errored is not None
        self.assertEqual(errored.state, "error")
        self.assertFalse(errored.enabled)

        # While deletion is staged, new opt-in is ignored!
        m_new = _FakeMember(7803, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7803] = m_new
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg1.id, user_id=7803, emoji_name="👍", member=m_new)
        )
        self.assertEqual(m_new.add_calls, [])

        # Retry resumes deletion only and succeeds!
        msg1.delete_hook = None
        request_board_retry(self.conn, board_id=b1.id, guild_id=self.guild.id, expected_revision=errored.revision)
        await self.cog.reconcile_board(b1.id)
        self.assertTrue(msg1.deleted)
        self.assertIsNone(get_board(self.conn, b1.id))

        # m_single kept the held role (no remove_roles call) and lost ownership (no future restore).
        self.assertEqual(m_single.remove_calls, [])
        self.assertIsNone(get_member_role(self.conn, "7801", "3001"))
        # m_shared still has surviving source on b2 -> keeps module ownership!
        mr_shared = get_member_role(self.conn, "7802", "3001")
        assert mr_shared is not None
        self.assertEqual(mr_shared.ownership, "module")

    async def test_readd_survives_in_flight_removal_landed_and_uncertain(self) -> None:
        board = self._create_and_apply_board(create_key="ck_readd_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg_id = int(board.message_id)

        # Case 1: Removal lands while re-add waits -> single regrant, confirmed module ownership, no pending removal.
        m1 = _FakeMember(7901, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7901] = m1
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg_id, user_id=7901, emoji_name="👍", member=m1)
        )

        rem_started = asyncio.Event()
        rem_release = asyncio.Event()

        async def _hold_remove(_m, _r) -> None:
            rem_started.set()
            await rem_release.wait()

        m1.remove_hook = _hold_remove
        rem_task = asyncio.create_task(
            self.cog.on_raw_reaction_remove(
                _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg_id, user_id=7901, emoji_name="👍")
            )
        )
        await asyncio.wait_for(rem_started.wait(), timeout=2.0)

        # Deliver re-add while removal is mid-flight!
        readd_task = asyncio.create_task(
            self.cog.on_raw_reaction_add(
                _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg_id, user_id=7901, emoji_name="👍", member=m1)
            )
        )
        await asyncio.sleep(0.02)
        rem_release.set()
        await asyncio.gather(rem_task, readd_task)

        self.assertEqual(m1.remove_calls, [3001])
        self.assertEqual(m1.add_calls, [3001, 3001])
        mr1 = get_member_role(self.conn, "7901", "3001")
        assert mr1 is not None
        self.assertEqual(mr1.ownership, "module")
        self.assertTrue(mr1.confirmed)
        self.assertIsNone(mr1.pending_action)

        # Case 2: Removal fails uncertainly (timeout) while role is STILL held -> re-add cancels removal without retry!
        rem_started.clear()
        rem_release.clear()

        async def _uncertain_remove(_m, _r) -> None:
            rem_started.set()
            await rem_release.wait()
            raise asyncio.TimeoutError("uncertain remove")

        m1.remove_hook = _uncertain_remove
        rem_task2 = asyncio.create_task(
            self.cog.on_raw_reaction_remove(
                _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg_id, user_id=7901, emoji_name="👍")
            )
        )
        await asyncio.wait_for(rem_started.wait(), timeout=2.0)
        readd_task2 = asyncio.create_task(
            self.cog.on_raw_reaction_add(
                _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg_id, user_id=7901, emoji_name="👍", member=m1)
            )
        )
        await asyncio.sleep(0.02)
        rem_release.set()
        await asyncio.gather(rem_task2, readd_task2)

        mr1_after = get_member_role(self.conn, "7901", "3001")
        assert mr1_after is not None
        self.assertEqual(mr1_after.ownership, "module")
        self.assertTrue(mr1_after.confirmed)
        self.assertIsNone(mr1_after.pending_action)
        # Drain does NOT retry the superseded removal!
        rem_count = len(m1.remove_calls)
        await self.cog.drain_pending_role_writes()
        self.assertEqual(len(m1.remove_calls), rem_count)

    async def test_preexisting_readd_survives_in_flight_removal_landed_and_uncertain(self) -> None:
        board = self._create_and_apply_board(create_key="ck_readd_pre_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg_id = int(board.message_id)

        # Preexisting holder reacts -> recorded as preexisting without granting.
        m_pre = _FakeMember(7902, roles=[self.guild.default_role, self.role_a], guild=self.guild)
        self.guild.members[7902] = m_pre
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg_id,
                user_id=7902,
                emoji_name="👍",
                member=m_pre,
            )
        )
        self.assertEqual(m_pre.add_calls, [])
        mr_initial = get_member_role(self.conn, "7902", "3001")
        assert mr_initial is not None
        self.assertEqual(mr_initial.ownership, "preexisting")

        # Removal lands remotely on Discord, then times out locally (uncertain) while re-add waits.
        rem_started = asyncio.Event()
        rem_release = asyncio.Event()

        async def _landed_then_timeout_remove(member, role) -> None:
            rem_started.set()
            await rem_release.wait()
            member.roles = [r for r in member.roles if r.id != role.id]
            raise asyncio.TimeoutError("uncertain remove after landing")

        m_pre.remove_hook = _landed_then_timeout_remove
        rem_task = asyncio.create_task(
            self.cog.on_raw_reaction_remove(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg_id,
                    user_id=7902,
                    emoji_name="👍",
                )
            )
        )
        await asyncio.wait_for(rem_started.wait(), timeout=2.0)

        readd_task = asyncio.create_task(
            self.cog.on_raw_reaction_add(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg_id,
                    user_id=7902,
                    emoji_name="👍",
                    member=m_pre,
                )
            )
        )
        await asyncio.sleep(0.02)
        rem_release.set()
        await asyncio.gather(rem_task, readd_task)

        # Re-add sees member_has_role=False and re-grants the role as confirmed module ownership.
        self.assertEqual(m_pre.remove_calls, [3001])
        self.assertEqual(m_pre.add_calls, [3001])
        self.assertIn(self.role_a, m_pre.roles)
        mr_after = get_member_role(self.conn, "7902", "3001")
        assert mr_after is not None
        self.assertEqual(mr_after.ownership, "module")
        self.assertTrue(mr_after.confirmed)
        self.assertIsNone(mr_after.pending_action)

        # Drain does NOT retry the superseded removal.
        rem_count = len(m_pre.remove_calls)
        await self.cog.drain_pending_role_writes()
        self.assertEqual(len(m_pre.remove_calls), rem_count)
        self.assertIn(self.role_a, m_pre.roles)

    # --- Extra: Emoji rename/delete after startup, message delete invalidation, copied message ---
    async def test_emoji_update_message_delete_and_copied_message(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "<:party:4001>", "3001")],
            create_key="ck_emoji_001",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None

        # Rename custom emoji after startup -> matches by ID and updates display metadata.
        renamed = _FakeEmoji(4001, "celebrate")
        self.guild.emojis = [renamed]
        await self.cog.on_guild_emojis_update(self.guild, [self.emoji_party], [renamed])
        self.assertEqual(list_guild_emojis(self.conn, self.guild.id)[0].name, "celebrate")
        self.assertEqual(list_bindings(self.conn, board.id)[0].emoji_value, "celebrate:4001")

        # Delete custom emoji -> warns on binding while retaining it.
        self.guild.emojis = []
        await self.cog.on_guild_emojis_update(self.guild, [renamed], [])
        self.assertEqual(list_bindings(self.conn, board.id)[0].warning_code, "emoji_unavailable")

        # Copied message receives no board behavior.
        m = _FakeMember(7950, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7950] = m
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id) + 999,
                user_id=7950,
                emoji_name="celebrate",
                emoji_id=4001,
                member=m,
            )
        )
        self.assertEqual(m.add_calls, [])

        # Deleting tracked message invalidates the board while keeping it for inspection.
        await self.cog.on_raw_message_delete(
            SimpleNamespace(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(board.message_id),
            )
        )
        invalidated = get_board(self.conn, board.id)
        assert invalidated is not None
        self.assertEqual(invalidated.state, "invalid")
        self.assertEqual(invalidated.warning_code, "message_deleted")

    async def test_clear_all_invalidates_scan_and_paces_bulk_removals(self) -> None:
        self.cog.role_write_batch_limit = 1
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_clear_all_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m1 = _FakeMember(8101, roles=[self.guild.default_role], guild=self.guild)
        m2 = _FakeMember(8102, roles=[self.guild.default_role], guild=self.guild)
        m_cand = _FakeMember(8103, roles=[self.guild.default_role], guild=self.guild)
        for m in (m1, m2, m_cand):
            self.guild.members[m.id] = m

        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=8101, emoji_name="👍", member=m1)
        )
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=8102, emoji_name="🔥", member=m2)
        )

        scan_paused = asyncio.Event()
        scan_resume = asyncio.Event()

        async def _pause_scan(_rxn, r_type) -> None:
            if r_type == ReactionType.normal:
                scan_paused.set()
                await scan_resume.wait()

        msg.reactions = [
            _FakeReaction("👍", normal_users=[m1, m_cand], me=True, users_hook=_pause_scan),
            _FakeReaction("🔥", normal_users=[m2], me=True),
        ]
        scan_task = asyncio.create_task(self.cog.run_board_catchup(board.id))
        await asyncio.wait_for(scan_paused.wait(), timeout=2.0)

        # Deliver clear-all while scan is in progress!
        await self.cog.on_raw_reaction_clear(
            SimpleNamespace(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id)
        )
        scan_resume.set()
        await scan_task

        # Batch limit 1 drained 1 removal immediately; second drains on next pass.
        total_removed_after_clear = len(m1.remove_calls) + len(m2.remove_calls)
        self.assertEqual(total_removed_after_clear, 1)
        await self.cog.drain_pending_role_writes()
        self.assertEqual(m1.remove_calls, [3001])
        self.assertEqual(m2.remove_calls, [3002])
        # Stale scan did NOT grant candidate or resurrect sources!
        self.assertEqual(m_cand.add_calls, [])
        self.assertEqual(list_sources_for_board(self.conn, board.id), [])

    async def test_unbind_then_rebind_sets_fresh_add_and_replacement_board_supports_catchup(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_rebind_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m_old = _FakeMember(8201, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[8201] = m_old

        # Unbind 🔥 while m_old still has 🔥 reaction on the message.
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Unbind fire",
            description="Only thumb",
            bindings=[BindingInput(0, "👍", "3001")],
            actor="admin",
        )
        msg.reactions = [
            _FakeReaction("👍", me=True),
            _FakeReaction("🔥", normal_users=[m_old], me=True),
        ]
        await self.cog.reconcile_board(board.id)

        # Rebind 🔥 while m_old's non-bot reaction is still present -> sets require_fresh_add!
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=2,
            title="Rebind fire",
            description="Both again",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )
        msg.reactions = [
            _FakeReaction("👍", me=True),
            _FakeReaction("🔥", normal_users=[m_old]),
        ]
        await self.cog.reconcile_board(board.id)
        by_key = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        self.assertTrue(by_key["unicode:🔥"].require_fresh_add)
        self.assertEqual(m_old.add_calls, [])

        # Replacement board on a brand-new message supports ordinary catch-up!
        replacement = self._create_and_apply_board(
            [BindingInput(0, "🔥", "3002")],
            create_key="ck_replacement_01",
        )
        await self.cog.reconcile_board(replacement.id)
        rep = get_board(self.conn, replacement.id)
        assert rep is not None and rep.message_id is not None
        self.assertFalse(list_bindings(self.conn, rep.id)[0].require_fresh_add)
        self.channel.messages[int(rep.message_id)].reactions = [
            _FakeReaction("🔥", normal_users=[m_old], me=True)
        ]
        await self.cog.run_board_catchup(rep.id)
        self.assertEqual(m_old.add_calls, [3002])

    async def test_member_join_defers_until_catchup_and_skips_same_membership(self) -> None:
        board = self._create_and_apply_board(create_key="ck_join_defer_01")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        joined_t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        joined_t2 = datetime(2026, 4, 1, tzinfo=timezone.utc)
        m = _FakeMember(8301, roles=[self.guild.default_role], joined_at=joined_t1, guild=self.guild)
        self.guild.members[8301] = m
        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=8301, emoji_name="👍", member=m)
        )
        self.assertEqual(m.add_calls, [3001])

        # Missing role in the SAME membership is NOT restored!
        m.roles = [self.guild.default_role]
        self.assertEqual(await self.cog.reconcile_member_rejoin(m), 0)
        self.assertEqual(m.add_calls, [3001])

        # Mark board awaiting catch-up, fire on_member_join with NEW joined_at -> deferred until catch-up!
        with transaction(self.conn):
            self.conn.execute("UPDATE reaction_role_boards SET needs_catchup = 1 WHERE id = ?", (board.id,))
        m.joined_at = joined_t2
        msg.reactions = [_FakeReaction("👍", normal_users=[m], me=True)]
        await self.cog.on_member_join(m)
        self.assertIn("8301", self.cog._deferred_rejoin_members)
        self.assertEqual(m.add_calls, [3001])

        # Worker pass finishes catch-up and drains deferred rejoin restore!
        await self.cog.run_worker_pass()
        self.assertEqual(m.add_calls, [3001, 3001])
        self.assertNotIn("8301", self.cog._deferred_rejoin_members)

    async def test_partial_seed_failure_still_runs_catchup(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_seed_fail_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        m_opt = _FakeMember(8401, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[8401] = m_opt

        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Add star",
            bindings=[
                BindingInput(0, "👍", "3001"),
                BindingInput(1, "🔥", "3002"),
                BindingInput(2, "⭐", "3001"),
            ],
            actor="admin",
        )

        async def _fail_star_seed(_m, emoji) -> None:
            if emoji == "⭐":
                raise _make_http_error(400, "max reactions")

        msg.add_reaction_hook = _fail_star_seed
        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_opt], me=True),
            _FakeReaction("🔥", me=True),
        ]
        await self.cog.reconcile_board(board.id)
        after = get_board(self.conn, board.id)
        assert after is not None
        self.assertEqual(after.applied_revision, 2)
        self.assertTrue(after.needs_seed_repair)
        self.assertEqual(after.warning_code, "seed_repair_pending")
        # Catch-up STILL ran and granted m_opt's missed reaction on 👍!
        self.assertEqual(after.catchup_revision, 2)
        self.assertEqual(m_opt.add_calls, [3001])

    async def test_catchup_budget_overflow_with_normal_and_burst_completes_and_unblocks_rejoin(self) -> None:
        role_c = _FakeRole(3003, "Gamma", position=3)
        self.guild.roles.append(role_c)
        self.cog.publish_catalogs()
        self.cog.catchup_page_budget = 3

        board = self._create_and_apply_board(
            [
                BindingInput(0, "👍", "3001"),
                BindingInput(1, "🔥", "3002"),
                BindingInput(2, "⭐", "3003"),
            ],
            create_key="ck_budget_ovf_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # Create confirmed members who will rejoin and need sweep + deferred join restore.
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 5, 1, tzinfo=timezone.utc)
        m_sweep = _FakeMember(9001, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        m_join = _FakeMember(9002, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        for m in (m_sweep, m_join):
            self.guild.members[m.id] = m
            await self.cog.on_raw_reaction_add(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg.id,
                    user_id=m.id,
                    emoji_name="👍",
                    member=m,
                )
            )

        # Simulate rejoin (lost roles, newer joined_at) and 6 missed normal+burst reactors across 3 bindings.
        m_sweep.roles = [self.guild.default_role]
        m_sweep.joined_at = t2
        m_join.roles = [self.guild.default_role]
        m_join.joined_at = t2

        reactors = [
            _FakeMember(9010 + i, roles=[self.guild.default_role], guild=self.guild)
            for i in range(6)
        ]
        for m in reactors:
            self.guild.members[m.id] = m

        rxn_thumb = _FakeReaction(
            "👍", normal_users=[m_sweep, m_join, reactors[0]], burst_users=[reactors[1]], me=True
        )
        rxn_fire = _FakeReaction(
            "🔥", normal_users=[reactors[2]], burst_users=[reactors[3]], me=True
        )
        rxn_star = _FakeReaction(
            "⭐", normal_users=[reactors[4]], burst_users=[reactors[5]], me=True
        )
        msg.reactions = [rxn_thumb, rxn_fire, rxn_star]

        update_board_status(self.conn, board.id, needs_catchup=True)
        self.cog._rejoin_sweep_pending = True

        # Join while catch-up is pending is deferred.
        await self.cog.on_member_join(m_join)
        self.assertIn("9002", self.cog._deferred_rejoin_members)

        # Pass 1 (budget=3): fetches 3 pages (👍 normal+burst complete, 🔥 normal in-progress).
        await self.cog.run_worker_pass()
        self.assertEqual(reactors[0].add_calls, [3001])
        self.assertEqual(reactors[1].add_calls, [3001])
        self.assertEqual(reactors[2].add_calls, [])
        self.assertEqual(len(rxn_thumb.users_calls), 2)
        self.assertEqual(len(rxn_fire.users_calls), 1)
        self.assertEqual(len(rxn_star.users_calls), 0)
        self.assertTrue(get_board(self.conn, board.id).needs_catchup)
        self.assertTrue(self.cog._rejoin_sweep_pending)
        self.assertIn("9002", self.cog._deferred_rejoin_members)

        # Pass 2 (budget=3): resumes 🔥 burst and scans ⭐ normal+burst -> completes catch-up and unblocks sweep + join!
        await self.cog.run_worker_pass()
        self.assertEqual(reactors[2].add_calls, [3002])
        self.assertEqual(reactors[3].add_calls, [3002])
        self.assertEqual(reactors[4].add_calls, [3003])
        self.assertEqual(reactors[5].add_calls, [3003])
        done = get_board(self.conn, board.id)
        assert done is not None
        self.assertFalse(done.needs_catchup)
        self.assertEqual(done.catchup_revision, done.revision)
        self.assertFalse(self.cog._rejoin_sweep_pending)
        self.assertNotIn("9002", self.cog._deferred_rejoin_members)
        self.assertEqual(m_sweep.add_calls, [3001, 3001])
        self.assertEqual(m_join.add_calls, [3001, 3001])

        # Each reaction group was read once across all passes, and the next pass does zero reads.
        self.assertEqual(len(rxn_thumb.users_calls), 2)
        self.assertEqual(len(rxn_fire.users_calls), 2)
        self.assertEqual(len(rxn_star.users_calls), 2)
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn_thumb.users_calls), 2)
        self.assertEqual(len(rxn_fire.users_calls), 2)
        self.assertEqual(len(rxn_star.users_calls), 2)

        # Budget smaller than a single binding's normal+burst (budget=1) fetches 1 page/pass and completes in 6 passes.
        self.cog.catchup_page_budget = 1
        update_board_status(self.conn, board.id, needs_catchup=True)
        for _ in range(5):
            await self.cog.run_worker_pass()
            self.assertTrue(get_board(self.conn, board.id).needs_catchup)
        await self.cog.run_worker_pass()
        self.assertFalse(get_board(self.conn, board.id).needs_catchup)
        self.assertEqual(len(rxn_thumb.users_calls), 4)
        self.assertEqual(len(rxn_fire.users_calls), 4)
        self.assertEqual(len(rxn_star.users_calls), 4)

    async def test_clear_and_catchup_racing_in_flight_first_grant_keep_role_tracked_and_removable(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_clear_race_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # 1. Clear-emoji while first grant is in flight: serialized so landed role is tracked and removed.
        m1 = _FakeMember(9101, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9101] = m1
        add_started = asyncio.Event()
        add_release = asyncio.Event()

        async def _hold_first_grant(_m, _r) -> None:
            add_started.set()
            await add_release.wait()

        m1.add_hook = _hold_first_grant
        add_task = asyncio.create_task(
            self.cog.on_raw_reaction_add(
                _raw_payload(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg.id,
                    user_id=9101,
                    emoji_name="👍",
                    member=m1,
                )
            )
        )
        await asyncio.wait_for(add_started.wait(), timeout=2.0)

        clear_task = asyncio.create_task(
            self.cog.on_raw_reaction_clear_emoji(
                SimpleNamespace(
                    guild_id=self.guild.id,
                    channel_id=self.channel.id,
                    message_id=msg.id,
                    emoji=SimpleNamespace(name="👍", id=None),
                )
            )
        )
        await asyncio.sleep(0.02)
        add_release.set()
        await asyncio.gather(add_task, clear_task)

        self.assertEqual(m1.add_calls, [3001])
        self.assertEqual(m1.remove_calls, [3001])
        self.assertNotIn(self.role_a, m1.roles)
        self.assertIsNone(get_member_role(self.conn, "9101", "3001"))

        # 2. Clear-all while first grant is in flight (with batch limit 0 to inspect queued state before drain).
        m2 = _FakeMember(9102, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9102] = m2
        add_started.clear()
        add_release.clear()
        m2.add_hook = _hold_first_grant
        orig_limit = self.cog.role_write_batch_limit
        self.cog.role_write_batch_limit = 0
        try:
            add_task2 = asyncio.create_task(
                self.cog.on_raw_reaction_add(
                    _raw_payload(
                        guild_id=self.guild.id,
                        channel_id=self.channel.id,
                        message_id=msg.id,
                        user_id=9102,
                        emoji_name="🔥",
                        member=m2,
                    )
                )
            )
            await asyncio.wait_for(add_started.wait(), timeout=2.0)
            clear_all_task = asyncio.create_task(
                self.cog.on_raw_reaction_clear(
                    SimpleNamespace(
                        guild_id=self.guild.id,
                        channel_id=self.channel.id,
                        message_id=msg.id,
                    )
                )
            )
            await asyncio.sleep(0.02)
            add_release.set()
            await asyncio.gather(add_task2, clear_all_task)

            # Role is tracked as confirmed module-owned with pending remove (never untracked/preexisting).
            mr2 = get_member_role(self.conn, "9102", "3002")
            assert mr2 is not None
            self.assertEqual(mr2.ownership, "module")
            self.assertTrue(mr2.confirmed)
            self.assertEqual(mr2.pending_action, "remove")
        finally:
            self.cog.role_write_batch_limit = orig_limit

        await self.cog.drain_pending_role_writes()
        self.assertEqual(m2.remove_calls, [3002])
        self.assertNotIn(self.role_b, m2.roles)
        self.assertIsNone(get_member_role(self.conn, "9102", "3002"))

        # 3. Catch-up racing an in-flight retried first grant keeps the landed role removable.
        m3 = _FakeMember(9103, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9103] = m3
        binding_thumb = [b for b in list_bindings(self.conn, board.id) if b.emoji_key == "unicode:👍"][0]
        record_reaction_add(
            self.conn,
            guild_id=self.guild.id,
            binding_id=binding_thumb.id,
            member_id="9103",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )
        add_started.clear()
        add_release.clear()
        m3.add_hook = _hold_first_grant
        msg.reactions = [_FakeReaction("👍", normal_users=[], me=True)]

        drain_task = asyncio.create_task(self.cog.drain_pending_role_writes())
        await asyncio.wait_for(add_started.wait(), timeout=2.0)
        catchup_task = asyncio.create_task(self.cog.run_board_catchup(board.id))
        await asyncio.sleep(0.02)
        add_release.set()
        await asyncio.gather(drain_task, catchup_task)

        self.assertEqual(m3.add_calls, [3001])
        self.assertEqual(m3.remove_calls, [3001])
        self.assertNotIn(self.role_a, m3.roles)
        self.assertIsNone(get_member_role(self.conn, "9103", "3001"))

    async def test_failed_edit_keeps_applied_bindings_active_for_opt_in_catchup_and_rejoin(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_edit_err_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # Pre-confirm member m_rejoin before edit failure.
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        m_rejoin = _FakeMember(9201, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        self.guild.members[9201] = m_rejoin
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9201,
                emoji_name="👍",
                member=m_rejoin,
            )
        )
        self.assertEqual(m_rejoin.add_calls, [3001])

        # Stage edit rev 2 and fail message.edit -> board enters state='error' with applied_revision=1.
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Edit that fails",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )

        async def _fail_edit(_m, _embed) -> None:
            raise _make_http_error(500, "edit failed")

        msg.edit_hook = _fail_edit
        await self.cog.reconcile_board(board.id)
        errored = get_board(self.conn, board.id)
        assert errored is not None
        self.assertEqual(errored.state, "error")
        self.assertEqual(errored.applied_revision, 1)

        # New opt-in on applied binding STILL grants role!
        m_new = _FakeMember(9202, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9202] = m_new
        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9202,
                emoji_name="👍",
                member=m_new,
            )
        )
        self.assertEqual(m_new.add_calls, [3001])
        self.assertTrue(get_member_role(self.conn, "9202", "3001").confirmed)

        # Catch-up STILL runs on the errored board's applied bindings and grants missed opt-in.
        m_missed = _FakeMember(9203, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9203] = m_missed
        msg.reactions = [_FakeReaction("👍", normal_users=[m_rejoin, m_new, m_missed], me=True)]
        update_board_status(self.conn, board.id, needs_catchup=True)
        await self.cog.run_worker_pass()
        self.assertEqual(m_missed.add_calls, [3001])
        self.assertFalse(get_board(self.conn, board.id).needs_catchup)

        # Rejoin restore STILL works on the errored board's applied bindings.
        m_rejoin.roles = [self.guild.default_role]
        m_rejoin.joined_at = t2
        restored = await self.cog.reconcile_member_rejoin(m_rejoin)
        self.assertEqual(restored, 1)
        self.assertEqual(m_rejoin.add_calls, [3001, 3001])

    async def test_delete_error_board_attempts_and_completes_deletion_and_retries_safely(self) -> None:
        # 1. Board in error state from a failed edit -> staging delete starts and completes deletion.
        board = self._create_and_apply_board(create_key="ck_del_err_01")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Broken edit",
            description="Fails",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )

        async def _fail_edit(_m, _embed) -> None:
            raise _make_http_error(500, "edit failed")

        msg.edit_hook = _fail_edit
        await self.cog.reconcile_board(board.id)
        errored = get_board(self.conn, board.id)
        assert errored is not None
        self.assertEqual(errored.state, "error")

        staged_del, changed = request_board_delete(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=errored.revision,
            actor="admin",
        )
        self.assertTrue(changed)
        self.assertEqual(staged_del.state, "deleting")

        # First delete attempt fails with Forbidden -> enters error and waits for explicit Retry.
        delete_attempts = 0

        async def _fail_delete_once(_m) -> None:
            nonlocal delete_attempts
            delete_attempts += 1
            if delete_attempts == 1:
                raise _make_forbidden("cannot delete yet")

        msg.delete_hook = _fail_delete_once
        await self.cog.reconcile_board(board.id)
        self.assertEqual(delete_attempts, 1)
        del_err = get_board(self.conn, board.id)
        assert del_err is not None
        self.assertEqual(del_err.state, "error")

        # Subsequent pass without Retry does NOT re-attempt deletion.
        await self.cog.reconcile_board(board.id)
        self.assertEqual(delete_attempts, 1)

        # Explicit Retry completes deletion.
        request_board_retry(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=del_err.revision,
        )
        await self.cog.reconcile_board(board.id)
        self.assertEqual(delete_attempts, 2)
        self.assertTrue(msg.deleted)
        self.assertIsNone(get_board(self.conn, board.id))

        # 2. Board in error state before posting (lookup_empty) -> staging delete removes it.
        board2 = self._create_and_apply_board(create_key="ck_del_err_02")
        update_board_status(self.conn, board2.id, state="error", warning_code="post_not_found")
        request_board_delete(
            self.conn,
            board_id=board2.id,
            guild_id=self.guild.id,
            expected_revision=1,
            actor="admin",
        )
        await self.cog.reconcile_board(board2.id)
        self.assertIsNone(get_board(self.conn, board2.id))

    async def test_pending_add_dropped_after_pause_unbind_and_delete_start(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_pend_add_01",
        )
        await cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # 1. Provisional first grant backs off -> Pause before retry drops pending add without granting.
        m_pause = _FakeMember(9301, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9301] = m_pause

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        m_pause.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9301,
                emoji_name="👍",
                member=m_pause,
            )
        )
        self.assertEqual(len(m_pause.add_calls), 1)
        self.assertEqual(get_member_role(self.conn, "9301", "3001").pending_action, "add")

        # Also queue a backed-off rejoin restore for a confirmed member m_rejoin.
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 7, 1, tzinfo=timezone.utc)
        m_rejoin = _FakeMember(9302, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        self.guild.members[9302] = m_rejoin
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9302,
                emoji_name="🔥",
                member=m_rejoin,
            )
        )
        self.assertEqual(m_rejoin.add_calls, [3002])
        m_rejoin.roles = [self.guild.default_role]
        m_rejoin.joined_at = t2
        m_rejoin.add_hook = _fail_500
        await cog.reconcile_member_rejoin(m_rejoin)
        self.assertEqual(len(m_rejoin.add_calls), 2)
        self.assertEqual(get_member_role(self.conn, "9302", "3002").pending_action, "add")

        # Pause board before retry!
        pause_board(self.conn, board_id=board.id, guild_id=self.guild.id, actor="admin")
        m_pause.add_hook = None
        m_rejoin.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()

        # Neither grant landed!
        self.assertEqual(len(m_pause.add_calls), 1)
        self.assertNotIn(self.role_a, m_pause.roles)
        self.assertIsNone(get_member_role(self.conn, "9301", "3001"))

        self.assertEqual(len(m_rejoin.add_calls), 2)
        self.assertNotIn(self.role_b, m_rejoin.roles)
        mr_rejoin = get_member_role(self.conn, "9302", "3002")
        assert mr_rejoin is not None
        self.assertTrue(mr_rejoin.confirmed)
        self.assertIsNone(mr_rejoin.pending_action)

        # 2. Unbind before retry -> pending add dropped without granting.
        enable_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board.id)

        m_unbind = _FakeMember(9304, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9304] = m_unbind
        m_unbind.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9304,
                emoji_name="🔥",
                member=m_unbind,
            )
        )
        self.assertEqual(len(m_unbind.add_calls), 1)

        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            title="Roles",
            description="Unbound fire",
            bindings=[BindingInput(0, "👍", "3001")],
            actor="admin",
        )
        await cog.reconcile_board(board.id)
        m_unbind.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()
        self.assertEqual(len(m_unbind.add_calls), 1)
        self.assertNotIn(self.role_b, m_unbind.roles)
        self.assertIsNone(get_member_role(self.conn, "9304", "3002"))

        # 3. Delete starts before retry -> pending add dropped without granting.
        m_del = _FakeMember(9303, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9303] = m_del
        m_del.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9303,
                emoji_name="👍",
                member=m_del,
            )
        )
        self.assertEqual(len(m_del.add_calls), 1)

        request_board_delete(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            actor="admin",
        )
        m_del.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()
        self.assertEqual(len(m_del.add_calls), 1)
        self.assertNotIn(self.role_a, m_del.roles)
        self.assertIsNone(get_member_role(self.conn, "9303", "3001"))

    async def test_persistent_board_failures_back_off_and_recover(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        # 1. Seed repair failing with HTTP 400 (e.g. deleted custom emoji) backs off and recovers.
        board = self._create_and_apply_board(
            [BindingInput(0, "<:party:4001>", "3001")],
            create_key="ck_bo_seed_01",
        )
        await cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]
        msg.reactions = []

        seed_attempts = 0
        seed_should_fail = True

        async def _seed_hook(_m, _emoji) -> None:
            nonlocal seed_attempts
            seed_attempts += 1
            if seed_should_fail:
                raise _make_http_error(400, "Unknown Emoji")

        msg.add_reaction_hook = _seed_hook
        update_board_status(self.conn, board.id, needs_seed_repair=True)

        # Pass 1 (t=100): attempts once, backs off 4s.
        await cog.run_worker_pass()
        self.assertEqual(seed_attempts, 1)
        self.assertTrue(get_board(self.conn, board.id).needs_seed_repair)

        # Pass 2 (t=102, 2s later): skipped due to backoff!
        now_t[0] = 102.0
        await cog.run_worker_pass()
        self.assertEqual(seed_attempts, 1)

        # Pass 3 (t=105, past 4s backoff): retries once, backs off 8s.
        now_t[0] = 105.0
        await cog.run_worker_pass()
        self.assertEqual(seed_attempts, 2)

        # Pass 4 (t=110, 5s later < 8s): skipped!
        now_t[0] = 110.0
        await cog.run_worker_pass()
        self.assertEqual(seed_attempts, 2)

        # Condition clears; Pass 5 (t=114, past 8s backoff) recovers!
        seed_should_fail = False
        now_t[0] = 114.0
        await cog.run_worker_pass()
        self.assertEqual(seed_attempts, 3)
        self.assertFalse(get_board(self.conn, board.id).needs_seed_repair)

        # 2. Uncertain post history recovery backs off on persistent failure and recovers when cleared.
        board_unc = self._create_and_apply_board(create_key="ck_bo_hist_01")
        remote_id = discord.utils.time_snowflake(datetime.now(timezone.utc)) + 500

        async def _timeout_post(_route, req_json):
            embeds = [discord.Embed.from_dict(e) for e in req_json["embeds"]]
            real_msg = _FakeMessage(remote_id, self.bot.user.id, embeds=embeds)
            self.channel.messages[remote_id] = real_msg
            self.channel.history_messages = [real_msg]
            raise asyncio.TimeoutError("timeout")

        self.bot.http.hook = _timeout_post
        await cog.reconcile_board(board_unc.id)
        self.bot.http.hook = None

        self.channel.history_error = _make_http_error(500, "history failed")
        hist_before = len(self.channel.history_calls)
        await cog.run_worker_pass()
        self.assertEqual(len(self.channel.history_calls), hist_before + 1)

        # Next pass 2s later does NOT retry history lookup.
        now_t[0] += 2.0
        await cog.run_worker_pass()
        self.assertEqual(len(self.channel.history_calls), hist_before + 1)

        # Clear error and advance past backoff -> recovers message!
        self.channel.history_error = None
        now_t[0] += 10.0
        await cog.run_worker_pass()
        self.assertEqual(get_board(self.conn, board_unc.id).message_id, str(remote_id))

        # 3. Persistent catch-up failure backs off and recovers when cleared.
        fetch_calls = 0
        orig_fetch = self.channel.fetch_message

        async def _counting_fetch(mid: int):
            nonlocal fetch_calls
            fetch_calls += 1
            return await orig_fetch(mid)

        self.channel.fetch_message = _counting_fetch
        self.channel.fetch_error = _make_http_error(500, "fetch failed")
        update_board_status(self.conn, board.id, needs_catchup=True)

        await cog.run_worker_pass()
        self.assertEqual(fetch_calls, 1)
        now_t[0] += 2.0
        await cog.run_worker_pass()
        self.assertEqual(fetch_calls, 1)

        self.channel.fetch_error = None
        now_t[0] += 10.0
        await cog.run_worker_pass()
        self.assertEqual(fetch_calls, 2)
        self.assertFalse(get_board(self.conn, board.id).needs_catchup)

    async def test_pending_add_enforces_eligibility_when_role_not_cached(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_uncached_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        binding = list_bindings(self.conn, board.id)[0]

        m = _FakeMember(9401, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9401] = m
        record_reaction_add(
            self.conn,
            guild_id=self.guild.id,
            binding_id=binding.id,
            member_id="9401",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
        )

        # Remove role_a from guild role cache.
        self.guild.roles.remove(self.role_a)
        self.assertIsNone(self.guild.get_role(3001))

        # 1. Without fetch_roles available, fails closed (never calls add_roles(discord.Object)).
        await self.cog.drain_pending_role_writes()
        self.assertEqual(m.add_calls, [])
        self.cog._role_write_backoff.clear()

        # 2. When fetch_roles returns an ineligible role (kick_members), rejects and warns.
        unsafe_fetched = _FakeRole(
            3001,
            "AlphaEscalated",
            position=5,
            permissions=discord.Permissions(kick_members=True).value,
        )

        async def _fetch_unsafe():
            return [self.guild.default_role, self.guild.bot_role, unsafe_fetched]

        self.guild.fetch_roles = _fetch_unsafe
        await self.cog.drain_pending_role_writes()
        self.assertEqual(m.add_calls, [])
        self.assertEqual(list_bindings(self.conn, board.id)[0].warning_code, "role_ineligible")
        self.cog._role_write_backoff.clear()

        # 3. When fetch_roles returns an eligible role, grants using the fetched role object.
        safe_fetched = _FakeRole(3001, "AlphaSafe", position=5)

        async def _fetch_safe():
            return [self.guild.default_role, self.guild.bot_role, safe_fetched]

        self.guild.fetch_roles = _fetch_safe
        await self.cog.drain_pending_role_writes()
        self.assertEqual(m.add_calls, [3001])
        self.assertIn(safe_fetched, m.roles)
        self.assertTrue(get_member_role(self.conn, "9401", "3001").confirmed)

    async def test_promotion_reaction_check_surfaces_programming_errors_and_retries_network_errors(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_promo_err_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Add fire",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )

        # 1. Expected network error (aiohttp.ClientError) is retryable and fails closed.
        async def _network_err(_rxn, _rtype) -> None:
            raise aiohttp.ClientError("connection reset")

        msg.reactions = [
            _FakeReaction("👍", me=True),
            _FakeReaction("🔥", normal_users=[_FakeMember(9501)], users_hook=_network_err),
        ]
        await self.cog.reconcile_board(board.id)
        after_net = get_board(self.conn, board.id)
        assert after_net is not None
        self.assertEqual(after_net.state, "error")
        self.assertEqual(after_net.warning_code, "reaction_check_failed")
        self.assertEqual(after_net.applied_revision, 1)

        # 2. Unexpected programming error (TypeError) surfaces instead of being swallowed.
        async def _bug_err(_rxn, _rtype) -> None:
            raise TypeError("unexpected internal bug")

        msg.reactions[1].users_hook = _bug_err
        request_board_retry(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=2,
        )
        with self.assertRaises(TypeError):
            await self.cog.reconcile_board(board.id)
        after_bug = get_board(self.conn, board.id)
        assert after_bug is not None
        self.assertEqual(after_bug.applied_revision, 1)

    async def test_rejoin_with_existing_role_updates_joined_at_so_manual_removal_not_restored(self) -> None:
        board = self._create_and_apply_board(create_key="ck_rejoin_obs_01")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 4, 1, tzinfo=timezone.utc)
        t3 = datetime(2026, 8, 1, tzinfo=timezone.utc)
        m = _FakeMember(9601, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        self.guild.members[9601] = m

        await self.cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9601,
                emoji_name="👍",
                member=m,
            )
        )
        self.assertEqual(m.add_calls, [3001])

        # Member rejoins at t2 ALREADY holding role_a.
        m.joined_at = t2
        m.roles = [self.guild.default_role, self.role_a]
        self.assertEqual(await self.cog.reconcile_member_rejoin(m), 0)
        mr = get_member_role(self.conn, "9601", "3001")
        assert mr is not None
        self.assertEqual(mr.joined_at, t2.isoformat(timespec="microseconds"))

        # Moderator manually removes role_a during membership t2 -> must NOT restore!
        m.roles = [self.guild.default_role]
        self.assertEqual(await self.cog.reconcile_member_rejoin(m), 0)
        self.assertEqual(await self.cog.run_rejoin_sweep(), 0)
        self.assertEqual(m.add_calls, [3001])

        # Subsequent leave+rejoin at t3 without role_a DOES restore.
        m.joined_at = t3
        self.assertEqual(await self.cog.reconcile_member_rejoin(m), 1)
        self.assertEqual(m.add_calls, [3001, 3001])

    async def test_embed_length_matches_discord_embed_len(self) -> None:
        long_emojis = [
            _FakeEmoji(4000000000000000000 + i, f"custom_emoji_name_pad_{i:02d}_abcdefg", animated=True)
            for i in range(20)
        ]
        self.guild.emojis.extend(long_emojis)
        staged = tuple(
            StagedBinding(
                position=i,
                emoji_key=f"custom:{e.id}",
                emoji_value=f"{e.name}:{e.id}",
                role_id="1234567890123456789",
            )
            for i, e in enumerate(long_emojis)
        )
        create_key = "k" * 64
        title = "T" * 256
        base_len = compute_board_embed_length(
            title=title,
            description="",
            bindings=staged,
            create_key=create_key,
            animated_emoji_ids={str(e.id) for e in long_emojis},
        )
        desc = "D" * (6000 - base_len)
        embed = build_board_embed(
            title=title,
            description=desc,
            bindings=staged,
            guild=self.guild,
            create_key=create_key,
        )
        self.assertEqual(len(embed), 6000)

    async def test_paused_unconfirmed_pending_add_grants_on_resume_and_removes_landed_timeout(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_pause_res_01",
        )
        await cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # 1. Unconfirmed pending add fails transiently (did not land), then board pauses.
        m_failed = _FakeMember(9701, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9701] = m_failed

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        m_failed.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9701,
                emoji_name="👍",
                member=m_failed,
            )
        )
        self.assertNotIn(self.role_a, m_failed.roles)

        # 2. Unconfirmed pending add times out AFTER actually landing on Discord.
        m_landed = _FakeMember(9702, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9702] = m_landed

        async def _timeout_after_landing(member_obj, role_obj) -> None:
            if not any(r.id == role_obj.id for r in member_obj.roles):
                member_obj.roles.append(role_obj)
            raise asyncio.TimeoutError("timed out after Discord applied role")

        m_landed.add_hook = _timeout_after_landing
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9702,
                emoji_name="🔥",
                member=m_landed,
            )
        )
        self.assertIn(self.role_b, m_landed.roles)
        mr_landed_before = get_member_role(self.conn, "9702", "3002")
        assert mr_landed_before is not None
        self.assertFalse(mr_landed_before.confirmed)
        self.assertEqual(mr_landed_before.pending_action, "add")

        # Pause board before retries run.
        pause_board(self.conn, board_id=board.id, guild_id=self.guild.id, actor="admin")
        m_failed.add_hook = None
        m_landed.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()

        # Failed add was dropped cleanly with source cleared; landed timed-out add had its role removed!
        self.assertNotIn(self.role_a, m_failed.roles)
        self.assertEqual(m_failed.remove_calls, [])
        self.assertIsNone(get_member_role(self.conn, "9701", "3001"))

        self.assertNotIn(self.role_b, m_landed.roles)
        self.assertEqual(m_landed.remove_calls, [3002])
        self.assertIsNone(get_member_role(self.conn, "9702", "3002"))
        self.assertEqual(list_sources_for_board(self.conn, board.id), [])

        # Resume board while both members still hold their reactions on the message.
        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_failed], me=True),
            _FakeReaction("🔥", normal_users=[m_landed], me=True),
        ]
        enable_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board.id)

        # Both members now have their roles granted and confirmed as module-owned!
        self.assertIn(self.role_a, m_failed.roles)
        self.assertIn(self.role_b, m_landed.roles)
        mr1 = get_member_role(self.conn, "9701", "3001")
        mr2 = get_member_role(self.conn, "9702", "3002")
        assert mr1 is not None and mr2 is not None
        self.assertTrue(mr1.confirmed)
        self.assertEqual(mr1.ownership, "module")
        self.assertTrue(mr2.confirmed)
        self.assertEqual(mr2.ownership, "module")

        # Subsequent opt-out removes the re-granted role cleanly.
        await cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9702,
                emoji_name="🔥",
            )
        )
        self.assertNotIn(self.role_b, m_landed.roles)
        self.assertEqual(m_landed.remove_calls, [3002, 3002])

    async def test_fresh_add_unconfirmed_pending_add_survives_pause_and_grants_on_resume(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            create_key="ck_fresh_pause_res_01",
        )
        await cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # Pre-existing reactor before remap must NOT be granted on catch-up after remap/resume.
        m_old = _FakeMember(9710, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9710] = m_old
        msg.reactions = [
            _FakeReaction("👍", normal_users=[], me=True),
            _FakeReaction("🔥", normal_users=[m_old], me=True),
        ]

        # Remap both emojis so both bindings permanently require a fresh add.
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=board.revision,
            title="Roles",
            description="Remapped bindings",
            bindings=[BindingInput(0, "👍", "3002"), BindingInput(1, "🔥", "3001")],
            actor="admin",
        )
        await cog.reconcile_board(board.id)
        bindings_by_key = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        self.assertTrue(bindings_by_key["unicode:👍"].require_fresh_add)
        self.assertTrue(bindings_by_key["unicode:🔥"].require_fresh_add)
        self.assertNotIn(self.role_a, m_old.roles)

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        async def _timeout_after_landing(member_obj, role_obj) -> None:
            if not any(r.id == role_obj.id for r in member_obj.roles):
                member_obj.roles.append(role_obj)
            raise asyncio.TimeoutError("timed out after Discord applied role")

        # 1. Accepted fresh add whose first grant fails transiently (did not land).
        m_failed = _FakeMember(9711, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9711] = m_failed
        m_failed.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9711,
                emoji_name="🔥",
                member=m_failed,
            )
        )
        self.assertNotIn(self.role_a, m_failed.roles)

        # 2. Accepted fresh add whose first grant timed out AFTER landing on Discord.
        m_landed = _FakeMember(9712, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9712] = m_landed
        m_landed.add_hook = _timeout_after_landing
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9712,
                emoji_name="👍",
                member=m_landed,
            )
        )
        self.assertIn(self.role_b, m_landed.roles)

        # Pause board and drop pending adds before retry.
        pause_board(self.conn, board_id=board.id, guild_id=self.guild.id, actor="admin")
        m_failed.add_hook = None
        m_landed.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()

        # Both fresh-add sources survive; landed timed-out role was removed while paused.
        self.assertNotIn(self.role_a, m_failed.roles)
        self.assertEqual(m_failed.remove_calls, [])
        self.assertNotIn(self.role_b, m_landed.roles)
        self.assertEqual(m_landed.remove_calls, [3002])

        mr_failed_paused = get_member_role(self.conn, "9711", "3001")
        mr_landed_paused = get_member_role(self.conn, "9712", "3002")
        assert mr_failed_paused is not None and mr_landed_paused is not None
        self.assertFalse(mr_failed_paused.confirmed)
        self.assertIsNone(mr_failed_paused.pending_action)
        self.assertFalse(mr_landed_paused.confirmed)
        self.assertIsNone(mr_landed_paused.pending_action)
        self.assertEqual(
            {(s.member_id, s.role_id) for s in list_sources_for_board(self.conn, board.id)},
            {("9711", "3001"), ("9712", "3002")},
        )

        # Resume board while accepted reactors (and unaccepted m_old) still have reactions on message.
        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_landed], me=True),
            _FakeReaction("🔥", normal_users=[m_old, m_failed], me=True),
        ]
        enable_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board.id)

        # Accepted fresh-add reactors receive and confirm their roles; unaccepted m_old stays ungranted.
        self.assertIn(self.role_a, m_failed.roles)
        self.assertIn(self.role_b, m_landed.roles)
        self.assertNotIn(self.role_a, m_old.roles)
        self.assertIsNone(get_member_role(self.conn, "9710", "3001"))

        mr1 = get_member_role(self.conn, "9711", "3001")
        mr2 = get_member_role(self.conn, "9712", "3002")
        assert mr1 is not None and mr2 is not None
        self.assertTrue(mr1.confirmed)
        self.assertEqual(mr1.ownership, "module")
        self.assertIsNone(mr1.pending_action)
        self.assertTrue(mr2.confirmed)
        self.assertEqual(mr2.ownership, "module")
        self.assertIsNone(mr2.pending_action)

        # Subsequent opt-out removes the granted role cleanly.
        await cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9711,
                emoji_name="🔥",
            )
        )
        self.assertNotIn(self.role_a, m_failed.roles)
        self.assertIsNone(get_member_role(self.conn, "9711", "3001"))

    async def test_two_boards_sharing_role_resume_one_while_other_stays_paused(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        # Board 1: fresh-add bindings (via remap) for role_a (3001) and role_b (3002).
        board1 = self._create_and_apply_board(
            [BindingInput(0, "👍", "3002"), BindingInput(1, "🔥", "3001")],
            create_key="ck_shared_b1",
        )
        await cog.reconcile_board(board1.id)
        board1 = get_board(self.conn, board1.id)
        assert board1 is not None and board1.message_id is not None
        msg1 = self.channel.messages[int(board1.message_id)]
        stage_board_edit(
            self.conn,
            board_id=board1.id,
            guild_id=self.guild.id,
            expected_revision=board1.revision,
            title="Board 1",
            description="Fresh-add bindings",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )
        await cog.reconcile_board(board1.id)
        for b in list_bindings(self.conn, board1.id):
            self.assertTrue(b.require_fresh_add)

        # Board 2: ordinary bindings sharing the same roles (3001 and 3002).
        board2 = self._create_and_apply_board(
            [BindingInput(0, "⭐", "3001"), BindingInput(1, "🎉", "3002")],
            create_key="ck_shared_b2",
        )
        await cog.reconcile_board(board2.id)
        board2 = get_board(self.conn, board2.id)
        assert board2 is not None and board2.message_id is not None
        msg2 = self.channel.messages[int(board2.message_id)]

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        # m_both_a reacts on Board 1 (fresh-add) and Board 2 (ordinary) for role_a.
        m_both_a = _FakeMember(9721, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9721] = m_both_a
        m_both_a.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9721,
                emoji_name="👍",
                member=m_both_a,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg2.id,
                user_id=9721,
                emoji_name="⭐",
                member=m_both_a,
            )
        )

        # m_b1_only reacts ONLY on Board 1 (fresh-add) for role_a.
        m_b1_only = _FakeMember(9722, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9722] = m_b1_only
        m_b1_only.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9722,
                emoji_name="👍",
                member=m_b1_only,
            )
        )

        # m_both_b reacts on Board 1 (fresh-add) and Board 2 (ordinary) for role_b.
        m_both_b = _FakeMember(9723, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9723] = m_both_b
        m_both_b.add_hook = _fail_500
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9723,
                emoji_name="🔥",
                member=m_both_b,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg2.id,
                user_id=9723,
                emoji_name="🎉",
                member=m_both_b,
            )
        )

        # Pause BOTH boards and drop pending adds.
        pause_board(self.conn, board_id=board1.id, guild_id=self.guild.id, actor="admin")
        pause_board(self.conn, board_id=board2.id, guild_id=self.guild.id, actor="admin")
        m_both_a.add_hook = None
        m_b1_only.add_hook = None
        m_both_b.add_hook = None
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()

        # Ordinary Board 2 sources were retired; fresh-add Board 1 sources survived.
        self.assertEqual(list_sources_for_board(self.conn, board2.id), [])
        self.assertEqual(
            {(s.member_id, s.role_id) for s in list_sources_for_board(self.conn, board1.id)},
            {("9721", "3001"), ("9722", "3001"), ("9723", "3002")},
        )
        self.assertNotIn(self.role_a, m_both_a.roles)
        self.assertNotIn(self.role_a, m_b1_only.roles)
        self.assertNotIn(self.role_b, m_both_b.roles)

        # Case A: Resume Board 2 (ordinary) while Board 1 (fresh-add) stays paused.
        msg1.reactions = [
            _FakeReaction("👍", normal_users=[m_both_a, m_b1_only], me=True),
            _FakeReaction("🔥", normal_users=[m_both_b], me=True),
        ]
        msg2.reactions = [
            _FakeReaction("⭐", normal_users=[m_both_a], me=True),
            _FakeReaction("🎉", normal_users=[], me=True),
        ]
        enable_board(
            self.conn,
            board_id=board2.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board2.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board2.id)

        # m_both_a is granted via Board 2 catch-up; m_b1_only and m_both_b remain ungranted while Board 1 is paused.
        self.assertIn(self.role_a, m_both_a.roles)
        mr_both_a = get_member_role(self.conn, "9721", "3001")
        assert mr_both_a is not None
        self.assertTrue(mr_both_a.confirmed)
        self.assertIsNone(mr_both_a.pending_action)

        self.assertNotIn(self.role_a, m_b1_only.roles)
        self.assertNotIn(self.role_b, m_both_b.roles)

        # Case B: Now pause Board 2 again and resume Board 1 (fresh-add) while Board 2 stays paused.
        pause_board(self.conn, board_id=board2.id, guild_id=self.guild.id, actor="admin")
        await cog.reconcile_board(board2.id)
        enable_board(
            self.conn,
            board_id=board1.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board1.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board1.id)

        # Both m_b1_only and m_both_b are granted via Board 1's preserved fresh-add sources while Board 2 stays paused.
        self.assertIn(self.role_a, m_b1_only.roles)
        self.assertIn(self.role_b, m_both_b.roles)
        mr_b1_only = get_member_role(self.conn, "9722", "3001")
        mr_both_b = get_member_role(self.conn, "9723", "3002")
        assert mr_b1_only is not None and mr_both_b is not None
        self.assertTrue(mr_b1_only.confirmed)
        self.assertTrue(mr_both_b.confirmed)
        self.assertFalse(get_board(self.conn, board2.id).enabled)

    async def test_resume_before_converted_pending_removal_finishes_confirms_landed_grant(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        # Board with ordinary binding 👍 -> 3001 and remapped fresh-add binding 🔥 -> 3002.
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3001")],
            create_key="ck_res_before_rem_01",
        )
        await cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=board.revision,
            title="Roles",
            description="Remap fire to role_b",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )
        await cog.reconcile_board(board.id)
        by_key = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        self.assertFalse(by_key["unicode:👍"].require_fresh_add)
        self.assertTrue(by_key["unicode:🔥"].require_fresh_add)

        async def _timeout_after_landing(member_obj, role_obj) -> None:
            if not any(r.id == role_obj.id for r in member_obj.roles):
                member_obj.roles.append(role_obj)
            raise asyncio.TimeoutError("timed out after Discord applied role")

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        # Both members have unconfirmed grants that actually landed on Discord before timing out.
        m_ord = _FakeMember(9731, roles=[self.guild.default_role], guild=self.guild)
        m_fresh = _FakeMember(9732, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[9731] = m_ord
        self.guild.members[9732] = m_fresh
        m_ord.add_hook = _timeout_after_landing
        m_fresh.add_hook = _timeout_after_landing

        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9731,
                emoji_name="👍",
                member=m_ord,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9732,
                emoji_name="🔥",
                member=m_fresh,
            )
        )
        self.assertIn(self.role_a, m_ord.roles)
        self.assertIn(self.role_b, m_fresh.roles)

        # Pause board; pending adds convert to pending removals, which fail transiently so they stay pending.
        pause_board(self.conn, board_id=board.id, guild_id=self.guild.id, actor="admin")
        m_ord.add_hook = None
        m_fresh.add_hook = None
        m_ord.remove_hook = _fail_500
        m_fresh.remove_hook = _fail_500
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()

        mr_ord_mid = get_member_role(self.conn, "9731", "3001")
        mr_fresh_mid = get_member_role(self.conn, "9732", "3002")
        assert mr_ord_mid is not None and mr_fresh_mid is not None
        self.assertFalse(mr_ord_mid.confirmed)
        self.assertEqual(mr_ord_mid.pending_action, "remove")
        self.assertFalse(mr_fresh_mid.confirmed)
        self.assertEqual(mr_fresh_mid.pending_action, "remove")
        # Ordinary source was retired; fresh-add source survived.
        self.assertEqual(
            {(s.member_id, s.role_id) for s in list_sources_for_board(self.conn, board.id)},
            {("9732", "3002")},
        )
        self.assertIn(("9731", "3001"), cog._role_write_backoff)
        self.assertIn(("9732", "3002"), cog._role_write_backoff)

        # Resume BEFORE the converted pending removals finish (with hooks cleared so a stray remove would succeed).
        m_ord.remove_hook = None
        m_fresh.remove_hook = None
        msg.reactions = [
            _FakeReaction("👍", normal_users=[m_ord], me=True),
            _FakeReaction("🔥", normal_users=[m_fresh], me=True),
        ]
        enable_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board.id).revision,
            actor="admin",
        )
        await cog.reconcile_board(board.id)

        # Both pending removals were cancelled, both grants confirmed as module-owned without extra add API calls, and backoff cleared.
        self.assertIn(self.role_a, m_ord.roles)
        self.assertIn(self.role_b, m_fresh.roles)
        self.assertEqual(m_ord.add_calls, [3001])
        self.assertEqual(m_fresh.add_calls, [3002])
        self.assertEqual(m_ord.remove_calls, [3001])
        self.assertEqual(m_fresh.remove_calls, [3002])

        mr_ord_after = get_member_role(self.conn, "9731", "3001")
        mr_fresh_after = get_member_role(self.conn, "9732", "3002")
        assert mr_ord_after is not None and mr_fresh_after is not None
        self.assertTrue(mr_ord_after.confirmed)
        self.assertEqual(mr_ord_after.ownership, "module")
        self.assertIsNone(mr_ord_after.pending_action)
        self.assertTrue(mr_fresh_after.confirmed)
        self.assertEqual(mr_fresh_after.ownership, "module")
        self.assertIsNone(mr_fresh_after.pending_action)
        self.assertNotIn(("9731", "3001"), cog._role_write_backoff)
        self.assertNotIn(("9732", "3002"), cog._role_write_backoff)

        # Advancing past backoff and draining performs no delayed removal.
        now_t[0] += 60.0
        await cog.drain_pending_role_writes()
        self.assertIn(self.role_a, m_ord.roles)
        self.assertIn(self.role_b, m_fresh.roles)
        self.assertEqual(m_ord.remove_calls, [3001])
        self.assertEqual(m_fresh.remove_calls, [3002])

        # Subsequent opt-out removes both confirmed roles cleanly.
        await cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9731,
                emoji_name="👍",
            )
        )
        await cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=9732,
                emoji_name="🔥",
            )
        )
        self.assertNotIn(self.role_a, m_ord.roles)
        self.assertNotIn(self.role_b, m_fresh.roles)
        self.assertIsNone(get_member_role(self.conn, "9731", "3001"))
        self.assertIsNone(get_member_role(self.conn, "9732", "3002"))

    async def test_catchup_does_not_confirm_role_removed_between_member_fetch_and_lock(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        # Board 1 has ordinary 👍 -> 3001 and remapped fresh-add 🔥 -> 3002.
        board1 = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3001")],
            create_key="ck_stale_snap_b1",
        )
        await cog.reconcile_board(board1.id)
        board1 = get_board(self.conn, board1.id)
        assert board1 is not None and board1.message_id is not None
        msg1 = self.channel.messages[int(board1.message_id)]
        stage_board_edit(
            self.conn,
            board_id=board1.id,
            guild_id=self.guild.id,
            expected_revision=board1.revision,
            title="Roles",
            description="Remap fire to role_b",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )
        await cog.reconcile_board(board1.id)

        # Board 2 has a remapped fresh-add binding ⭐ -> 3001 sharing role_a with Board 1.
        board2 = self._create_and_apply_board(
            [BindingInput(0, "⭐", "3002")],
            create_key="ck_stale_snap_b2",
        )
        await cog.reconcile_board(board2.id)
        board2 = get_board(self.conn, board2.id)
        assert board2 is not None and board2.message_id is not None
        msg2 = self.channel.messages[int(board2.message_id)]
        stage_board_edit(
            self.conn,
            board_id=board2.id,
            guild_id=self.guild.id,
            expected_revision=board2.revision,
            title="Roles 2",
            description="Remap star to role_a",
            bindings=[BindingInput(0, "⭐", "3001")],
            actor="admin",
        )
        await cog.reconcile_board(board2.id)

        async def _timeout_after_landing(member_obj, role_obj) -> None:
            if not any(r.id == role_obj.id for r in member_obj.roles):
                member_obj.roles.append(role_obj)
            raise asyncio.TimeoutError("timed out after Discord applied role")

        async def _fail_500(_m, _r) -> None:
            raise _make_http_error(500, "transient")

        # 9741: Step 1 (surviving fresh-add source on Board 1).
        # 9742: Step 2 (ordinary source on Board 1 only; finalize_role_remove deletes mr).
        # 9743: Step 2 (ordinary source on Board 1 + surviving paused fresh-add source on Board 2).
        m_fresh = _FakeMember(9741, roles=[self.guild.default_role], guild=self.guild)
        m_ord = _FakeMember(9742, roles=[self.guild.default_role], guild=self.guild)
        m_ord_shared = _FakeMember(9743, roles=[self.guild.default_role], guild=self.guild)
        for m in (m_fresh, m_ord, m_ord_shared):
            self.guild.members[m.id] = m
            m.add_hook = _timeout_after_landing

        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9741,
                emoji_name="🔥",
                member=m_fresh,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9742,
                emoji_name="👍",
                member=m_ord,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg2.id,
                user_id=9743,
                emoji_name="⭐",
                member=m_ord_shared,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg1.id,
                user_id=9743,
                emoji_name="👍",
                member=m_ord_shared,
            )
        )
        self.assertIn(self.role_b, m_fresh.roles)
        self.assertIn(self.role_a, m_ord.roles)
        self.assertIn(self.role_a, m_ord_shared.roles)

        # Pause both boards and convert all three unconfirmed adds into failing pending removals.
        pause_board(self.conn, board_id=board1.id, guild_id=self.guild.id, actor="admin")
        pause_board(self.conn, board_id=board2.id, guild_id=self.guild.id, actor="admin")
        for m in (m_fresh, m_ord, m_ord_shared):
            m.add_hook = None
            m.remove_hook = _fail_500
        now_t[0] += 30.0
        await cog.drain_pending_role_writes()
        for mid, rid in (("9741", "3002"), ("9742", "3001"), ("9743", "3001")):
            mr_mid = get_member_role(self.conn, mid, rid)
            assert mr_mid is not None
            self.assertFalse(mr_mid.confirmed)
            self.assertEqual(mr_mid.pending_action, "remove")

        # Allow pending removals to succeed once triggered during the catch-up fetch window.
        for m in (m_fresh, m_ord, m_ord_shared):
            m.remove_hook = None
        now_t[0] += 60.0

        msg1.reactions = [
            _FakeReaction("👍", normal_users=[m_ord, m_ord_shared], me=True),
            _FakeReaction("🔥", normal_users=[m_fresh], me=True),
        ]
        enable_board(
            self.conn,
            board_id=board1.id,
            guild_id=self.guild.id,
            expected_revision=get_board(self.conn, board1.id).revision,
            actor="admin",
        )

        # Simulate members intent off (uncached members) so catch-up relies on fetch_member.
        orig_get_member = self.guild.get_member
        orig_resolve_member = cog._resolve_member
        orig_drain = cog.drain_pending_role_writes
        fetched_ids: set[int] = set()
        race_triggered = False
        pre_drain_snapshot: dict[tuple[str, str], object] = {}

        async def _resolve_then_complete_removals(guild_arg, user_id: int):
            nonlocal race_triggered
            member_obj = await orig_resolve_member(guild_arg, user_id)
            snapshot = (
                SimpleNamespace(
                    id=member_obj.id,
                    roles=list(member_obj.roles),
                    joined_at=member_obj.joined_at,
                    bot=member_obj.bot,
                )
                if member_obj is not None
                else None
            )
            fetched_ids.add(int(user_id))
            if not race_triggered and fetched_ids >= {9741, 9742, 9743}:
                race_triggered = True
                # Complete all three pending removals AFTER catch-up captured stale snapshots
                # (with roles still held) and BEFORE catch-up acquires per-pair locks.
                await orig_drain()
                self.assertNotIn(self.role_b, m_fresh.roles)
                self.assertNotIn(self.role_a, m_ord.roles)
                self.assertNotIn(self.role_a, m_ord_shared.roles)
                mr_f = get_member_role(self.conn, "9741", "3002")
                mr_s = get_member_role(self.conn, "9743", "3001")
                assert mr_f is not None and mr_s is not None
                self.assertFalse(mr_f.confirmed)
                self.assertIsNone(mr_f.pending_action)
                self.assertIsNone(get_member_role(self.conn, "9742", "3001"))
                self.assertFalse(mr_s.confirmed)
                self.assertIsNone(mr_s.pending_action)
            return snapshot

        async def _observe_before_post_catchup_drain(*, limit=None):
            if race_triggered and not pre_drain_snapshot:
                for pair in (("9741", "3002"), ("9742", "3001"), ("9743", "3001")):
                    pre_drain_snapshot[pair] = get_member_role(self.conn, pair[0], pair[1])
            return await orig_drain(limit=limit)

        self.guild.get_member = lambda _uid: None
        cog._resolve_member = _resolve_then_complete_removals
        cog.drain_pending_role_writes = _observe_before_post_catchup_drain
        try:
            await cog.reconcile_board(board1.id)
        finally:
            self.guild.get_member = orig_get_member
            cog._resolve_member = orig_resolve_member
            cog.drain_pending_role_writes = orig_drain

        self.assertTrue(race_triggered)

        # Immediately after catch-up applied (while roles were absent), no row was falsely confirmed.
        self.assertEqual(
            set(pre_drain_snapshot.keys()),
            {("9741", "3002"), ("9742", "3001"), ("9743", "3001")},
        )
        for pair, mr_pre in pre_drain_snapshot.items():
            assert mr_pre is not None, f"missing row for {pair}"
            self.assertEqual(mr_pre.ownership, "module")
            self.assertFalse(mr_pre.confirmed)
            self.assertEqual(mr_pre.pending_action, "add")

        # After post-catchup drain re-checked live members under locks, all three roles are re-granted and confirmed.
        self.assertIn(self.role_b, m_fresh.roles)
        self.assertIn(self.role_a, m_ord.roles)
        self.assertIn(self.role_a, m_ord_shared.roles)
        self.assertEqual(m_fresh.add_calls, [3002, 3002])
        self.assertEqual(m_ord.add_calls, [3001, 3001])
        self.assertEqual(m_ord_shared.add_calls, [3001, 3001])
        for mid, rid in (("9741", "3002"), ("9742", "3001"), ("9743", "3001")):
            mr_final = get_member_role(self.conn, mid, rid)
            assert mr_final is not None
            self.assertEqual(mr_final.ownership, "module")
            self.assertTrue(mr_final.confirmed)
            self.assertIsNone(mr_final.pending_action)

    async def test_delete_during_in_flight_post_and_post_recovery_failure_still_deletes(self) -> None:
        # 1. Delete racing an in-flight POST that fails keeps state='deleting' and deletes without manual retry.
        board1 = self._create_and_apply_board(create_key="ck_del_race_p1")

        async def _fail_post_after_delete(_route, _req_json):
            request_board_delete(
                self.conn,
                board_id=board1.id,
                guild_id=self.guild.id,
                expected_revision=1,
                actor="admin",
            )
            raise asyncio.TimeoutError("POST timed out")

        self.bot.http.hook = _fail_post_after_delete
        await self.cog.reconcile_board(board1.id)
        self.bot.http.hook = None

        after_post_fail = get_board(self.conn, board1.id)
        assert after_post_fail is not None
        self.assertTrue(after_post_fail.delete_requested)
        self.assertEqual(after_post_fail.state, "deleting")

        # Next pass starts and completes deletion without manual Retry!
        await self.cog.reconcile_board(board1.id)
        self.assertIsNone(get_board(self.conn, board1.id))

        # 2. Delete racing an in-flight post-recovery history lookup that fails also stays 'deleting' and deletes.
        board2 = self._create_and_apply_board(create_key="ck_del_race_p2")
        remote_id = discord.utils.time_snowflake(datetime.now(timezone.utc)) + 800

        async def _timeout_post_landed(_route, req_json):
            embeds = [discord.Embed.from_dict(e) for e in req_json["embeds"]]
            real_msg = _FakeMessage(remote_id, self.bot.user.id, embeds=embeds)
            self.channel.messages[remote_id] = real_msg
            self.channel.history_messages = [real_msg]
            raise asyncio.TimeoutError("POST timed out after landing")

        self.bot.http.hook = _timeout_post_landed
        await self.cog.reconcile_board(board2.id)
        self.bot.http.hook = None

        orig_history = self.channel.history
        race_fired = False

        def _racing_history(*, limit=None, after=None, oldest_first=False):
            nonlocal race_fired
            if not race_fired:
                race_fired = True
                request_board_delete(
                    self.conn,
                    board_id=board2.id,
                    guild_id=self.guild.id,
                    expected_revision=1,
                    actor="admin",
                )

                async def _err_gen():
                    raise _make_http_error(500, "history failed during delete race")
                    yield  # pragma: no cover

                return _err_gen()
            return orig_history(limit=limit, after=after, oldest_first=oldest_first)

        self.channel.history = _racing_history
        await self.cog.reconcile_board(board2.id)

        after_hist_fail = get_board(self.conn, board2.id)
        assert after_hist_fail is not None
        self.assertTrue(after_hist_fail.delete_requested)
        self.assertEqual(after_hist_fail.state, "deleting")

        # Next pass runs deletion, finds the landed message in history, deletes it, and removes the board!
        await self.cog.reconcile_board(board2.id)
        self.assertTrue(self.channel.messages[remote_id].deleted)
        self.assertIsNone(get_board(self.conn, board2.id))

    async def test_failing_board_does_not_block_unrelated_member_rejoin_sweep(self) -> None:
        now_t = [100.0]
        cog = ReactionRoles(self.bot, worker_interval=60.0, monotonic=lambda: now_t[0])
        cog._gateway_connected = True

        channel2 = _FakeChannel(2002, "roles-two")
        self.guild.channels.append(channel2)
        sync_guild_channels(
            self.conn,
            self.guild.id,
            [
                ChannelRecord(channel_id="2001", name="roles", kind="text"),
                ChannelRecord(channel_id="2002", name="roles-two", kind="text"),
            ],
        )

        b_failing, _ = create_board(
            self.conn,
            guild_id=self.guild.id,
            channel_id=self.channel.id,
            title="Board 1",
            description="Fails later",
            bindings=[BindingInput(0, "👍", "3001")],
            create_key="ck_sweep_fail_01",
            actor="admin",
        )
        b_healthy, _ = create_board(
            self.conn,
            guild_id=self.guild.id,
            channel_id=channel2.id,
            title="Board 2",
            description="Stays healthy",
            bindings=[BindingInput(0, "🔥", "3002")],
            create_key="ck_sweep_ok_02",
            actor="admin",
        )
        await cog.reconcile_board(b_failing.id)
        await cog.reconcile_board(b_healthy.id)
        b_failing = get_board(self.conn, b_failing.id)
        b_healthy = get_board(self.conn, b_healthy.id)
        assert b_failing is not None and b_failing.message_id is not None
        assert b_healthy is not None and b_healthy.message_id is not None

        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        m_blocked = _FakeMember(9801, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        m_unrelated = _FakeMember(9802, roles=[self.guild.default_role], joined_at=t1, guild=self.guild)
        self.guild.members[9801] = m_blocked
        self.guild.members[9802] = m_unrelated

        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=int(b_failing.message_id),
                user_id=9801,
                emoji_name="👍",
                member=m_blocked,
            )
        )
        await cog.on_raw_reaction_add(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=channel2.id,
                message_id=int(b_healthy.message_id),
                user_id=9802,
                emoji_name="🔥",
                member=m_unrelated,
            )
        )
        self.assertEqual(m_blocked.add_calls, [3001])
        self.assertEqual(m_unrelated.add_calls, [3002])

        # Both members leave and rejoin while offline.
        m_blocked.roles = [self.guild.default_role]
        m_blocked.joined_at = t2
        m_unrelated.roles = [self.guild.default_role]
        m_unrelated.joined_at = t2
        self.channel.messages[int(b_failing.message_id)].reactions = [
            _FakeReaction("👍", normal_users=[m_blocked], me=True)
        ]
        channel2.messages[int(b_healthy.message_id)].reactions = [
            _FakeReaction("🔥", normal_users=[m_unrelated], me=True)
        ]

        # Board 1 is errored with a persistent channel fetch failure.
        update_board_status(self.conn, b_failing.id, state="error", warning_code="edit_failed")
        self.channel.fetch_error = _make_http_error(500, "persistent channel failure")

        # READY lifecycle sync runs catch-up on both boards; Board 1 fails, Board 2 succeeds.
        await cog.run_lifecycle_sync()
        self.assertTrue(get_board(self.conn, b_failing.id).needs_catchup)
        self.assertFalse(get_board(self.conn, b_healthy.id).needs_catchup)

        # Unrelated member's rejoin restore succeeded despite Board 1 failing!
        self.assertIn(self.role_b, m_unrelated.roles)
        self.assertEqual(m_unrelated.add_calls, [3002, 3002])
        # Member on failing Board 1 is still deferred until Board 1 catches up.
        self.assertNotIn(self.role_a, m_blocked.roles)
        self.assertEqual(m_blocked.add_calls, [3001])

        # Once Board 1 recovers, its member is restored and the sweep completes.
        self.channel.fetch_error = None
        now_t[0] += 30.0
        await cog.run_worker_pass()
        self.assertFalse(get_board(self.conn, b_failing.id).needs_catchup)
        self.assertIn(self.role_a, m_blocked.roles)
        self.assertEqual(m_blocked.add_calls, [3001, 3001])
        self.assertFalse(cog._rejoin_sweep_pending)

    async def test_unexpected_error_during_apply_stops_retry_storm_and_propagates(self) -> None:
        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_unexp_apply_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=1,
            title="Roles v2",
            description="Triggers bug",
            bindings=[BindingInput(0, "👍", "3001"), BindingInput(1, "🔥", "3002")],
            actor="admin",
        )

        bug_calls = 0

        async def _bug_in_check(_rxn, _rtype) -> None:
            nonlocal bug_calls
            bug_calls += 1
            raise TypeError("internal programming error")

        msg.reactions = [
            _FakeReaction("👍", me=True),
            _FakeReaction("🔥", normal_users=[_FakeMember(9901)], users_hook=_bug_in_check),
        ]

        # Error propagates AND marks board error + _board_error_revision instead of leaving it syncing.
        with self.assertRaises(TypeError):
            await self.cog.reconcile_board(board.id)
        self.assertEqual(bug_calls, 1)

        errored = get_board(self.conn, board.id)
        assert errored is not None
        self.assertEqual(errored.state, "error")
        self.assertEqual(errored.warning_code, "edit_unexpected_error")
        self.assertEqual(errored.applied_revision, 1)

        # Subsequent worker passes do NOT re-claim or retry the broken edit (no 2s retry storm!).
        await self.cog.run_worker_pass()
        await self.cog.run_worker_pass()
        self.assertEqual(bug_calls, 1)

        # Explicit Retry after the bug clears succeeds.
        msg.reactions[1].users_hook = None
        request_board_retry(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=errored.revision,
        )
        await self.cog.reconcile_board(board.id)
        recovered = get_board(self.conn, board.id)
        assert recovered is not None
        self.assertEqual(recovered.state, "active")
        self.assertEqual(recovered.applied_revision, 2)

    async def test_live_embed_length_validation_matches_renamed_custom_emoji(self) -> None:
        # 19 long animated emojis + 1 short custom emoji so total sits at 6000 with desc <= 4096.
        long_role = _FakeRole(1234567890123456789, "LongRole", position=4)
        self.guild.roles.append(long_role)
        pad_emojis = [
            _FakeEmoji(
                4000000000000000000 + i,
                f"custom_emoji_name_pad_{i:02d}_abcdefg",
                animated=True,
            )
            for i in range(19)
        ]
        target_id = 4000000000000000099
        short_emoji = _FakeEmoji(target_id, "hi", animated=True)
        self.guild.emojis = [*pad_emojis, short_emoji]
        self.cog.publish_catalogs()

        create_key = "k" * 64
        title = "T" * 256
        binding_inputs = [
            BindingInput(i, f"<a:{e.name}:{e.id}>", str(long_role.id))
            for i, e in enumerate(pad_emojis)
        ] + [BindingInput(19, f"<a:hi:{target_id}>", str(long_role.id))]
        base_staged = tuple(
            StagedBinding(
                position=i,
                emoji_key=f"custom:{e.id}",
                emoji_value=f"{e.name}:{e.id}",
                role_id=str(long_role.id),
            )
            for i, e in enumerate([*pad_emojis, short_emoji])
        )
        base_len = compute_board_embed_length(
            title=title,
            description="",
            bindings=base_staged,
            create_key=create_key,
            animated_emoji_ids={str(e.id) for e in [*pad_emojis, short_emoji]},
        )
        # Fit the 6000-char limit exactly using the catalog name ("hi").
        desc = "D" * (6000 - base_len)
        self.assertLessEqual(len(desc), 4096)
        board, _ = create_board(
            self.conn,
            guild_id=self.guild.id,
            channel_id=self.channel.id,
            title=title,
            description=desc,
            bindings=binding_inputs,
            create_key=create_key,
            actor="admin",
        )

        # Rename emoji in Discord after catalog refresh to a longer name -> exceeds 6000!
        self.guild.emojis = [
            *pad_emojis,
            _FakeEmoji(target_id, "much_longer_renamed_emoji_name", animated=True),
        ]
        built_long = build_board_embed(
            title=title,
            description=desc,
            bindings=board.staged_edit.bindings,
            guild=self.guild,
            create_key=create_key,
        )
        live_len_long = compute_live_board_embed_length(
            title=title,
            description=desc,
            bindings=board.staged_edit.bindings,
            guild=self.guild,
            create_key=create_key,
        )
        self.assertEqual(live_len_long, len(built_long))
        self.assertGreater(live_len_long, 6000)

        http_before = len(self.bot.http.requests)
        await self.cog.reconcile_board(board.id)
        # Rejected pre-dispatch with zero HTTP POSTs and no uncertain post state!
        self.assertEqual(len(self.bot.http.requests), http_before)
        errored = get_board(self.conn, board.id)
        assert errored is not None
        self.assertEqual(errored.state, "error")
        self.assertEqual(errored.warning_code, "embed_too_long")
        self.assertIsNone(errored.post_attempt_state)

        # Rename emoji to a 2-char name ("ok") so live embed is 6000 chars again -> Retry posts cleanly!
        self.guild.emojis = [*pad_emojis, _FakeEmoji(target_id, "ok", animated=True)]
        built_ok = build_board_embed(
            title=title,
            description=desc,
            bindings=board.staged_edit.bindings,
            guild=self.guild,
            create_key=create_key,
        )
        live_len_ok = compute_live_board_embed_length(
            title=title,
            description=desc,
            bindings=board.staged_edit.bindings,
            guild=self.guild,
            create_key=create_key,
        )
        self.assertEqual(live_len_ok, len(built_ok))
        self.assertEqual(live_len_ok, 6000)

        request_board_retry(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=errored.revision,
        )
        await self.cog.reconcile_board(board.id)
        posted = get_board(self.conn, board.id)
        assert posted is not None
        self.assertEqual(posted.state, "active")
        self.assertIsNotNone(posted.message_id)
        self.assertEqual(len(self.channel.messages[int(posted.message_id)].embeds[0]), 6000)

        # Same live-length consistency on edit: rename longer after save -> edit rejected before message.edit!
        self.cog.publish_catalogs()
        edit_inputs = [
            BindingInput(i, f"<a:{e.name}:{e.id}>", str(long_role.id))
            for i, e in enumerate(pad_emojis)
        ] + [BindingInput(19, f"<a:ok:{target_id}>", str(long_role.id))]
        stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild.id,
            expected_revision=posted.revision,
            title=title,
            description=desc,
            bindings=edit_inputs,
            actor="admin",
        )
        self.guild.emojis = [
            *pad_emojis,
            _FakeEmoji(target_id, "longer_edit_rename_emoji_name", animated=True),
        ]
        msg = self.channel.messages[int(posted.message_id)]
        edits_before = len(msg.edited_embeds)
        await self.cog.reconcile_board(board.id)
        self.assertEqual(len(msg.edited_embeds), edits_before)
        edit_err = get_board(self.conn, board.id)
        assert edit_err is not None
        self.assertEqual(edit_err.state, "error")
        self.assertEqual(edit_err.warning_code, "embed_too_long")

    async def test_catchup_page_budget_splits_high_count_single_reaction_across_passes(self) -> None:
        self.cog.catchup_page_budget = 2
        self.cog.role_write_batch_limit = 300

        board = self._create_and_apply_board(
            [BindingInput(0, "👍", "3001")],
            create_key="ck_page_budget_01",
        )
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # 250 reactors on a single reaction -> 3 pages of 100, 100, 50.
        reactors = [
            _FakeMember(10001 + i, roles=[self.guild.default_role], guild=self.guild)
            for i in range(250)
        ]
        for m in reactors:
            self.guild.members[m.id] = m

        rxn = _FakeReaction("👍", normal_users=reactors, me=True)
        msg.reactions = [rxn]
        update_board_status(self.conn, board.id, needs_catchup=True)

        # Pass 1 (budget=2): fetches pages 1 and 2 (200 users) and stops mid-reaction!
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn.users_page_calls), 2)
        self.assertEqual(rxn.users_page_calls[0]["limit"], 100)
        self.assertIsNone(rxn.users_page_calls[0]["after"])
        self.assertEqual(rxn.users_page_calls[1]["limit"], 100)
        self.assertEqual(rxn.users_page_calls[1]["after"], 10100)
        self.assertTrue(get_board(self.conn, board.id).needs_catchup)
        self.assertEqual(reactors[0].add_calls, [])

        # Member 10050 (already seen on page 1) removes reaction between passes -> must NOT be resurrected!
        await self.cog.on_raw_reaction_remove(
            _raw_payload(
                guild_id=self.guild.id,
                channel_id=self.channel.id,
                message_id=msg.id,
                user_id=10050,
                emoji_name="👍",
            )
        )

        # Pass 2 (budget=2): fetches page 3 (50 users) and completes catch-up!
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn.users_page_calls), 3)
        self.assertEqual(rxn.users_page_calls[2]["limit"], 100)
        self.assertEqual(rxn.users_page_calls[2]["after"], 10200)
        self.assertFalse(get_board(self.conn, board.id).needs_catchup)

        # 249 reactors granted; member 10050 skipped because of mid-scan gateway remove.
        for m in reactors:
            if m.id == 10050:
                self.assertEqual(m.add_calls, [])
            else:
                self.assertEqual(m.add_calls, [3001])

        # With budget=1 on the same 250-user reaction, it takes exactly 3 passes (1 page per pass).
        self.cog.catchup_page_budget = 1
        rxn.users_page_calls.clear()
        update_board_status(self.conn, board.id, needs_catchup=True)
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn.users_page_calls), 1)
        self.assertTrue(get_board(self.conn, board.id).needs_catchup)
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn.users_page_calls), 2)
        self.assertTrue(get_board(self.conn, board.id).needs_catchup)
        await self.cog.run_worker_pass()
        self.assertEqual(len(rxn.users_page_calls), 3)
        self.assertFalse(get_board(self.conn, board.id).needs_catchup)


if __name__ == "__main__":
    unittest.main()
