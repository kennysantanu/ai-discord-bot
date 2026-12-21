"""Tests for modules.reaction_roles.cog and modules.reaction_roles.discord_ops."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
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
    )
    from aibot.core.registry import MANIFESTS, seed_features, set_desired
    from modules.reaction_roles.cog import ReactionRoles
    from modules.reaction_roles.discord_ops import (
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

    @property
    def normal_count(self) -> int:
        return len(self.normal_users)

    @property
    def burst_count(self) -> int:
        return len(self.burst_users)

    def users(self, *, limit=None, type=None):
        _ = limit
        self.users_calls.append(type)

        async def _gen():
            if self.users_hook is not None:
                await self.users_hook(self, type)
            items = (
                self.burst_users
                if type == ReactionType.burst
                else self.normal_users
            )
            for u in list(items):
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

    # --- Test 2: Eligibility evaluates permissions the role grants & unlocked channels ---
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

    # --- Test 3: Missed opt-outs reconciled before rejoin restore; RESUME skips new scan/sweep ---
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

    # --- Test 5: Interleaved SQLite writer commits independently ---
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

    # --- Test 6: Definitive member or role 404 ends pending work ---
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

    # --- Test 7: Uncertain post recovery, nonce payload, no pre-send history fetch ---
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
        await self.cog.reconcile_board(board_unc.id)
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

    # --- Test 9, 13, 15: Pending/failed edit routing, Pause wins during apply, superseding Save wins ---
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

        # Test 9: Unreact during pending edit removes last-source role against applied binding!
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

        # Test 15: Superseding Save (rev 3) arrives between Discord edit and promotion!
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

        # Now run rev 3: Pause arrives while rev 3 is editing (Test 13)!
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

    # --- Test 10 & Test 16: Add/remove between scan pages & clear invalidates scan ---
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
        # Test 16: clear-emoji on 🔥 while scan is in progress!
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

    # --- Test 11: Catch-up ordinary vs fresh-add flag (remap, unbind+rebind, pre-existing burst/normal, L-B) ---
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

        # L-B: If promotion-time reaction check fails, treat as retryable failure BEFORE promotion!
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

    # --- Test 12: Ownership & reaction kinds (preexisting never removed; burst then normal) ---
    async def test_opt_out_ownership_and_reaction_kinds_no_rest_scan(self) -> None:
        board = self._create_and_apply_board(create_key="ck_kinds_001")
        await self.cog.reconcile_board(board.id)
        board = get_board(self.conn, board.id)
        assert board is not None and board.message_id is not None
        msg = self.channel.messages[int(board.message_id)]

        # Preexisting holder never loses role on unreact.
        m_pre = _FakeMember(7701, roles=[self.guild.default_role, self.role_a], guild=self.guild)
        m_mod = _FakeMember(7702, roles=[self.guild.default_role], guild=self.guild)
        self.guild.members[7701] = m_pre
        self.guild.members[7702] = m_mod

        await self.cog.on_raw_reaction_add(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7701, emoji_name="👍", member=m_pre)
        )
        await self.cog.on_raw_reaction_remove(
            _raw_payload(guild_id=self.guild.id, channel_id=self.channel.id, message_id=msg.id, user_id=7701, emoji_name="👍")
        )
        self.assertEqual(m_pre.remove_calls, [])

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

    # --- Test 14 & Test 18: Configuration retirement, multi-board source, staged deletion ---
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

    # --- Test 17: Re-add survives an in-flight removal (landed & uncertain) ---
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


if __name__ == "__main__":
    unittest.main()
