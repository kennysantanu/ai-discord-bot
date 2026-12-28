"""Tests for reaction-roles SQLite storage, validation, and state transitions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from aibot.core.channels import ChannelRecord, sync_guild_channels
from aibot.core.db import connect
from aibot.core.migrate import migrate
from aibot.core.reaction_roles import (
    KIND_BOTH,
    KIND_BURST,
    KIND_NORMAL,
    BindingInput,
    GuildEmojiRecord,
    GuildRoleRecord,
    ReactionRoleCatalogUnavailableError,
    ReactionRoleConflictError,
    ReactionRoleNotFoundError,
    ReactionRoleValidationError,
    StagedBinding,
    acknowledge_board_toggle,
    check_or_drop_pending_add,
    complete_board_deletion,
    compute_board_embed_length,
    count_sources_for_member_role,
    create_board,
    emoji_key_from_discord,
    enable_board,
    end_pending_action_missing_member,
    end_pending_action_missing_role,
    finalize_role_grant,
    finalize_role_remove,
    get_board,
    get_catalog_status,
    get_member_role,
    list_bindings,
    list_guild_emojis,
    list_guild_roles,
    list_sources_for_board,
    parse_binding_emoji,
    pause_board,
    promote_board_bindings,
    queue_rejoin_restore,
    record_confirmed_post_message,
    record_reaction_add,
    record_reaction_clear,
    record_reaction_remove,
    request_board_delete,
    request_board_retry,
    set_catalog_readiness,
    stage_board_edit,
    sync_guild_emojis_only,
    sync_guild_roles_and_emojis,
    update_board_status,
)


class TestReactionRolesStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmp.name) / "rr.db")
        migrate(self.conn)
        self.now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        self.guild_id = "1001"
        self.channel_id = "2001"
        self._seed_catalog()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _seed_catalog(self) -> None:
        sync_guild_channels(
            self.conn,
            self.guild_id,
            [
                ChannelRecord(channel_id="2001", name="roles", kind="text"),
                ChannelRecord(channel_id="2002", name="news", kind="announcement"),
                ChannelRecord(channel_id="2003", name="voice-chat", kind="voice"),
            ],
            now=self.now.isoformat(),
        )
        sync_guild_roles_and_emojis(
            self.conn,
            self.guild_id,
            roles=[
                GuildRoleRecord(
                    role_id="3001",
                    name="Alpha",
                    color=0x112233,
                    position=5,
                    eligible=True,
                    unlocked_channels=({"id": "2010", "name": "alpha-lounge"},),
                ),
                GuildRoleRecord(
                    role_id="3002",
                    name="Beta",
                    color=0x445566,
                    position=4,
                    eligible=True,
                ),
                GuildRoleRecord(
                    role_id="3003",
                    name="AdminRole",
                    color=0xFF0000,
                    position=10,
                    eligible=False,
                    eligibility_reason="Role grants elevated permission: administrator.",
                ),
            ],
            emojis=[
                GuildEmojiRecord(emoji_id="4001", name="party", animated=False, available=True, usable=True),
                GuildEmojiRecord(emoji_id="4002", name="locked", animated=False, available=True, usable=False),
            ],
            members_intent_status="off",
            ready=True,
            started_at=(self.now - timedelta(minutes=5)).isoformat(),
            now=self.now,
        )

    def test_emoji_normalization_strips_fe0f_and_handles_custom_pasted(self) -> None:
        key_with, val_with = parse_binding_emoji("🏃\u200d♀️")
        key_without, val_without = parse_binding_emoji("🏃\u200d♀")
        self.assertEqual(key_with, key_without)
        self.assertEqual(val_with, "🏃\u200d♀️")
        self.assertEqual(val_without, "🏃\u200d♀")

        ckey, cval = parse_binding_emoji("<a:party:4001>")
        self.assertEqual(ckey, "custom:4001")
        self.assertEqual(cval, "party:4001")

        self.assertEqual(emoji_key_from_discord("❤️", None), "unicode:❤")
        self.assertEqual(emoji_key_from_discord("❤", None), "unicode:❤")
        self.assertEqual(emoji_key_from_discord("renamed", 4001), "custom:4001")

    def test_create_dedup_validation_and_atomic_audit(self) -> None:
        board, dup = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Choose roles",
            description="React below to opt in.",
            bindings=[
                BindingInput(position=0, emoji_input="👍", role_id="3001"),
                BindingInput(position=1, emoji_input="<:party:4001>", role_id="3002"),
            ],
            create_key="board_create_key_1",
            actor="admin",
            now=self.now,
        )
        self.assertFalse(dup)
        self.assertEqual(board.revision, 1)
        self.assertEqual(board.applied_revision, 0)
        self.assertTrue(board.has_pending_edit)
        self.assertEqual(board.state, "posting")
        self.assertEqual(len(list_bindings(self.conn, board.id)), 0)

        # Duplicate create_key returns same board without extra audit entry.
        again, dup2 = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Different ignored",
            description="Ignored",
            bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
            create_key="board_create_key_1",
            actor="admin",
            now=self.now,
        )
        self.assertTrue(dup2)
        self.assertEqual(again.id, board.id)
        audits = self.conn.execute(
            "SELECT action, actor, target, change_json FROM audit_log ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0]["action"], "reaction_roles.create")
        self.assertEqual(audits[0]["target"], str(board.id))

        # Reject duplicate emoji including U+FE0F variants.
        with self.assertRaises(ReactionRoleValidationError) as ctx:
            create_board(
                self.conn,
                guild_id=self.guild_id,
                channel_id=self.channel_id,
                title="Dupes",
                description="Desc",
                bindings=[
                    BindingInput(position=0, emoji_input="🏃\u200d♀️", role_id="3001"),
                    BindingInput(position=1, emoji_input="🏃\u200d♀", role_id="3002"),
                ],
                create_key="board_create_key_2",
                actor="admin",
                now=self.now,
            )
        self.assertIn("bindings.1.emoji", ctx.exception.field_errors)

        # Reject noncontiguous positions, unsafe role, unusable emoji, voice channel, >20 bindings.
        with self.assertRaises(ReactionRoleValidationError):
            create_board(
                self.conn,
                guild_id=self.guild_id,
                channel_id="2003",
                title="Voice",
                description="Desc",
                bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
                create_key="board_create_key_3",
                actor="admin",
                now=self.now,
            )
        with self.assertRaises(ReactionRoleValidationError):
            create_board(
                self.conn,
                guild_id=self.guild_id,
                channel_id=self.channel_id,
                title="Unsafe",
                description="Desc",
                bindings=[BindingInput(position=0, emoji_input="👍", role_id="3003")],
                create_key="board_create_key_4",
                actor="admin",
                now=self.now,
            )
        with self.assertRaises(ReactionRoleValidationError):
            create_board(
                self.conn,
                guild_id=self.guild_id,
                channel_id=self.channel_id,
                title="Gap",
                description="Desc",
                bindings=[
                    BindingInput(position=0, emoji_input="👍", role_id="3001"),
                    BindingInput(position=2, emoji_input="🔥", role_id="3002"),
                ],
                create_key="board_create_key_5",
                actor="admin",
                now=self.now,
            )

        # Failed validations wrote zero extra audit entries.
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0], 1)

    def test_swapping_two_bindings_preserves_ids_sources_and_ownership(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Roles",
            description="Pick",
            bindings=[
                BindingInput(position=0, emoji_input="👍", role_id="3001"),
                BindingInput(position=1, emoji_input="🔥", role_id="3002"),
            ],
            create_key="swap_key_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9001", now=self.now)
        ok, _ = promote_board_bindings(
            self.conn,
            board.id,
            expected_revision=1,
            staged_bindings=board.staged_edit.bindings,
            now=self.now,
        )
        self.assertTrue(ok)
        before_bindings = list_bindings(self.conn, board.id)
        self.assertEqual([b.emoji_key for b in before_bindings], ["unicode:👍", "unicode:🔥"])
        id_thumb, id_fire = before_bindings[0].id, before_bindings[1].id

        # Record sources and confirmed module ownership for both bindings.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=id_thumb,
            member_id="7001",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        finalize_role_grant(self.conn, member_id="7001", role_id="3001", now=self.now)
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=id_fire,
            member_id="7002",
            kind_bit=KIND_BURST,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )

        # Stage swap and promote.
        edited = stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=1,
            title="Roles",
            description="Pick",
            bindings=[
                BindingInput(position=0, emoji_input="🔥", role_id="3002"),
                BindingInput(position=1, emoji_input="👍", role_id="3001"),
            ],
            actor="admin",
            now=self.now,
        )
        assert edited.staged_edit is not None
        ok2, obsolete = promote_board_bindings(
            self.conn,
            board.id,
            expected_revision=2,
            staged_bindings=edited.staged_edit.bindings,
            now=self.now,
        )
        self.assertTrue(ok2)
        self.assertEqual(obsolete, [])

        after_bindings = list_bindings(self.conn, board.id)
        self.assertEqual([b.emoji_key for b in after_bindings], ["unicode:🔥", "unicode:👍"])
        self.assertEqual(after_bindings[0].id, id_fire)
        self.assertEqual(after_bindings[1].id, id_thumb)

        sources = list_sources_for_board(self.conn, board.id)
        self.assertEqual(len(sources), 2)
        mr1 = get_member_role(self.conn, "7001", "3001")
        mr2 = get_member_role(self.conn, "7002", "3002")
        assert mr1 is not None and mr2 is not None
        self.assertEqual(mr1.ownership, "module")
        self.assertTrue(mr1.confirmed)
        self.assertEqual(mr2.ownership, "preexisting")

    def test_remap_allocates_new_id_sets_fresh_add_and_config_retirement_keeps_role(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Roles",
            description="Pick",
            bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
            create_key="remap_key_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9010", now=self.now)
        promote_board_bindings(
            self.conn, board.id, 1, staged_bindings=board.staged_edit.bindings, now=self.now
        )
        old_binding = list_bindings(self.conn, board.id)[0]

        # Member 7001 has confirmed module-owned role 3001 solely from this binding.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=old_binding.id,
            member_id="7001",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        finalize_role_grant(self.conn, member_id="7001", role_id="3001", now=self.now)

        # Member 7002 already opted out (pending_action='remove') before remap.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=old_binding.id,
            member_id="7002",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        finalize_role_grant(self.conn, member_id="7002", role_id="3001", now=self.now)
        record_reaction_remove(
            self.conn, binding_id=old_binding.id, member_id="7002", kind_bit=KIND_NORMAL, now=self.now
        )
        mr2_before = get_member_role(self.conn, "7002", "3001")
        assert mr2_before is not None
        self.assertEqual(mr2_before.pending_action, "remove")

        # Remap 👍 -> 3002 and add 🔥 -> 3001 where 🔥 already has a non-bot reaction.
        edited = stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=1,
            title="Roles",
            description="Pick",
            bindings=[
                BindingInput(position=0, emoji_input="👍", role_id="3002"),
                BindingInput(position=1, emoji_input="🔥", role_id="3001"),
            ],
            actor="admin",
            now=self.now,
        )
        assert edited.staged_edit is not None
        ok, _ = promote_board_bindings(
            self.conn,
            board.id,
            2,
            staged_bindings=edited.staged_edit.bindings,
            existing_nonbot_emoji_keys={"unicode:🔥"},
            now=self.now,
        )
        self.assertTrue(ok)
        after = list_bindings(self.conn, board.id)
        self.assertNotEqual(after[0].id, old_binding.id)
        self.assertTrue(after[0].require_fresh_add)
        self.assertTrue(after[1].require_fresh_add)

        # Member 7001's last source was retired by config -> ownership released (no removal queued, no restore).
        self.assertIsNone(get_member_role(self.conn, "7001", "3001"))
        # Member 7002's opt-out pending_action='remove' is preserved.
        mr2_after = get_member_role(self.conn, "7002", "3001")
        assert mr2_after is not None
        self.assertEqual(mr2_after.pending_action, "remove")

    def test_pause_staged_deletion_and_conflict_rules(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Board",
            description="Desc",
            bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
            create_key="delete_rules_001",
            actor="admin",
            now=self.now,
        )
        # Invalidate catalog: Pause still succeeds without catalog freshness.
        set_catalog_readiness(self.conn, ready=False, now=self.now)
        self.assertFalse(get_catalog_status(self.conn, now=self.now).fresh)

        paused = pause_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            actor="admin",
            now=self.now,
        )
        self.assertFalse(paused.enabled)
        self.assertEqual(paused.revision, 2)
        self.assertTrue(paused.has_pending_edit)  # Preserves staged revision 1!

        # Restore catalog, stage delete at current revision 2.
        self._seed_catalog()
        deleting, changed = request_board_delete(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=2,
            actor="admin",
            now=self.now,
        )
        self.assertTrue(changed)
        self.assertTrue(deleting.delete_requested)
        self.assertFalse(deleting.enabled)
        self.assertEqual(deleting.revision, 3)

        # Repeated delete at current revision is idempotent.
        deleting2, changed2 = request_board_delete(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=3,
            actor="admin",
            now=self.now,
        )
        self.assertFalse(changed2)
        self.assertEqual(deleting2.revision, 3)

        # Save and Enable conflict with 409 even at current revision 3.
        with self.assertRaises(ReactionRoleConflictError):
            stage_board_edit(
                self.conn,
                board_id=board.id,
                guild_id=self.guild_id,
                expected_revision=3,
                title="Nope",
                description="Nope",
                bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
                actor="admin",
                now=self.now,
            )
        with self.assertRaises(ReactionRoleConflictError):
            enable_board(
                self.conn,
                board_id=board.id,
                guild_id=self.guild_id,
                expected_revision=3,
                actor="admin",
                now=self.now,
            )
        # Retry conflicts while deletion is active (state != 'error').
        with self.assertRaises(ReactionRoleConflictError):
            request_board_retry(
                self.conn,
                board_id=board.id,
                guild_id=self.guild_id,
                expected_revision=3,
                now=self.now,
            )
        # Pause still bumps revision and preserves delete_requested.
        paused_del = pause_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            actor="admin",
            now=self.now,
        )
        self.assertTrue(paused_del.delete_requested)
        self.assertEqual(paused_del.revision, 4)

        # When deletion fails (state='error'), Retry succeeds without bumping revision.
        update_board_status(self.conn, board.id, state="error", warning_code="delete_denied", now=self.now)
        retried = request_board_retry(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=4,
            now=self.now,
        )
        self.assertEqual(retried.revision, 4)
        self.assertEqual(retried.retry_request_id, 1)

        # Foreign guild raises NotFound.
        with self.assertRaises(ReactionRoleNotFoundError):
            pause_board(self.conn, board_id=board.id, guild_id="9999", actor="admin", now=self.now)

    def test_provisional_first_grant_dropped_on_missing_member_and_kinds_mask(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Board",
            description="Desc",
            bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
            create_key="kinds_key_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9099", now=self.now)
        promote_board_bindings(
            self.conn, board.id, 1, staged_bindings=board.staged_edit.bindings, now=self.now
        )
        binding = list_bindings(self.conn, board.id)[0]

        # Provisional first grant (confirmed=0) for member 8001.
        res = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8001",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertTrue(res["needs_grant"])
        outcome = end_pending_action_missing_member(
            self.conn, member_id="8001", role_id="3001", now=self.now
        )
        self.assertEqual(outcome, "dropped_provisional")
        self.assertIsNone(get_member_role(self.conn, "8001", "3001"))
        self.assertEqual(count_sources_for_member_role(self.conn, "8001", "3001"), 0)

        # Normal + burst coexist on member 8002.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8002",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        finalize_role_grant(self.conn, member_id="8002", role_id="3001", now=self.now)
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8002",
            kind_bit=KIND_BURST,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        src = list_sources_for_board(self.conn, board.id)[0]
        self.assertEqual(src.kinds, KIND_BOTH)

        rem1 = record_reaction_remove(
            self.conn, binding_id=binding.id, member_id="8002", kind_bit=KIND_BURST, now=self.now
        )
        self.assertFalse(rem1["needs_remove"])
        self.assertEqual(list_sources_for_board(self.conn, board.id)[0].kinds, KIND_NORMAL)

        rem2 = record_reaction_remove(
            self.conn, binding_id=binding.id, member_id="8002", kind_bit=KIND_NORMAL, now=self.now
        )
        self.assertTrue(rem2["needs_remove"])
        finalize_role_remove(self.conn, member_id="8002", role_id="3001", now=self.now)
        self.assertIsNone(get_member_role(self.conn, "8002", "3001"))

        # Clear removes all remaining sources and queues removals.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8003",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        finalize_role_grant(self.conn, member_id="8003", role_id="3001", now=self.now)
        queued = record_reaction_clear(self.conn, board_id=board.id, now=self.now)
        self.assertEqual(queued, [("8003", "3001")])

        # Missing role 404 warns bindings and deletes member-role rows.
        deleted_count = end_pending_action_missing_role(
            self.conn, guild_id=self.guild_id, role_id="3001", now=self.now
        )
        self.assertEqual(deleted_count, 1)
        self.assertEqual(list_bindings(self.conn, board.id)[0].warning_code, "role_missing")

    def test_embed_total_6000_char_limit_enforced_on_create_and_edit(self) -> None:
        long_role_id = "1234567890123456789"
        long_emojis = [
            GuildEmojiRecord(
                emoji_id=str(4000000000000000000 + i),
                name=f"custom_emoji_name_pad_{i:02d}_abcdefg",
                animated=True,
                available=True,
                usable=True,
            )
            for i in range(20)
        ]
        sync_guild_roles_and_emojis(
            self.conn,
            self.guild_id,
            roles=[
                GuildRoleRecord(
                    role_id=long_role_id,
                    name="LongRole",
                    color=0,
                    position=5,
                    eligible=True,
                ),
            ],
            emojis=long_emojis,
            members_intent_status="off",
            ready=True,
            started_at=(self.now - timedelta(minutes=5)).isoformat(),
            now=self.now,
        )
        bindings = [
            BindingInput(
                position=i,
                emoji_input=f"<a:{e.name}:{e.emoji_id}>",
                role_id=long_role_id,
            )
            for i, e in enumerate(long_emojis)
        ]
        staged_preview = tuple(
            StagedBinding(
                position=i,
                emoji_key=f"custom:{e.emoji_id}",
                emoji_value=f"{e.name}:{e.emoji_id}",
                role_id=long_role_id,
            )
            for i, e in enumerate(long_emojis)
        )
        create_key = "k" * 64
        title = "T" * 256
        base_len = compute_board_embed_length(
            title=title,
            description="",
            bindings=staged_preview,
            create_key=create_key,
            animated_emoji_ids={e.emoji_id for e in long_emojis},
        )
        max_desc_for_6000 = 6000 - base_len
        self.assertLess(max_desc_for_6000, 4096)

        # 6001 chars total is rejected before posting.
        with self.assertRaises(ReactionRoleValidationError) as ctx_create:
            create_board(
                self.conn,
                guild_id=self.guild_id,
                channel_id=self.channel_id,
                title=title,
                description="D" * (max_desc_for_6000 + 1),
                bindings=bindings,
                create_key=create_key,
                actor="admin",
                now=self.now,
            )
        self.assertIn("description", ctx_create.exception.field_errors)
        self.assertIn("6000", ctx_create.exception.field_errors["description"])

        # Exactly 6000 chars total is accepted.
        board, dup = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title=title,
            description="D" * max_desc_for_6000,
            bindings=bindings,
            create_key=create_key,
            actor="admin",
            now=self.now,
        )
        self.assertFalse(dup)
        self.assertEqual(board.revision, 1)

        # Editing to 6001 chars total is also rejected.
        with self.assertRaises(ReactionRoleValidationError) as ctx_edit:
            stage_board_edit(
                self.conn,
                board_id=board.id,
                guild_id=self.guild_id,
                expected_revision=1,
                title=title,
                description="D" * (max_desc_for_6000 + 1),
                bindings=bindings,
                actor="admin",
                now=self.now,
            )
        self.assertIn("description", ctx_edit.exception.field_errors)
        self.assertIn("6000", ctx_edit.exception.field_errors["description"])

    def test_last_source_opt_out_preserves_unconfirmed_pending_removal(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Board",
            description="Desc",
            bindings=[BindingInput(position=0, emoji_input="🔥", role_id="3001")],
            create_key="opt_out_rem_key_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9101", now=self.now)
        promote_board_bindings(
            self.conn, board.id, 1, staged_bindings=board.staged_edit.bindings, now=self.now
        )
        # Remap 🔥 from 3001 to 3002 so the binding requires a fresh add.
        staged = stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=1,
            title="Board",
            description="Remapped",
            bindings=[BindingInput(position=0, emoji_input="🔥", role_id="3002")],
            actor="admin",
            now=self.now,
        )
        assert staged.staged_edit is not None
        promote_board_bindings(
            self.conn,
            board.id,
            staged.revision,
            staged_bindings=staged.staged_edit.bindings,
            now=self.now,
        )
        fresh_binding = list_bindings(self.conn, board.id)[0]
        self.assertTrue(fresh_binding.require_fresh_add)

        # Unconfirmed grant converted to pending removal on pause preserves its fresh-add source.
        add_res = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=fresh_binding.id,
            member_id="8101",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertTrue(add_res["needs_grant"])
        pause_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            actor="admin",
            now=self.now,
        )
        status = check_or_drop_pending_add(
            self.conn,
            guild_id=self.guild_id,
            member_id="8101",
            role_id="3002",
            now=self.now,
        )
        self.assertEqual(status, "remove")
        mr_mid = get_member_role(self.conn, "8101", "3002")
        assert mr_mid is not None
        self.assertEqual(mr_mid.ownership, "module")
        self.assertFalse(mr_mid.confirmed)
        self.assertEqual(mr_mid.pending_action, "remove")
        self.assertEqual(count_sources_for_member_role(self.conn, "8101", "3002"), 1)

        # Removing the last surviving source keeps the active pending removal queued.
        rem_res = record_reaction_remove(
            self.conn,
            binding_id=fresh_binding.id,
            member_id="8101",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertTrue(rem_res["needs_remove"])
        self.assertEqual(count_sources_for_member_role(self.conn, "8101", "3002"), 0)
        mr_after = get_member_role(self.conn, "8101", "3002")
        assert mr_after is not None
        self.assertEqual(mr_after.ownership, "module")
        self.assertFalse(mr_after.confirmed)
        self.assertEqual(mr_after.pending_action, "remove")

        # Contrast: an unconfirmed pending 'add' (not 'remove') is still cancelled and deleted.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=fresh_binding.id,
            member_id="8102",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        rem_add = record_reaction_remove(
            self.conn,
            binding_id=fresh_binding.id,
            member_id="8102",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertFalse(rem_add["needs_remove"])
        self.assertIsNone(get_member_role(self.conn, "8102", "3002"))

    def test_live_add_confirms_held_unconfirmed_module_role(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Board",
            description="Desc",
            bindings=[
                BindingInput(position=0, emoji_input="🔥", role_id="3001"),
                BindingInput(position=1, emoji_input="⭐", role_id="3002"),
            ],
            create_key="live_confirm_key_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9102", now=self.now)
        promote_board_bindings(
            self.conn, board.id, 1, staged_bindings=board.staged_edit.bindings, now=self.now
        )
        # Remap 🔥 -> 3002 as a fresh-add binding sharing role 3002 with ordinary ⭐ -> 3002.
        staged = stage_board_edit(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            expected_revision=1,
            title="Board",
            description="Shared role",
            bindings=[
                BindingInput(position=0, emoji_input="🔥", role_id="3002"),
                BindingInput(position=1, emoji_input="⭐", role_id="3002"),
            ],
            actor="admin",
            now=self.now,
        )
        assert staged.staged_edit is not None
        promote_board_bindings(
            self.conn,
            board.id,
            staged.revision,
            staged_bindings=staged.staged_edit.bindings,
            now=self.now,
        )
        by_key = {b.emoji_key: b for b in list_bindings(self.conn, board.id)}
        b_fresh = by_key["unicode:🔥"]
        b_other = by_key["unicode:⭐"]
        self.assertTrue(b_fresh.require_fresh_add)

        # Put members 8201 and 8202 into ownership='module', confirmed=0, pending_action=None
        # with a surviving fresh-add source on b_fresh (pause -> convert -> finalize_role_remove).
        for mid in ("8201", "8202"):
            record_reaction_add(
                self.conn,
                guild_id=self.guild_id,
                binding_id=b_fresh.id,
                member_id=mid,
                kind_bit=KIND_NORMAL,
                member_has_role=False,
                member_joined_at=None,
                board_eligible_for_new=True,
                now=self.now,
            )
        pause_board(
            self.conn,
            board_id=board.id,
            guild_id=self.guild_id,
            actor="admin",
            now=self.now,
        )
        for mid in ("8201", "8202"):
            self.assertEqual(
                check_or_drop_pending_add(
                    self.conn,
                    guild_id=self.guild_id,
                    member_id=mid,
                    role_id="3002",
                    now=self.now,
                ),
                "remove",
            )
            self.assertTrue(
                finalize_role_remove(self.conn, member_id=mid, role_id="3002", now=self.now)
            )
            mr_pre = get_member_role(self.conn, mid, "3002")
            assert mr_pre is not None
            self.assertEqual(mr_pre.ownership, "module")
            self.assertFalse(mr_pre.confirmed)
            self.assertIsNone(mr_pre.pending_action)

        # Branch 1 (existing source on b_fresh): live add with role held confirms the row.
        res_existing = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=b_fresh.id,
            member_id="8201",
            kind_bit=KIND_BURST,
            member_has_role=True,
            member_joined_at="2026-02-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(res_existing["action"], "confirmed")
        self.assertFalse(res_existing["needs_grant"])
        mr_existing = get_member_role(self.conn, "8201", "3002")
        assert mr_existing is not None
        self.assertEqual(mr_existing.ownership, "module")
        self.assertTrue(mr_existing.confirmed)
        self.assertIsNone(mr_existing.pending_action)
        self.assertEqual(mr_existing.joined_at, "2026-02-01T00:00:00+00:00")

        # Branch 2 (new source on b_other sharing role 3002): live add with role held confirms the row.
        res_new = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=b_other.id,
            member_id="8202",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-03-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(res_new["action"], "confirmed")
        self.assertFalse(res_new["needs_grant"])
        self.assertEqual(count_sources_for_member_role(self.conn, "8202", "3002"), 2)
        mr_new = get_member_role(self.conn, "8202", "3002")
        assert mr_new is not None
        self.assertEqual(mr_new.ownership, "module")
        self.assertTrue(mr_new.confirmed)
        self.assertIsNone(mr_new.pending_action)
        self.assertEqual(mr_new.joined_at, "2026-03-01T00:00:00+00:00")

        # Guard: when pending_action is still 'add', neither branch prematurely confirms.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=b_fresh.id,
            member_id="8203",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        res_pending_existing = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=b_fresh.id,
            member_id="8203",
            kind_bit=KIND_BURST,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(res_pending_existing["action"], "updated_kinds")
        mr_pending = get_member_role(self.conn, "8203", "3002")
        assert mr_pending is not None
        self.assertFalse(mr_pending.confirmed)
        self.assertEqual(mr_pending.pending_action, "add")

        res_pending_new = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=b_other.id,
            member_id="8203",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(res_pending_new["action"], "recorded")
        mr_pending2 = get_member_role(self.conn, "8203", "3002")
        assert mr_pending2 is not None
        self.assertFalse(mr_pending2.confirmed)
        self.assertEqual(mr_pending2.pending_action, "add")

    def test_preexisting_role_opt_out_and_cancel_vs_provisional_add(self) -> None:
        board, _ = create_board(
            self.conn,
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            title="Board",
            description="Desc",
            bindings=[BindingInput(position=0, emoji_input="👍", role_id="3001")],
            create_key="preexisting_optout_001",
            actor="admin",
            now=self.now,
        )
        assert board.staged_edit is not None
        record_confirmed_post_message(self.conn, board.id, message_id="9103", now=self.now)
        promote_board_bindings(
            self.conn, board.id, 1, staged_bindings=board.staged_edit.bindings, now=self.now
        )
        binding = list_bindings(self.conn, board.id)[0]

        # Preexisting holder 8301 reacts then removes last source -> removal queued, ownership stays preexisting.
        add_pre = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8301",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(add_pre["action"], "recorded_preexisting")
        self.assertFalse(add_pre["needs_grant"])

        # Preexisting holder 8302 keeps reaction present -> remains unaffected.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8302",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )

        rem_pre = record_reaction_remove(
            self.conn,
            binding_id=binding.id,
            member_id="8301",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertEqual(rem_pre["action"], "remove")
        self.assertTrue(rem_pre["needs_remove"])
        self.assertEqual(rem_pre["role_id"], "3001")
        self.assertEqual(count_sources_for_member_role(self.conn, "8301", "3001"), 0)
        mr_pre = get_member_role(self.conn, "8301", "3001")
        assert mr_pre is not None
        self.assertEqual(mr_pre.ownership, "preexisting")
        self.assertTrue(mr_pre.confirmed)
        self.assertEqual(mr_pre.pending_action, "remove")

        # Preexisting holder 8302 still holding their reaction is unaffected.
        mr_keep = get_member_role(self.conn, "8302", "3001")
        assert mr_keep is not None
        self.assertEqual(mr_keep.ownership, "preexisting")
        self.assertTrue(mr_keep.confirmed)
        self.assertIsNone(mr_keep.pending_action)
        self.assertEqual(count_sources_for_member_role(self.conn, "8302", "3001"), 1)

        # Member 8303 with no source at all is unaffected.
        rem_none = record_reaction_remove(
            self.conn,
            binding_id=binding.id,
            member_id="8303",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertEqual(rem_none["action"], "noop")
        self.assertFalse(rem_none["needs_remove"])
        self.assertIsNone(rem_none["role_id"])
        self.assertIsNone(get_member_role(self.conn, "8303", "3001"))

        # Re-adding the reaction while preexisting removal is pending cancels the removal when role is still held.
        readd_pre = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8301",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(readd_pre["action"], "cancelled_remove")
        self.assertFalse(readd_pre["needs_grant"])
        mr_cancelled = get_member_role(self.conn, "8301", "3001")
        assert mr_cancelled is not None
        self.assertEqual(mr_cancelled.ownership, "preexisting")
        self.assertTrue(mr_cancelled.confirmed)
        self.assertIsNone(mr_cancelled.pending_action)
        self.assertEqual(count_sources_for_member_role(self.conn, "8301", "3001"), 1)

        # Preexisting holder 8305 un-reacts, then re-adds with member_has_role=False while removal is pending ->
        # queues a module-owned grant instead of cancelling removal.
        record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8305",
            kind_bit=KIND_NORMAL,
            member_has_role=True,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        rem_pre_lost = record_reaction_remove(
            self.conn,
            binding_id=binding.id,
            member_id="8305",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertEqual(rem_pre_lost["action"], "remove")
        self.assertTrue(rem_pre_lost["needs_remove"])

        readd_pre_lost = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8305",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-02T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertEqual(readd_pre_lost["action"], "grant")
        self.assertTrue(readd_pre_lost["needs_grant"])
        mr_regrant = get_member_role(self.conn, "8305", "3001")
        assert mr_regrant is not None
        self.assertEqual(mr_regrant.ownership, "module")
        self.assertEqual(mr_regrant.pending_action, "add")
        self.assertEqual(mr_regrant.pending_joined_at, "2026-01-02T00:00:00+00:00")
        self.assertEqual(count_sources_for_member_role(self.conn, "8305", "3001"), 1)

        # Unconfirmed provisional first grant (confirmed=0, pending_action='add') still cancels and deletes row.
        add_prov = record_reaction_add(
            self.conn,
            guild_id=self.guild_id,
            binding_id=binding.id,
            member_id="8304",
            kind_bit=KIND_NORMAL,
            member_has_role=False,
            member_joined_at="2026-01-01T00:00:00+00:00",
            board_eligible_for_new=True,
            now=self.now,
        )
        self.assertTrue(add_prov["needs_grant"])
        mr_prov = get_member_role(self.conn, "8304", "3001")
        assert mr_prov is not None
        self.assertEqual(mr_prov.ownership, "module")
        self.assertFalse(mr_prov.confirmed)
        self.assertEqual(mr_prov.pending_action, "add")

        rem_prov = record_reaction_remove(
            self.conn,
            binding_id=binding.id,
            member_id="8304",
            kind_bit=KIND_NORMAL,
            now=self.now,
        )
        self.assertEqual(rem_prov["action"], "source_retired")
        self.assertFalse(rem_prov["needs_remove"])
        self.assertIsNone(get_member_role(self.conn, "8304", "3001"))
        self.assertEqual(count_sources_for_member_role(self.conn, "8304", "3001"), 0)


if __name__ == "__main__":
    unittest.main()
