"""Tests for aibot.bot.reconcile using a fake bot and in-memory SQLite with real migrations."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
import sqlite3
import unittest

from aibot.bot.reconcile import (
    LOAD_FAILURE_REASON,
    SYNC_FAILURE_REASON,
    UNLOAD_FAILURE_REASON,
    ReconcileResult,
    default_capabilities,
    reconcile_loop,
    reconcile_once,
)
from aibot.core.config import Config
from aibot.core.migrate import migrate
from aibot.core.registry import (
    MANIFESTS,
    Capabilities,
    FeatureManifest,
    list_features,
    seed_features,
    set_desired,
)


class _FakeTree:
    def __init__(self, bot: _FakeBot) -> None:
        self._bot = bot
        self.sync_calls: list[int | None] = []
        self.sync_error: Exception | None = None
        self.on_sync_hook: Callable[[int | None], None] | None = None

    async def sync(self, *, guild: object | None = None) -> list[str]:
        guild_id = getattr(guild, "id", None) if guild is not None else None
        self.sync_calls.append(guild_id)
        if self.on_sync_hook is not None:
            self.on_sync_hook(guild_id)
        if self.sync_error is not None:
            raise self.sync_error
        return sorted(self._bot.loaded_extensions)

    def get_commands(self, *, guild: object | None = None) -> list[str]:
        _ = guild
        return sorted(self._bot.loaded_extensions)


class _FakeBot:
    def __init__(self, guild_id: int = 777) -> None:
        self.config = Config(
            env="test",
            db_path=Path(":memory:"),
            guild_id=guild_id,
            discord_token=None,
            log_level="INFO",
        )
        self.loaded_extensions: set[str] = set()
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.fail_on_load: dict[str, Exception] = {}
        self.fail_on_unload: dict[str, Exception] = {}
        self.on_load_hook: Callable[[str], None] | None = None
        self.tree = _FakeTree(self)

    async def load_extension(self, name: str) -> None:
        self.load_calls.append(name)
        if self.on_load_hook is not None:
            self.on_load_hook(name)
        exc = self.fail_on_load.get(name)
        if exc is not None:
            raise exc
        self.loaded_extensions.add(name)

    async def unload_extension(self, name: str) -> None:
        self.unload_calls.append(name)
        exc = self.fail_on_unload.get(name)
        if exc is not None:
            raise exc
        self.loaded_extensions.discard(name)


def _open_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


class TestReconcile(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.conn = _open_memory_db()
        self.bot = _FakeBot(guild_id=777)
        self.manifests = (
            FeatureManifest(
                key="alpha",
                name="Alpha",
                description="Alpha feature",
                extension="modules.alpha.cog",
                commands=("alpha",),
                default_enabled=True,
            ),
            FeatureManifest(
                key="beta",
                name="Beta",
                description="Beta feature",
                extension="modules.beta.cog",
                commands=("beta",),
                default_enabled=False,
            ),
        )
        self.caps = Capabilities(
            has_llm=False,
            intents=frozenset({"guilds"}),
            available_extensions=frozenset({"modules.alpha.cog", "modules.beta.cog"}),
        )
        seed_features(self.conn, self.manifests)

    def tearDown(self) -> None:
        self.conn.close()

    def _state(self, key: str):
        return {s.key: s for s in list_features(self.conn)}[key]

    async def test_enable_loads_syncs_records_command_count_and_marks_applied(self) -> None:
        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777])

        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "applied")
        self.assertEqual(alpha.applied_revision, 0)
        self.assertIsNone(alpha.reason)

        status_row = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
        self.assertIsNotNone(status_row)
        self.assertEqual(status_row["command_count"], 1)
        self.assertEqual(status_row["guild_id"], "777")
        self.assertIsNotNone(status_row["last_reconcile_at"])
        self.assertNotIn(None, self.bot.tree.sync_calls)

    async def test_disable_unloads_syncs_and_marks_disabled(self) -> None:
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        rev = set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)
        self.assertEqual(rev, 1)

        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self.bot.unload_calls, ["modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777, 777])
        self.assertNotIn("modules.alpha.cog", self.bot.loaded_extensions)

        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "disabled")
        self.assertEqual(alpha.applied_revision, 1)
        status_row = self.conn.execute("SELECT command_count FROM bot_status WHERE id = 1").fetchone()
        self.assertEqual(status_row["command_count"], 0)

    async def test_validation_failure_marks_failed_and_does_not_load(self) -> None:
        llm_manifests = (
            FeatureManifest(
                key="chat",
                name="Chat",
                description="LLM chat",
                extension="modules.chat.cog",
                commands=("chat",),
                requires_llm=True,
                default_enabled=True,
            ),
        )
        conn = _open_memory_db()
        try:
            seed_features(conn, llm_manifests)
            caps = Capabilities(
                has_llm=False,
                intents=frozenset({"guilds"}),
                available_extensions=frozenset({"modules.chat.cog"}),
            )
            result = await reconcile_once(self.bot, conn, llm_manifests, caps)

            self.assertEqual(result.applied, ())
            self.assertEqual(len(result.failed), 1)
            self.assertEqual(result.failed[0][0], "chat")
            self.assertIn("LLM", result.failed[0][1])
            self.assertEqual(self.bot.load_calls, [])
            self.assertEqual(self.bot.tree.sync_calls, [])

            chat = list_features(conn)[0]
            self.assertEqual(chat.status, "failed")
            self.assertEqual(chat.applied_revision, 0)
            self.assertIn("LLM", chat.reason or "")
        finally:
            conn.close()

    async def test_load_exception_marks_failed_keeps_previous_and_keeps_running(self) -> None:
        # First enable alpha cleanly so there is a previous registration.
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertIn("modules.alpha.cog", self.bot.loaded_extensions)

        # Now request beta, whose load raises.
        set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)
        self.bot.fail_on_load["modules.beta.cog"] = RuntimeError("broken cog")

        with self.assertLogs("aibot.bot.reconcile", level="ERROR") as cm:
            result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result.applied, ())
        self.assertEqual(result.failed, (("beta", LOAD_FAILURE_REASON),))
        self.assertIn("modules.alpha.cog", self.bot.loaded_extensions)
        self.assertNotIn("modules.beta.cog", self.bot.loaded_extensions)

        beta = self._state("beta")
        self.assertEqual(beta.status, "failed")
        self.assertEqual(beta.applied_revision, 0)
        self.assertEqual(beta.reason, LOAD_FAILURE_REASON)
        self.assertNotIn("RuntimeError", beta.reason or "")
        self.assertNotIn("broken cog", beta.reason or "")
        self.assertTrue(
            any(getattr(rec, "error", "") == "RuntimeError: broken cog" for rec in cm.records)
        )

    async def test_unload_exception_stores_fixed_reason_and_logs_exception(self) -> None:
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)
        self.bot.fail_on_unload["modules.alpha.cog"] = ValueError("secret unload failure")

        with self.assertLogs("aibot.bot.reconcile", level="ERROR") as cm:
            result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result.applied, ())
        self.assertEqual(result.failed, (("alpha", UNLOAD_FAILURE_REASON),))
        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "failed")
        self.assertEqual(alpha.reason, UNLOAD_FAILURE_REASON)
        self.assertNotIn("ValueError", alpha.reason or "")
        self.assertNotIn("secret unload failure", alpha.reason or "")
        self.assertTrue(
            any(
                getattr(rec, "error", "") == "ValueError: secret unload failure"
                for rec in cm.records
            )
        )

    async def test_stale_revision_is_skipped(self) -> None:
        # First apply alpha at rev 0. Second pass should do nothing.
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog"])

        noop = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(noop, ReconcileResult(applied=(), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777])

        # Supersede beta's revision in-flight while load_extension is running.
        rev1 = set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)
        self.assertEqual(rev1, 1)

        def _supersede(ext: str) -> None:
            if ext == "modules.beta.cog":
                set_desired(self.conn, "beta", False, actor="admin", manifests=self.manifests)

        self.bot.on_load_hook = _supersede
        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        # Revision 1 was stale by the time mark_applied ran, so it must not overwrite rev 2.
        self.assertEqual(result.applied, ())
        beta = self._state("beta")
        self.assertEqual(beta.revision, 2)
        self.assertFalse(beta.desired)
        self.assertEqual(beta.status, "pending")
        self.assertEqual(beta.applied_revision, 0)

        # Next pass reconciles rev 2 (unloads beta and marks disabled).
        self.bot.on_load_hook = None
        result2 = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(result2, ReconcileResult(applied=("beta",), failed=()))
        beta2 = self._state("beta")
        self.assertEqual(beta2.status, "disabled")
        self.assertEqual(beta2.applied_revision, 2)

    async def test_exponential_backoff_and_newer_revision_resets_backoff(self) -> None:
        now = 100.0
        clock = lambda: now

        self.bot.fail_on_load["modules.alpha.cog"] = RuntimeError("flaky")

        # Expected backoff sequence: 1, 2, 4, 8, 16, 30, 30
        expected_delays = [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
        for idx, delay in enumerate(expected_delays, start=1):
            r = await reconcile_once(
                self.bot, self.conn, self.manifests, self.caps, monotonic=clock
            )
            self.assertEqual(len(r.failed), 1)
            self.assertEqual(len(self.bot.load_calls), idx)

            # Just before backoff expires: skipped.
            now += delay - 0.1
            skipped = await reconcile_once(
                self.bot, self.conn, self.manifests, self.caps, monotonic=clock
            )
            self.assertEqual(skipped, ReconcileResult(applied=(), failed=()))
            self.assertEqual(len(self.bot.load_calls), idx)

            # Once backoff expires: eligible again.
            now += 0.1

        # Trigger one more failure so backoff is active for 30s at revision 0.
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps, monotonic=clock)
        calls_before_bump = len(self.bot.load_calls)

        # Bump to a newer revision (disable -> re-enable -> revision 2) while backoff has 30s left.
        set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)
        set_desired(self.conn, "alpha", True, actor="admin", manifests=self.manifests)
        del self.bot.fail_on_load["modules.alpha.cog"]

        # Without advancing clock, newer revision resets backoff and loads immediately.
        recovered = await reconcile_once(
            self.bot, self.conn, self.manifests, self.caps, monotonic=clock
        )
        self.assertEqual(recovered, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(len(self.bot.load_calls), calls_before_bump + 1)
        self.assertEqual(self._state("alpha").status, "applied")
        self.assertEqual(self._state("alpha").applied_revision, 2)

    async def test_one_sync_per_change_set(self) -> None:
        set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)

        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result, ReconcileResult(applied=("alpha", "beta"), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog", "modules.beta.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777])

        status_row = self.conn.execute("SELECT command_count FROM bot_status WHERE id = 1").fetchone()
        self.assertEqual(status_row["command_count"], 2)

    async def test_startup_reconciles_pending_rows_in_revision_order(self) -> None:
        # Make alpha revision 2 and beta revision 1 so beta must run before alpha.
        set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)  # rev 1
        set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)  # rev 1
        set_desired(self.conn, "alpha", True, actor="admin", manifests=self.manifests)  # rev 2

        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result, ReconcileResult(applied=("beta", "alpha"), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.beta.cog", "modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777])

    async def test_reconcile_loop_stops_cleanly_on_stop_event(self) -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(
            reconcile_loop(
                self.bot,
                self.conn,
                self.manifests,
                self.caps,
                interval=60.0,
                stop=stop,
            )
        )
        await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(self._state("alpha").status, "applied")

    async def test_reconcile_loop_propagates_cancellation(self) -> None:
        task = asyncio.create_task(
            reconcile_loop(
                self.bot,
                self.conn,
                self.manifests,
                self.caps,
                interval=60.0,
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    def test_default_capabilities_detects_deadlock_extension(self) -> None:
        caps = default_capabilities(self.bot.config, MANIFESTS)
        self.assertFalse(caps.has_llm)
        self.assertEqual(
            caps.intents,
            frozenset(
                {
                    "guilds",
                    "guild_messages",
                    "guild_reactions",
                    "emojis_and_stickers",
                    "message_content",
                }
            ),
        )
        self.assertIn("modules.deadlock.cog", caps.available_extensions)
        self.assertIn("modules.reaction_roles.cog", caps.available_extensions)
        self.assertIn("modules.chat.cog", caps.available_extensions)

        degraded = default_capabilities(
            self.bot.config,
            MANIFESTS,
            intents=frozenset({"guilds", "guild_messages", "guild_reactions", "emojis_and_stickers"}),
        )
        self.assertNotIn("message_content", degraded.intents)
        self.assertIn("guild_reactions", degraded.intents)
        self.assertIn("modules.chat.cog", degraded.available_extensions)

    async def test_listener_only_extension_skips_command_sync_while_command_module_syncs(self) -> None:
        listener_manifest = FeatureManifest(
            key="reaction_roles",
            name="Reaction roles",
            description="Listener only",
            extension="modules.reaction_roles.cog",
            commands=(),
            requires_intents=("guild_reactions", "guild_messages"),
            default_enabled=False,
        )
        cmd_manifest = FeatureManifest(
            key="deadlock",
            name="Deadlock",
            description="Command bearing",
            extension="modules.deadlock.cog",
            commands=("dl",),
            default_enabled=False,
        )
        manifests = (cmd_manifest, listener_manifest)
        conn = _open_memory_db()
        self.addCleanup(conn.close)
        seed_features(conn, manifests)
        caps = Capabilities(
            has_llm=False,
            intents=frozenset({"guilds", "guild_messages", "guild_reactions", "emojis_and_stickers"}),
            available_extensions=frozenset({"modules.reaction_roles.cog", "modules.deadlock.cog"}),
        )
        bot = _FakeBot(guild_id=777)

        # Enable listener-only module: loads extension without guild command sync.
        set_desired(conn, "reaction_roles", True, actor="panel", manifests=manifests)
        res_enable = await reconcile_once(bot, conn, manifests, caps)
        self.assertEqual(res_enable, ReconcileResult(applied=("reaction_roles",), failed=()))
        self.assertEqual(bot.load_calls, ["modules.reaction_roles.cog"])
        self.assertEqual(bot.tree.sync_calls, [])

        # Disable listener-only module: unloads extension without guild command sync.
        set_desired(conn, "reaction_roles", False, actor="panel", manifests=manifests)
        res_disable = await reconcile_once(bot, conn, manifests, caps)
        self.assertEqual(res_disable, ReconcileResult(applied=("reaction_roles",), failed=()))
        self.assertEqual(bot.unload_calls, ["modules.reaction_roles.cog"])
        self.assertEqual(bot.tree.sync_calls, [])

        # Enable command-bearing module: loads extension AND syncs guild commands.
        set_desired(conn, "deadlock", True, actor="panel", manifests=manifests)
        res_dl = await reconcile_once(bot, conn, manifests, caps)
        self.assertEqual(res_dl, ReconcileResult(applied=("deadlock",), failed=()))
        self.assertEqual(bot.tree.sync_calls, [777])

    async def test_restart_loads_applied_extension_and_syncs_once(self) -> None:
        # First process reconciles alpha so DB holds status='applied' and applied_revision == revision.
        first = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(first, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self._state("alpha").status, "applied")

        # Simulate process restart: brand-new bot with nothing loaded.
        fresh_bot = _FakeBot(guild_id=777)
        self.assertEqual(fresh_bot.loaded_extensions, set())

        restarted = await reconcile_once(fresh_bot, self.conn, self.manifests, self.caps)

        self.assertEqual(restarted, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(fresh_bot.load_calls, ["modules.alpha.cog"])
        self.assertIn("modules.alpha.cog", fresh_bot.loaded_extensions)
        self.assertEqual(fresh_bot.tree.sync_calls, [777])
        self.assertNotIn(None, fresh_bot.tree.sync_calls)

        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "applied")
        self.assertEqual(alpha.applied_revision, 0)

        # Subsequent pass after restart is a no-op.
        settled = await reconcile_once(fresh_bot, self.conn, self.manifests, self.caps)
        self.assertEqual(settled, ReconcileResult(applied=(), failed=()))
        self.assertEqual(fresh_bot.load_calls, ["modules.alpha.cog"])
        self.assertEqual(fresh_bot.tree.sync_calls, [777])

    async def test_failed_sync_is_retried_on_enable_when_extension_already_loaded(self) -> None:
        now = 100.0
        clock = lambda: now

        self.bot.tree.sync_error = RuntimeError("discord 500")
        with self.assertLogs("aibot.bot.reconcile", level="ERROR") as cm:
            first = await reconcile_once(
                self.bot, self.conn, self.manifests, self.caps, monotonic=clock
            )

        self.assertEqual(first.applied, ())
        self.assertEqual(first.failed, (("alpha", SYNC_FAILURE_REASON),))
        self.assertIn("modules.alpha.cog", self.bot.loaded_extensions)
        self.assertEqual(self.bot.tree.sync_calls, [777])
        self.assertEqual(self._state("alpha").status, "failed")
        self.assertEqual(self._state("alpha").reason, SYNC_FAILURE_REASON)
        self.assertNotIn("RuntimeError", self._state("alpha").reason or "")
        self.assertNotIn("discord 500", self._state("alpha").reason or "")
        self.assertTrue(
            any(getattr(rec, "error", "") == "RuntimeError: discord 500" for rec in cm.records)
        )

        # Advance past 1s backoff and clear sync failure: retry must sync even though loaded.
        now += 2.0
        self.bot.tree.sync_error = None
        second = await reconcile_once(
            self.bot, self.conn, self.manifests, self.caps, monotonic=clock
        )

        self.assertEqual(second, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777, 777])
        self.assertNotIn(None, self.bot.tree.sync_calls)
        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "applied")
        self.assertIsNone(alpha.reason)

    async def test_failure_at_revision_2_keeps_applied_revision_1(self) -> None:
        # Enable beta (rev 1) and apply cleanly.
        rev1 = set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)
        self.assertEqual(rev1, 1)
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(self._state("beta").applied_revision, 1)
        self.assertEqual(self._state("beta").status, "applied")

        # Disable beta (rev 2) and fail during tree sync.
        rev2 = set_desired(self.conn, "beta", False, actor="admin", manifests=self.manifests)
        self.assertEqual(rev2, 2)
        self.bot.tree.sync_error = RuntimeError("sync boom")

        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result.failed, (("beta", SYNC_FAILURE_REASON),))
        beta = self._state("beta")
        self.assertEqual(beta.revision, 2)
        self.assertEqual(beta.status, "failed")
        self.assertEqual(beta.applied_revision, 1)
        self.assertEqual(beta.reason, SYNC_FAILURE_REASON)
        self.assertNotIn("sync boom", beta.reason or "")

    async def test_sync_failure_only_marks_sync_dependent_rows_failed(self) -> None:
        mixed_manifests = (
            FeatureManifest(
                key="alpha",
                name="Alpha",
                description="Extension feature",
                extension="modules.alpha.cog",
                commands=("alpha",),
                default_enabled=True,
            ),
            FeatureManifest(
                key="meta",
                name="Meta",
                description="Extensionless feature",
                extension=None,
                commands=(),
                default_enabled=True,
            ),
            FeatureManifest(
                key="preloaded",
                name="Preloaded",
                description="Already-loaded extension no-op",
                extension="modules.preloaded.cog",
                commands=("preloaded",),
                default_enabled=True,
            ),
        )
        conn = _open_memory_db()
        try:
            seed_features(conn, mixed_manifests)
            bot = _FakeBot(guild_id=777)
            bot.loaded_extensions.add("modules.preloaded.cog")
            bot.tree.sync_error = RuntimeError("rate limited")
            observed_during_sync: dict[str, str] = {}

            def _capture_before_sync(_guild_id: int | None) -> None:
                for state in list_features(conn):
                    observed_during_sync[state.key] = state.status

            bot.tree.on_sync_hook = _capture_before_sync
            caps = Capabilities(
                has_llm=False,
                intents=frozenset({"guilds"}),
                available_extensions=frozenset(
                    {"modules.alpha.cog", "modules.preloaded.cog"}
                ),
            )

            result = await reconcile_once(bot, conn, mixed_manifests, caps)

            self.assertEqual(observed_during_sync["meta"], "applied")
            self.assertEqual(observed_during_sync["alpha"], "pending")
            self.assertEqual(observed_during_sync["preloaded"], "pending")
            self.assertEqual(result.applied, ("meta",))
            self.assertEqual(
                result.failed,
                (
                    ("alpha", SYNC_FAILURE_REASON),
                    ("preloaded", SYNC_FAILURE_REASON),
                ),
            )
            self.assertEqual(bot.load_calls, ["modules.alpha.cog"])
            self.assertEqual(bot.tree.sync_calls, [777])
            self.assertNotIn(None, bot.tree.sync_calls)

            states = {s.key: s for s in list_features(conn)}
            self.assertEqual(states["meta"].status, "applied")
            self.assertEqual(states["meta"].applied_revision, 0)
            self.assertIsNone(states["meta"].reason)
            self.assertEqual(states["preloaded"].status, "failed")
            self.assertEqual(states["preloaded"].reason, SYNC_FAILURE_REASON)
            self.assertEqual(states["alpha"].status, "failed")
            self.assertEqual(states["alpha"].reason, SYNC_FAILURE_REASON)
        finally:
            conn.close()

    async def test_toggle_off_and_on_after_sync_failure_syncs_before_marking_applied(self) -> None:
        self.bot.tree.sync_error = RuntimeError("discord 500")
        first = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(first.applied, ())
        self.assertEqual(first.failed, (("alpha", SYNC_FAILURE_REASON),))
        self.assertIn("modules.alpha.cog", self.bot.loaded_extensions)
        self.assertEqual(self._state("alpha").status, "failed")
        self.assertEqual(self.bot.tree.sync_calls, [777])

        # Admin toggles off then on without an intervening reconcile pass.
        rev_off = set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)
        rev_on = set_desired(self.conn, "alpha", True, actor="admin", manifests=self.manifests)
        self.assertEqual(rev_off, 1)
        self.assertEqual(rev_on, 2)
        self.assertEqual(self._state("alpha").status, "pending")

        # Next pass must sync even though the extension is already loaded, and only mark
        # applied after the sync succeeds.
        status_during_sync: list[str] = []
        self.bot.tree.on_sync_hook = lambda _gid: status_during_sync.append(
            self._state("alpha").status
        )
        self.bot.tree.sync_error = None

        second = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(status_during_sync, ["pending"])
        self.assertEqual(second, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self.bot.load_calls, ["modules.alpha.cog"])
        self.assertEqual(self.bot.tree.sync_calls, [777, 777])
        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "applied")
        self.assertEqual(alpha.applied_revision, 2)
        self.assertIsNone(alpha.reason)

        # Already-applied row must not trigger repeated syncs on subsequent passes.
        settled = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(settled, ReconcileResult(applied=(), failed=()))
        self.assertEqual(self.bot.tree.sync_calls, [777, 777])

    async def test_bot_extensions_prevents_reload_when_local_set_empty(self) -> None:
        self.assertEqual(self.bot.loaded_extensions, set())
        self.bot.extensions = {"modules.alpha.cog": object()}  # type: ignore[attr-defined]

        result = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(result, ReconcileResult(applied=("alpha",), failed=()))
        self.assertEqual(self.bot.load_calls, [])
        self.assertEqual(self.bot.tree.sync_calls, [777])
        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "applied")
        self.assertEqual(alpha.applied_revision, 0)
        self.assertIsNone(alpha.reason)

        settled = await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        self.assertEqual(settled, ReconcileResult(applied=(), failed=()))
        self.assertEqual(self.bot.load_calls, [])
        self.assertEqual(self.bot.tree.sync_calls, [777])

    async def test_reconcile_preserves_heartbeat_columns(self) -> None:
        self.conn.execute(
            "INSERT INTO bot_status "
            "(id, started_at, last_beat_at, guild_id, command_count, version, gateway_connected, last_reconcile_at) "
            "VALUES (1, '2026-12-06T00:00:00+00:00', '2026-12-06T00:05:00+00:00', '777', 0, '2.0.0', 1, NULL)"
        )

        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        row = self.conn.execute("SELECT * FROM bot_status WHERE id = 1").fetchone()
        self.assertEqual(row["command_count"], 1)
        self.assertIsNotNone(row["last_reconcile_at"])
        self.assertEqual(row["last_beat_at"], "2026-12-06T00:05:00+00:00")
        self.assertEqual(row["gateway_connected"], 1)

    async def test_cancellation_during_load_extension_propagates_cleanly(self) -> None:
        started = asyncio.Event()
        never = asyncio.Event()

        async def _blocking_load(name: str) -> None:
            self.bot.load_calls.append(name)
            started.set()
            await never.wait()

        self.bot.load_extension = _blocking_load  # type: ignore[method-assign]

        task = asyncio.create_task(
            reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        alpha = self._state("alpha")
        self.assertEqual(alpha.status, "pending")
        self.assertIsNone(alpha.reason)
        self.assertEqual(self.bot.tree.sync_calls, [])

    async def test_reconcile_never_syncs_global_tree(self) -> None:
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        set_desired(self.conn, "beta", True, actor="admin", manifests=self.manifests)
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)
        set_desired(self.conn, "alpha", False, actor="admin", manifests=self.manifests)
        await reconcile_once(self.bot, self.conn, self.manifests, self.caps)

        self.assertEqual(self.bot.tree.sync_calls, [777, 777, 777])
        self.assertNotIn(None, self.bot.tree.sync_calls)


if __name__ == "__main__":
    unittest.main()
