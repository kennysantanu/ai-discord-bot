"""Stdlib-only tests for aibot.panel.auth (hashing, sessions, CSRF, throttling)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from aibot.core.db import DatabaseError, connect, transaction
from aibot.core.migrate import migrate
from aibot.panel.auth import (
    DEFAULT_LOGIN_USERNAME,
    LOGIN_FAILURE_RETENTION,
    LOGIN_USERNAME_CONFIG_KEY,
    LOGIN_WINDOW,
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    PANEL_ACTOR,
    PROD_SESSION_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SESSION_IDLE_TTL,
    SESSION_SECRET_CONFIG_KEY,
    SESSION_SECRET_RETRY_ATTEMPTS,
    SESSION_SECRET_RETRY_DELAY_SECONDS,
    SESSION_TOUCH_INTERVAL,
    SESSION_TTL,
    SETTINGS_PASSWORD_ACCOUNT,
    SETTINGS_PASSWORD_MAX_FAILURES,
    SETUP_COOKIE_NAME,
    LoginUsernameError,
    PasswordPolicyError,
    clear_login_failures,
    count_recent_failures,
    create_credential,
    create_session,
    csrf_token,
    delete_credential,
    get_login_username,
    hash_password,
    hash_session_token,
    list_sessions,
    load_or_create_session_secret,
    login_failure_delay,
    needs_setup,
    normalize_login_username,
    prune_expired_sessions,
    prune_login_failures,
    record_login_failure,
    revoke_all_sessions,
    revoke_all_sessions_audited,
    revoke_session,
    revoke_session_by_id,
    session_cookie_name,
    session_ref_id,
    set_credential,
    set_login_username,
    setup_cookie_name,
    setup_csrf_token,
    validate_password_policy,
    validate_session,
    verify_credential,
    verify_csrf,
    verify_password,
    verify_setup_csrf,
)


class TestPasswordHashing(unittest.TestCase):
    def test_hash_verify_round_trip_and_wrong_password(self) -> None:
        encoded = hash_password("correct-horse-battery-staple", n=1024, r=8, p=1)
        self.assertNotIn("$", encoded)
        parts = encoded.split(":")
        self.assertEqual(len(parts), 6)
        self.assertEqual(parts[0], "scrypt")
        self.assertEqual(parts[1:4], ["1024", "8", "1"])

        self.assertTrue(verify_password("correct-horse-battery-staple", encoded))
        self.assertFalse(verify_password("wrong-password", encoded))
        self.assertFalse(verify_password("", encoded))

    def test_malformed_hashes_return_false(self) -> None:
        bad_hashes = [
            "",
            "plain-text",
            "scrypt",
            "scrypt:",
            "scrypt:1024",
            "scrypt$1024$8$1$YQ==$Yg==",  # legacy $ format rejected
            "pbkdf2:1024:8:1:aa:bb",
            "scrypt:1024:8:1:onlyfive",
            "scrypt:1024:8:1:YQ==:Yg==:extra",
            "scrypt:notint:8:1:YQ==:Yg==",
            "scrypt:3:8:1:YQ==:Yg==",  # n not power of 2
            "scrypt:1024:0:1:YQ==:Yg==",
            "scrypt:1024:8:0:YQ==:Yg==",
            "scrypt:1024:8:1:not-valid-b64!:Yg==",
            "scrypt:1024:8:1::Yg==",
            "scrypt:1024:8:1:YQ==:",
            "scrypt:1073741824:8:1:YQ==:Yg==",  # exceeds maxmem
        ]
        for bad in bad_hashes:
            with self.subTest(bad=bad):
                self.assertFalse(verify_password("anything", bad))

    def test_scrypt_parameter_bounds(self) -> None:
        # p = 2**64 must return False without raising OverflowError/TypeError.
        self.assertFalse(
            verify_password("anything", f"scrypt:1024:8:{2**64}:YQ==:Yg==")
        )
        # p = 0 and p > 64 must return False.
        self.assertFalse(verify_password("anything", "scrypt:1024:8:0:YQ==:Yg=="))
        self.assertFalse(verify_password("anything", "scrypt:1024:8:65:YQ==:Yg=="))
        # p * r > 1 << 20 with 1 <= p <= 64 and 128 * n * r <= SCRYPT_MAXMEM must return False.
        self.assertFalse(
            verify_password("anything", "scrypt:2:32768:33:YQ==:Yg==")
        )

        # Even if hashlib.scrypt raises OverflowError or TypeError, verify_password returns False.
        encoded = hash_password("valid-secret", n=1024, r=8, p=1)
        for exc in (OverflowError("too large"), TypeError("bad arg")):
            with self.subTest(exc=type(exc).__name__):
                with mock.patch("aibot.panel.auth.hashlib.scrypt", side_effect=exc):
                    self.assertFalse(verify_password("valid-secret", encoded))

        # Valid hash still verifies.
        self.assertTrue(verify_password("valid-secret", encoded))

        # hash_password enforces the same parameter bounds.
        with self.assertRaises(ValueError):
            hash_password("valid-secret", n=1024, r=8, p=65)
        with self.assertRaises(ValueError):
            hash_password("valid-secret", n=2, r=32768, p=33)


class TestSessionsCsrfAndThrottling(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmpdir.name) / "auth.db")
        migrate(self.conn)
        self.secret = "test-session-secret-0123456789abcdef"
        self.t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_session_storage_hashing_expiry_rotation_and_revocation(self) -> None:
        token1 = create_session(self.conn, self.secret, now=self.t0)
        self.assertEqual(len(bytes.fromhex(token1)), 32)

        # DB stores only HMAC-SHA256 hash, never raw token.
        row = self.conn.execute("SELECT * FROM admin_sessions").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["token_hash"], hash_session_token(self.secret, token1))
        self.assertNotEqual(row["token_hash"], token1)

        self.assertTrue(validate_session(self.conn, self.secret, token1, now=self.t0 + timedelta(hours=1)))
        self.assertFalse(validate_session(self.conn, "other-secret", token1, now=self.t0 + timedelta(hours=1)))

        # Rotate on login removes old session and issues a new token.
        token2 = create_session(
            self.conn,
            self.secret,
            now=self.t0 + timedelta(hours=2),
            old_token=token1,
        )
        self.assertNotEqual(token1, token2)
        self.assertFalse(validate_session(self.conn, self.secret, token1, now=self.t0 + timedelta(hours=2)))
        self.assertTrue(validate_session(self.conn, self.secret, token2, now=self.t0 + timedelta(hours=2)))

        # Expires at 12 hours.
        expired_at = self.t0 + timedelta(hours=2) + SESSION_TTL + timedelta(seconds=1)
        self.assertFalse(validate_session(self.conn, self.secret, token2, now=expired_at))

        # Prune removes stale rows on next create_session.
        token3 = create_session(self.conn, self.secret, now=self.t0)
        self.assertEqual(prune_expired_sessions(self.conn, now=self.t0 + SESSION_TTL + timedelta(seconds=1)), 1)
        self.assertFalse(validate_session(self.conn, self.secret, token3, now=self.t0 + timedelta(minutes=1)))

        # Revoke deletes immediately.
        token4 = create_session(self.conn, self.secret, now=self.t0)
        self.assertTrue(revoke_session(self.conn, self.secret, token4))
        self.assertFalse(validate_session(self.conn, self.secret, token4, now=self.t0))

    def test_session_touch_throttling_and_idle_vs_absolute_expiry(self) -> None:
        token = create_session(self.conn, self.secret, now=self.t0)
        initial_seen = self.conn.execute(
            "SELECT last_seen_at FROM admin_sessions"
        ).fetchone()["last_seen_at"]

        sql_statements: list[str] = []
        self.conn.set_trace_callback(sql_statements.append)
        try:
            # Repeated checks within 60s (e.g. 10s dashboard refreshes) must not write.
            for secs in (10, 20, 30, 59):
                self.assertTrue(
                    validate_session(
                        self.conn,
                        self.secret,
                        token,
                        now=self.t0 + timedelta(seconds=secs),
                    )
                )
            update_stmts = [s for s in sql_statements if "UPDATE" in s.upper()]
            self.assertEqual(update_stmts, [])
            after_59 = self.conn.execute(
                "SELECT last_seen_at FROM admin_sessions"
            ).fetchone()["last_seen_at"]
            self.assertEqual(after_59, initial_seen)

            # At +60s, last_seen_at updates once.
            self.assertTrue(
                validate_session(
                    self.conn,
                    self.secret,
                    token,
                    now=self.t0 + SESSION_TOUCH_INTERVAL,
                )
            )
            update_stmts = [s for s in sql_statements if "UPDATE" in s.upper()]
            self.assertEqual(len(update_stmts), 1)
            after_60 = self.conn.execute(
                "SELECT last_seen_at FROM admin_sessions"
            ).fetchone()["last_seen_at"]
            self.assertNotEqual(after_60, initial_seen)
        finally:
            self.conn.set_trace_callback(None)

        # Idle timeout: 2 hours without activity expires session even before 12h absolute limit.
        idle_expired_at = self.t0 + SESSION_TOUCH_INTERVAL + SESSION_IDLE_TTL
        self.assertFalse(validate_session(self.conn, self.secret, token, now=idle_expired_at))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
            0,
        )

        # Active session touched every hour still expires at 12h absolute timeout.
        active_token = create_session(self.conn, self.secret, now=self.t0)
        for hour in range(1, 12):
            self.assertTrue(
                validate_session(
                    self.conn,
                    self.secret,
                    active_token,
                    now=self.t0 + timedelta(hours=hour),
                )
            )
        self.assertFalse(
            validate_session(
                self.conn,
                self.secret,
                active_token,
                now=self.t0 + SESSION_TTL,
            )
        )

        # prune_expired_sessions removes idle-expired sessions too.
        create_session(self.conn, self.secret, now=self.t0)
        pruned = prune_expired_sessions(
            self.conn, now=self.t0 + SESSION_IDLE_TTL + timedelta(seconds=1)
        )
        self.assertEqual(pruned, 1)

    def test_validate_session_touch_false_skips_write_and_enforces_expiry(self) -> None:
        token = create_session(self.conn, self.secret, now=self.t0)
        initial_seen = self.conn.execute(
            "SELECT last_seen_at FROM admin_sessions"
        ).fetchone()["last_seen_at"]

        sql_statements: list[str] = []
        self.conn.set_trace_callback(sql_statements.append)
        try:
            # Polls with touch=False past SESSION_TOUCH_INTERVAL must not UPDATE last_seen_at.
            for mins in (2, 30, 60, 119):
                self.assertTrue(
                    validate_session(
                        self.conn,
                        self.secret,
                        token,
                        now=self.t0 + timedelta(minutes=mins),
                        touch=False,
                    )
                )
            update_stmts = [s for s in sql_statements if "UPDATE" in s.upper()]
            self.assertEqual(update_stmts, [])
            seen_after_polls = self.conn.execute(
                "SELECT last_seen_at FROM admin_sessions"
            ).fetchone()["last_seen_at"]
            self.assertEqual(seen_after_polls, initial_seen)
        finally:
            self.conn.set_trace_callback(None)

        # Idle expiry still enforced when touch=False.
        self.assertFalse(
            validate_session(
                self.conn,
                self.secret,
                token,
                now=self.t0 + SESSION_IDLE_TTL,
                touch=False,
            )
        )
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
            0,
        )

        # Touching before idle expiry extends idle deadline; absolute expiry still enforced with touch=False.
        token2 = create_session(self.conn, self.secret, now=self.t0)
        for hour in range(1, 12):
            self.assertTrue(
                validate_session(
                    self.conn,
                    self.secret,
                    token2,
                    now=self.t0 + timedelta(hours=hour),
                    touch=True,
                )
            )
        self.assertTrue(
            validate_session(
                self.conn,
                self.secret,
                token2,
                now=self.t0 + SESSION_TTL - timedelta(seconds=1),
                touch=False,
            )
        )
        self.assertFalse(
            validate_session(
                self.conn,
                self.secret,
                token2,
                now=self.t0 + SESSION_TTL,
                touch=False,
            )
        )

    def test_cookie_name_by_env(self) -> None:
        known_secret = "known-stack-session-secret-0123456789"
        expected_suffix = hashlib.sha256(known_secret.encode("utf-8")).hexdigest()[:16]

        self.assertEqual(
            session_cookie_name("prod", known_secret),
            f"{PROD_SESSION_COOKIE_NAME}_{expected_suffix}",
        )
        self.assertEqual(
            session_cookie_name("prod", known_secret),
            f"__Host-aibot_session_{expected_suffix}",
        )
        self.assertEqual(
            session_cookie_name("dev", known_secret),
            f"{SESSION_COOKIE_NAME}_{expected_suffix}",
        )
        self.assertEqual(
            session_cookie_name("test", known_secret),
            f"aibot_session_{expected_suffix}",
        )
        self.assertEqual(
            setup_cookie_name(known_secret),
            f"{SETUP_COOKIE_NAME}_{expected_suffix}",
        )
        self.assertEqual(
            setup_cookie_name(known_secret),
            f"aibot_setup_{expected_suffix}",
        )

    def test_list_sessions_prunes_orders_marks_current_and_hides_hashes(self) -> None:
        self.assertEqual(SETTINGS_PASSWORD_ACCOUNT, "settings-password")
        self.assertEqual(SETTINGS_PASSWORD_MAX_FAILURES, 5)

        t_expired = self.t0 - timedelta(hours=1)
        expired_tok = create_session(self.conn, self.secret, now=t_expired)
        older_tok = create_session(self.conn, self.secret, now=self.t0)
        newer_tok = create_session(
            self.conn, self.secret, now=self.t0 + timedelta(minutes=10)
        )

        # All 3 rows exist before listing; at t0 + 1h05m, expired_tok is idle-expired (>2h).
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
            3,
        )

        sessions = list_sessions(
            self.conn,
            self.secret,
            older_tok,
            now=self.t0 + timedelta(hours=1, minutes=5),
        )
        self.assertEqual(len(sessions), 2)
        # Expired row was pruned from DB.
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0],
            2,
        )
        # Ordered by created_at descending (newer first).
        self.assertGreater(sessions[0]["created_at"], sessions[1]["created_at"])
        self.assertFalse(sessions[0]["is_current"])
        self.assertTrue(sessions[1]["is_current"])

        # Neither raw tokens nor stored hashes appear in the returned dicts.
        serialized = str(sessions)
        for tok in (expired_tok, older_tok, newer_tok):
            tok_hash = hash_session_token(self.secret, tok)
            self.assertNotIn(tok, serialized)
            self.assertNotIn(tok_hash, serialized)
            ref = session_ref_id(self.secret, tok_hash)
            self.assertNotEqual(ref, tok)
            self.assertNotEqual(ref, tok_hash)

    def test_revoke_session_by_id_and_revoke_all_audited(self) -> None:
        import aibot.panel.auth as auth_mod

        tok1 = create_session(self.conn, self.secret, now=self.t0)
        tok2 = create_session(self.conn, self.secret, now=self.t0 + timedelta(minutes=1))
        tok3 = create_session(self.conn, self.secret, now=self.t0 + timedelta(minutes=2))

        hash1 = hash_session_token(self.secret, tok1)
        hash2 = hash_session_token(self.secret, tok2)
        ref1 = session_ref_id(self.secret, hash1)
        ref2 = session_ref_id(self.secret, hash2)

        # Unknown session_id returns (False, False) and writes no audit row.
        self.assertEqual(
            revoke_session_by_id(
                self.conn, self.secret, "nonexistent", current_token=tok1, now=self.t0
            ),
            (False, False),
        )
        # Raw stored token_hash must be rejected (only derived ref id is accepted).
        self.assertEqual(
            revoke_session_by_id(
                self.conn, self.secret, hash1, current_token=tok1, now=self.t0
            ),
            (False, False),
        )
        self.assertEqual(
            revoke_session_by_id(
                self.conn, self.secret, hash2, current_token=tok1, now=self.t0
            ),
            (False, False),
        )
        self.assertTrue(validate_session(self.conn, self.secret, tok1, now=self.t0))
        self.assertTrue(validate_session(self.conn, self.secret, tok2, now=self.t0))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0], 0
        )

        # Revoke another session by derived ref id; loop scans all 3 rows with no early return.
        with mock.patch.object(
            auth_mod, "session_ref_id", wraps=auth_mod.session_ref_id
        ) as wrapped_ref:
            revoked, was_current = revoke_session_by_id(
                self.conn, self.secret, ref2, current_token=tok1, now=self.t0
            )
            self.assertEqual(wrapped_ref.call_count, 3)
        self.assertTrue(revoked)
        self.assertFalse(was_current)
        self.assertFalse(validate_session(self.conn, self.secret, tok2, now=self.t0))
        self.assertTrue(validate_session(self.conn, self.secret, tok1, now=self.t0))

        # Revoking an already-revoked session returns (False, False) and writes no extra audit row.
        self.assertEqual(
            revoke_session_by_id(
                self.conn, self.secret, ref2, current_token=tok1, now=self.t0
            ),
            (False, False),
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'admin.session.revoke'"
            ).fetchone()[0],
            1,
        )

        # Revoke current session by derived ref id.
        revoked_cur, was_cur = revoke_session_by_id(
            self.conn, self.secret, ref1, current_token=tok1, now=self.t0
        )
        self.assertTrue(revoked_cur)
        self.assertTrue(was_cur)
        self.assertFalse(validate_session(self.conn, self.secret, tok1, now=self.t0))

        # Insert an already-expired session alongside active tok3; revoke-all must prune first
        # so sessions_revoked counts only active sessions (1, not 2).
        expired_iso = (self.t0 - SESSION_IDLE_TTL - timedelta(minutes=5)).isoformat()
        self.conn.execute(
            "INSERT INTO admin_sessions (token_hash, created_at, last_seen_at, expires_at) "
            "VALUES (?, ?, ?, ?)",
            ("f" * 64, expired_iso, expired_iso, expired_iso),
        )
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0], 2
        )

        count = revoke_all_sessions_audited(self.conn, actor=PANEL_ACTOR, now=self.t0)
        self.assertEqual(count, 1)
        self.assertFalse(validate_session(self.conn, self.secret, tok3, now=self.t0))
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM admin_sessions").fetchone()[0], 0
        )

        audit_rows = self.conn.execute(
            "SELECT action, target, change_json FROM audit_log ORDER BY id ASC"
        ).fetchall()
        self.assertEqual(
            [r["action"] for r in audit_rows],
            ["admin.session.revoke", "admin.session.revoke", "admin.sessions.revoke_all"],
        )
        self.assertIn('"sessions_revoked": 1', audit_rows[2]["change_json"])
        for row in audit_rows:
            self.assertEqual(row["target"], "admin_sessions")
            for tok in (tok1, tok2, tok3):
                self.assertNotIn(tok, row["change_json"])
                self.assertNotIn(hash_session_token(self.secret, tok), row["change_json"])
        expected_suffix = hashlib.sha256(self.secret.encode("utf-8")).hexdigest()[:16]
        self.assertEqual(
            session_cookie_name("dev", self.secret),
            f"{SESSION_COOKIE_NAME}_{expected_suffix}",
        )
        self.assertEqual(
            session_cookie_name("test", self.secret),
            f"{SESSION_COOKIE_NAME}_{expected_suffix}",
        )

    def test_clear_login_failures_targets_only_named_account(self) -> None:
        record_login_failure(self.conn, "127.0.0.1", SETTINGS_PASSWORD_ACCOUNT, now=self.t0)
        record_login_failure(
            self.conn, "127.0.0.1", SETTINGS_PASSWORD_ACCOUNT, now=self.t0 + timedelta(seconds=1)
        )
        record_login_failure(self.conn, "127.0.0.1", PANEL_ACTOR, now=self.t0)

        removed = clear_login_failures(self.conn, SETTINGS_PASSWORD_ACCOUNT)
        self.assertEqual(removed, 2)
        self.assertEqual(
            count_recent_failures(self.conn, SETTINGS_PASSWORD_ACCOUNT, now=self.t0), 0
        )
        self.assertEqual(count_recent_failures(self.conn, PANEL_ACTOR, now=self.t0), 1)

    def test_csrf_derivation_and_verify(self) -> None:
        tok = "a" * 64
        derived = csrf_token(self.secret, tok)
        self.assertEqual(len(derived), 32)
        self.assertTrue(verify_csrf(self.secret, tok, derived))
        self.assertFalse(verify_csrf(self.secret, tok, "0" * 32))
        self.assertFalse(verify_csrf(self.secret, tok, None))
        self.assertFalse(verify_csrf(self.secret, "b" * 64, derived))

    def test_progressive_delay_per_account_and_24h_pruning(self) -> None:
        self.assertEqual(login_failure_delay(0), 0.0)
        self.assertEqual(login_failure_delay(1), 0.0)
        self.assertEqual(login_failure_delay(2), 0.5)
        self.assertEqual(login_failure_delay(3), 1.0)
        self.assertEqual(login_failure_delay(4), 2.0)
        self.assertEqual(login_failure_delay(5), 4.0)
        self.assertEqual(login_failure_delay(6), 4.0)
        self.assertLessEqual(login_failure_delay(100), 5.0)

        # Failures from different client IPs are counted together per account.
        ips = ("127.0.0.1", "10.0.0.1", "192.168.1.2", "172.16.0.5", "10.0.0.9")
        for idx, ip in enumerate(ips, start=1):
            record_login_failure(
                self.conn,
                ip,
                PANEL_ACTOR,
                now=self.t0 + timedelta(seconds=idx),
            )
            self.assertEqual(
                count_recent_failures(
                    self.conn,
                    PANEL_ACTOR,
                    now=self.t0 + timedelta(seconds=idx),
                ),
                idx,
            )

        # After 15 minutes pass, recent failure count resets to 0.
        after = self.t0 + LOGIN_WINDOW + timedelta(seconds=10)
        self.assertEqual(count_recent_failures(self.conn, PANEL_ACTOR, now=after), 0)

        # Pruning uses DELETE FROM login_failures WHERE at < ? on the at index,
        # removing rows strictly older than 24h while keeping boundary/newer rows.
        fresh_ts = self.t0 + LOGIN_FAILURE_RETENTION + timedelta(minutes=1)
        boundary_ts = fresh_ts - LOGIN_FAILURE_RETENTION
        record_login_failure(self.conn, "127.0.0.1", PANEL_ACTOR, now=boundary_ts)
        record_login_failure(self.conn, "127.0.0.1", PANEL_ACTOR, now=fresh_ts)

        plan_rows = self.conn.execute(
            "EXPLAIN QUERY PLAN DELETE FROM login_failures WHERE at < ?",
            (boundary_ts.isoformat(timespec="microseconds"),),
        ).fetchall()
        plan_text = " ".join(str(row["detail"]) for row in plan_rows)
        self.assertIn("idx_login_failures_at", plan_text)

        sql_statements: list[str] = []
        self.conn.set_trace_callback(sql_statements.append)
        try:
            removed = prune_login_failures(self.conn, now=fresh_ts)
        finally:
            self.conn.set_trace_callback(None)

        self.assertEqual(removed, len(ips))
        self.assertTrue(
            any("DELETE FROM LOGIN_FAILURES WHERE AT <" in s.upper() for s in sql_statements),
            msg=f"expected indexed DELETE, saw: {sql_statements}",
        )
        self.assertFalse(
            any("SELECT" in s.upper() and "LOGIN_FAILURES" in s.upper() for s in sql_statements),
            msg=f"unexpected SELECT on login_failures during prune: {sql_statements}",
        )
        remaining = self.conn.execute("SELECT COUNT(*) FROM login_failures").fetchone()[0]
        self.assertEqual(remaining, 2)


class TestCredentialsAndSessionSecret(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmpdir.name) / "cred.db")
        migrate(self.conn)
        self.t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_password_policy_rules(self) -> None:
        with self.assertRaisesRegex(PasswordPolicyError, "whitespace"):
            validate_password_policy("")
        with self.assertRaisesRegex(PasswordPolicyError, "whitespace"):
            validate_password_policy(" " * MIN_PASSWORD_LENGTH)
        with self.assertRaisesRegex(PasswordPolicyError, "whitespace"):
            validate_password_policy("\t\n   " * 4)
        with self.assertRaisesRegex(PasswordPolicyError, "12"):
            validate_password_policy("short-pass1")
        with self.assertRaisesRegex(PasswordPolicyError, "1024"):
            validate_password_policy("a" * (MAX_PASSWORD_LENGTH + 1))

        validate_password_policy("a" * MIN_PASSWORD_LENGTH)
        validate_password_policy("a" * MAX_PASSWORD_LENGTH)

    def test_create_verify_rotate_and_delete_credential(self) -> None:
        self.assertTrue(needs_setup(self.conn))
        self.assertFalse(verify_credential(self.conn, "initial-password-123"))

        # create_credential wins once; second call loses race cleanly.
        won1 = create_credential(
            self.conn,
            "initial-password-123",
            actor=PANEL_ACTOR,
            now=self.t0,
            n=1024,
            r=8,
            p=1,
        )
        self.assertTrue(won1)
        self.assertFalse(needs_setup(self.conn))
        self.assertTrue(verify_credential(self.conn, "initial-password-123"))
        self.assertFalse(verify_credential(self.conn, "wrong-password-123"))

        won2 = create_credential(
            self.conn,
            "other-password-12345",
            actor=PANEL_ACTOR,
            now=self.t0 + timedelta(seconds=5),
            n=1024,
            r=8,
            p=1,
        )
        self.assertFalse(won2)
        self.assertTrue(verify_credential(self.conn, "initial-password-123"))

        setup_audits = self.conn.execute(
            "SELECT actor, action, target FROM audit_log WHERE action = 'admin.setup'"
        ).fetchall()
        self.assertEqual(len(setup_audits), 1)
        self.assertEqual(setup_audits[0]["actor"], PANEL_ACTOR)

        # set_credential refuses overwrite when overwrite=False regardless of actor.
        self.assertFalse(
            set_credential(
                self.conn,
                "blocked-overwrite-1",
                actor=PANEL_ACTOR,
                overwrite=False,
                n=1024,
                r=8,
                p=1,
            )
        )
        self.assertFalse(
            set_credential(
                self.conn,
                "blocked-overwrite-2",
                actor="cli",
                overwrite=False,
                n=1024,
                r=8,
                p=1,
            )
        )
        self.assertTrue(verify_credential(self.conn, "initial-password-123"))

        # Create active sessions, then rotate with overwrite=True.
        secret = "test-secret"
        tok = create_session(self.conn, secret, now=self.t0)
        self.assertTrue(validate_session(self.conn, secret, tok, now=self.t0))

        created_before = self.conn.execute(
            "SELECT created_at FROM admin_credentials WHERE id = 1"
        ).fetchone()["created_at"]

        rotated = set_credential(
            self.conn,
            "rotated-password-456",
            actor="cli",
            overwrite=True,
            now=self.t0 + timedelta(minutes=1),
            n=1024,
            r=8,
            p=1,
        )
        self.assertTrue(rotated)
        self.assertFalse(verify_credential(self.conn, "initial-password-123"))
        self.assertTrue(verify_credential(self.conn, "rotated-password-456"))
        self.assertFalse(validate_session(self.conn, secret, tok, now=self.t0 + timedelta(minutes=1)))

        row = self.conn.execute(
            "SELECT created_at, updated_at FROM admin_credentials WHERE id = 1"
        ).fetchone()
        self.assertEqual(row["created_at"], created_before)
        self.assertNotEqual(row["updated_at"], created_before)

        set_audits = self.conn.execute(
            "SELECT actor, action FROM audit_log WHERE action = 'admin.password.set'"
        ).fetchall()
        self.assertEqual(len(set_audits), 1)
        self.assertEqual(set_audits[0]["actor"], "cli")

        # overwrite=True also works for non-cli actors (does not depend on actor == 'cli').
        rotated_other = set_credential(
            self.conn,
            "rotated-password-789",
            actor="ops",
            overwrite=True,
            now=self.t0 + timedelta(minutes=1, seconds=30),
            n=1024,
            r=8,
            p=1,
        )
        self.assertTrue(rotated_other)
        self.assertTrue(verify_credential(self.conn, "rotated-password-789"))

        # delete_credential removes row, revokes sessions, and audits reset.
        tok2 = create_session(self.conn, secret, now=self.t0)
        self.assertTrue(delete_credential(self.conn, actor="cli", now=self.t0 + timedelta(minutes=2)))
        self.assertTrue(needs_setup(self.conn))
        self.assertFalse(verify_credential(self.conn, "rotated-password-789"))
        self.assertFalse(validate_session(self.conn, secret, tok2, now=self.t0 + timedelta(minutes=2)))
        self.assertFalse(delete_credential(self.conn, actor="cli", now=self.t0 + timedelta(minutes=3)))

        reset_audits = self.conn.execute(
            "SELECT actor, action FROM audit_log WHERE action = 'admin.password.reset'"
        ).fetchall()
        self.assertEqual(len(reset_audits), 2)
        self.assertEqual(reset_audits[0]["actor"], "cli")

        # Remaining sqlite3.IntegrityError is mapped to DatabaseError with a clear message.
        self.conn.execute(
            "CREATE TRIGGER fail_cred_insert "
            "BEFORE INSERT ON admin_credentials "
            "BEGIN SELECT RAISE(ABORT, 'forced integrity failure'); END;"
        )
        try:
            with self.assertRaisesRegex(DatabaseError, "Could not save admin credential"):
                set_credential(
                    self.conn,
                    "blocked-by-trigger-123",
                    actor="cli",
                    overwrite=True,
                    n=1024,
                    r=8,
                    p=1,
                )
        finally:
            self.conn.execute("DROP TRIGGER IF EXISTS fail_cred_insert")

        # revoke_all_sessions clears multiple rows.
        create_session(self.conn, secret, now=self.t0)
        create_session(self.conn, secret, now=self.t0)
        self.assertEqual(revoke_all_sessions(self.conn), 2)

    def test_setup_csrf_and_session_secret_persistence(self) -> None:
        secret = "my-secret"
        nonce = "0123456789abcdef"
        token = setup_csrf_token(secret, nonce)
        self.assertEqual(len(token), 64)
        self.assertTrue(verify_setup_csrf(secret, nonce, token))
        self.assertFalse(verify_setup_csrf(secret, None, token))
        self.assertFalse(verify_setup_csrf(secret, nonce, None))
        self.assertFalse(verify_setup_csrf(secret, "other-nonce", token))
        self.assertFalse(verify_setup_csrf("other-secret", nonce, token))

        # Env secret wins and is never written to config.
        env_val, generated = load_or_create_session_secret(self.conn, "env-provided-secret")
        self.assertEqual(env_val, "env-provided-secret")
        self.assertFalse(generated)
        self.assertIsNone(
            self.conn.execute(
                "SELECT value_json FROM config WHERE key = ?",
                (SESSION_SECRET_CONFIG_KEY,),
            ).fetchone()
        )

        # Absent env generates 32 random bytes as hex once and persists across calls.
        gen1, was_gen1 = load_or_create_session_secret(self.conn, None)
        self.assertTrue(was_gen1)
        self.assertEqual(len(bytes.fromhex(gen1)), 32)
        gen2, was_gen2 = load_or_create_session_secret(self.conn, None)
        self.assertFalse(was_gen2)
        self.assertEqual(gen1, gen2)

    def test_session_secret_retries_on_lock_and_raises_clear_runtime_error(self) -> None:
        import aibot.panel.auth as auth_mod

        real_transaction = auth_mod.transaction
        sleeps: list[float] = []
        attempts = 0

        def _flaky_transaction(conn: sqlite3.Connection):
            nonlocal attempts
            attempts += 1
            if attempts < SESSION_SECRET_RETRY_ATTEMPTS:
                raise sqlite3.OperationalError("database is locked")
            return real_transaction(conn)

        with mock.patch.object(auth_mod, "transaction", side_effect=_flaky_transaction):
            secret, generated = load_or_create_session_secret(
                self.conn,
                None,
                sleep_fn=sleeps.append,
            )

        self.assertTrue(generated)
        self.assertEqual(len(bytes.fromhex(secret)), 32)
        self.assertEqual(attempts, SESSION_SECRET_RETRY_ATTEMPTS)
        self.assertEqual(
            sleeps,
            [SESSION_SECRET_RETRY_DELAY_SECONDS] * (SESSION_SECRET_RETRY_ATTEMPTS - 1),
        )

        # Persistent lock exhausts bounded retries and raises RuntimeError naming the lock.
        sleeps.clear()
        with mock.patch.object(
            auth_mod,
            "transaction",
            side_effect=sqlite3.OperationalError("database is locked"),
        ) as locked_tx:
            with self.assertRaisesRegex(RuntimeError, "locked") as ctx:
                load_or_create_session_secret(
                    self.conn,
                    None,
                    sleep_fn=sleeps.append,
                )

        self.assertEqual(locked_tx.call_count, SESSION_SECRET_RETRY_ATTEMPTS)
        self.assertEqual(
            sleeps,
            [SESSION_SECRET_RETRY_DELAY_SECONDS] * (SESSION_SECRET_RETRY_ATTEMPTS - 1),
        )
        self.assertNotIn(secret, str(ctx.exception))

        # Non-lock OperationalError propagates immediately without retrying.
        sleeps.clear()
        with mock.patch.object(
            auth_mod,
            "transaction",
            side_effect=sqlite3.OperationalError("no such table: config"),
        ) as bad_tx:
            with self.assertRaisesRegex(sqlite3.OperationalError, "no such table"):
                load_or_create_session_secret(
                    self.conn,
                    None,
                    sleep_fn=sleeps.append,
                )
        self.assertEqual(bad_tx.call_count, 1)
        self.assertEqual(sleeps, [])


class TestLoginUsernameSetting(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self._tmpdir.name) / "username.db")
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_default_validation_and_fallback(self) -> None:
        self.assertEqual(get_login_username(self.conn), DEFAULT_LOGIN_USERNAME)
        self.assertEqual(normalize_login_username("  arky-admin  "), "arky-admin")
        for bad in (None, 5, "", "   ", "a" * 65, "bad\nname", "bad\x7fname", "bad\x85name"):
            with self.subTest(username=bad):
                with self.assertRaises(LoginUsernameError):
                    normalize_login_username(bad)

        with transaction(self.conn):
            previous = set_login_username(self.conn, "  kennysbot ")
        self.assertEqual(previous, DEFAULT_LOGIN_USERNAME)
        self.assertEqual(get_login_username(self.conn), "kennysbot")
        row = self.conn.execute(
            "SELECT value_json FROM config WHERE key = ?",
            (LOGIN_USERNAME_CONFIG_KEY,),
        ).fetchone()
        self.assertEqual(json.loads(row["value_json"]), "kennysbot")

        with transaction(self.conn):
            self.conn.execute(
                "UPDATE config SET value_json = ? WHERE key = ?",
                (json.dumps("   "), LOGIN_USERNAME_CONFIG_KEY),
            )
        self.assertEqual(get_login_username(self.conn), DEFAULT_LOGIN_USERNAME)

        with transaction(self.conn):
            self.conn.execute(
                "UPDATE config SET value_json = '{bad' WHERE key = ?",
                (LOGIN_USERNAME_CONFIG_KEY,),
            )
        self.assertEqual(get_login_username(self.conn), DEFAULT_LOGIN_USERNAME)


if __name__ == "__main__":
    unittest.main()
