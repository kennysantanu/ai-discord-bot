"""Password hashing, server-side sessions, CSRF tokens, and login throttling."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
import unicodedata

from aibot.core.db import DatabaseError, transaction

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_SALT_BYTES = 16
SCRYPT_MAXMEM = 64 * 1024 * 1024
SCRYPT_MAX_P = 64
SCRYPT_MAX_PR = 1 << 20

PANEL_ACTOR = "admin"
SETTINGS_PASSWORD_ACCOUNT = "settings-password"
SETTINGS_PASSWORD_MAX_FAILURES = 5

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 1024

SESSION_COOKIE_NAME = "aibot_session"
PROD_SESSION_COOKIE_NAME = "__Host-aibot_session"
SETUP_COOKIE_NAME = "aibot_setup"
SETUP_NONCE_BYTES = 32
SESSION_SECRET_CONFIG_KEY = "session_secret"
SESSION_SECRET_BYTES = 32
SESSION_SECRET_RETRY_ATTEMPTS = 3
SESSION_SECRET_RETRY_DELAY_SECONDS = 0.5
SESSION_TTL = timedelta(hours=12)
SESSION_IDLE_TTL = timedelta(hours=2)
SESSION_TOUCH_INTERVAL = timedelta(seconds=60)
SESSION_TOKEN_BYTES = 32

LOGIN_WINDOW = timedelta(minutes=15)
LOGIN_FAILURE_RETENTION = timedelta(hours=24)
LOGIN_DELAY_CAP_SECONDS = 5.0
LOGIN_DELAY_SCHEDULE: tuple[float, ...] = (0.0, 0.0, 0.5, 1.0, 2.0, 4.0)


class PasswordPolicyError(ValueError):
    """Raised when a password violates the admin password policy."""


def validate_password_policy(password: str) -> None:
    """Validate that ``password`` meets the admin password policy."""
    if not isinstance(password, str):
        raise PasswordPolicyError("Password must be a string.")
    if not password or not password.strip():
        raise PasswordPolicyError("Password must not be whitespace only.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at most {MAX_PASSWORD_LENGTH} characters."
        )


def _cookie_suffix(session_secret: str) -> str:
    return hashlib.sha256(session_secret.encode("utf-8")).hexdigest()[:16]


def session_cookie_name(env: str, session_secret: str) -> str:
    """Return the stack-scoped session cookie name for ``env`` and ``session_secret``."""
    prefix = PROD_SESSION_COOKIE_NAME if env == "prod" else SESSION_COOKIE_NAME
    return f"{prefix}_{_cookie_suffix(session_secret)}"


def setup_cookie_name(session_secret: str) -> str:
    """Return the stack-scoped setup cookie name for ``session_secret``."""
    return f"{SETUP_COOKIE_NAME}_{_cookie_suffix(session_secret)}"


LOGIN_USERNAME_CONFIG_KEY = "panel.login_username"
DEFAULT_LOGIN_USERNAME = "admin"
MAX_LOGIN_USERNAME_LENGTH = 64


class LoginUsernameError(ValueError):
    """Raised when a login username fails validation."""


def normalize_login_username(raw: object) -> str:
    """Validate and return the trimmed login username."""
    if not isinstance(raw, str):
        raise LoginUsernameError("Username must be text.")
    value = raw.strip()
    if not value:
        raise LoginUsernameError("Username must not be empty.")
    if len(value) > MAX_LOGIN_USERNAME_LENGTH:
        raise LoginUsernameError(
            f"Username must be at most {MAX_LOGIN_USERNAME_LENGTH} characters."
        )
    if any(unicodedata.category(ch) == "Cc" for ch in value):
        raise LoginUsernameError("Username must not contain control characters.")
    return value


def get_login_username(conn: sqlite3.Connection) -> str:
    """Return the stored login username, falling back to the default."""
    row = conn.execute(
        "SELECT value_json FROM config WHERE key = ?",
        (LOGIN_USERNAME_CONFIG_KEY,),
    ).fetchone()
    if row is not None:
        try:
            parsed = json.loads(row["value_json"])
        except ValueError:
            parsed = None
        try:
            return normalize_login_username(parsed)
        except LoginUsernameError:
            pass
    return DEFAULT_LOGIN_USERNAME


def set_login_username(conn: sqlite3.Connection, raw: object) -> str:
    """Validate and upsert the login username; return the previous value."""
    previous = get_login_username(conn)
    normalized = normalize_login_username(raw)
    conn.execute(
        "INSERT INTO config (key, value_json) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        (LOGIN_USERNAME_CONFIG_KEY, json.dumps(normalized)),
    )
    return previous


def _now_utc(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _utc_iso(dt: datetime) -> str:
    return _now_utc(dt).isoformat(timespec="microseconds")


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def hash_password(
    password: str,
    *,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> str:
    """Hash ``password`` using scrypt in ``scrypt:n:r:p:salt_b64:hash_b64`` format."""
    if not password:
        raise ValueError("password must not be empty")
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError("scrypt n must be a power of 2 >= 2")
    if r < 1 or not (1 <= p <= SCRYPT_MAX_P):
        raise ValueError(f"scrypt r must be >= 1 and 1 <= p <= {SCRYPT_MAX_P}")
    if p * r > SCRYPT_MAX_PR or 128 * n * r > SCRYPT_MAXMEM:
        raise ValueError("scrypt parameters exceed maximum limits")

    salt = secrets.token_bytes(SCRYPT_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=SCRYPT_MAXMEM,
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt:{n}:{r}:{p}:{salt_b64}:{hash_b64}"


def verify_password(password: str, encoded: str) -> bool:
    """Verify ``password`` against an encoded scrypt hash using constant-time compare."""
    if not isinstance(password, str) or not isinstance(encoded, str):
        return False
    parts = encoded.split(":")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False

    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
    except ValueError:
        return False

    if n < 2 or (n & (n - 1)) != 0 or r < 1 or not (1 <= p <= SCRYPT_MAX_P):
        return False
    if p * r > SCRYPT_MAX_PR or 128 * n * r > SCRYPT_MAXMEM:
        return False

    try:
        salt = base64.b64decode(parts[4].encode("ascii"), validate=True)
        expected = base64.b64decode(parts[5].encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        return False

    if not salt or not expected or len(expected) > 128:
        return False

    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=SCRYPT_MAXMEM,
            dklen=len(expected),
        )
    except (ValueError, MemoryError, OverflowError, TypeError):
        return False

    return hmac.compare_digest(derived, expected)


def hash_session_token(secret: str, token: str) -> str:
    """Return the hex HMAC-SHA256 digest of ``token`` keyed by ``secret``."""
    return hmac.new(
        secret.encode("utf-8"),
        token.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def session_ref_id(secret: str, token_hash: str) -> str:
    """Derive a non-secret, stable form identifier for an admin session row."""
    digest = hmac.new(
        secret.encode("utf-8"),
        f"session-ref:{token_hash}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:24]


def csrf_token(secret: str, session_token: str) -> str:
    """Derive the per-session CSRF token ``HMAC(secret, 'csrf:' + token)[:32]``."""
    digest = hmac.new(
        secret.encode("utf-8"),
        f"csrf:{session_token}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:32]


def verify_csrf(secret: str, session_token: str, submitted: str | None) -> bool:
    """Verify a submitted CSRF token in constant time."""
    if not session_token or not submitted or not isinstance(submitted, str):
        return False
    expected = csrf_token(secret, session_token)
    return hmac.compare_digest(expected.encode("utf-8"), submitted.encode("utf-8"))


def setup_csrf_token(secret: str, nonce: str) -> str:
    """Derive the setup-form CSRF token ``HMAC(secret, 'setup:' + nonce)``."""
    return hmac.new(
        secret.encode("utf-8"),
        f"setup:{nonce}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_setup_csrf(secret: str, nonce: str | None, submitted: str | None) -> bool:
    """Verify a submitted setup CSRF token in constant time."""
    if (
        not nonce
        or not submitted
        or not isinstance(nonce, str)
        or not isinstance(submitted, str)
    ):
        return False
    expected = setup_csrf_token(secret, nonce)
    return hmac.compare_digest(expected.encode("utf-8"), submitted.encode("utf-8"))


def needs_setup(conn: sqlite3.Connection) -> bool:
    """Return True when no admin credential row exists yet."""
    row = conn.execute("SELECT 1 FROM admin_credentials WHERE id = 1").fetchone()
    return row is None


def get_credential_hash(conn: sqlite3.Connection) -> str | None:
    """Return the stored scrypt password hash, or None when not configured."""
    row = conn.execute(
        "SELECT password_hash FROM admin_credentials WHERE id = 1"
    ).fetchone()
    if row is None:
        return None
    return str(row["password_hash"])


def create_credential(
    conn: sqlite3.Connection,
    password: str,
    *,
    actor: str = PANEL_ACTOR,
    now: datetime | None = None,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
    _precomputed_hash: str | None = None,
) -> bool:
    """Insert the initial admin credential atomically; return whether this caller won."""
    return set_credential(
        conn,
        password,
        actor=actor,
        overwrite=False,
        now=now,
        n=n,
        r=r,
        p=p,
        _precomputed_hash=_precomputed_hash,
    )


def set_credential(
    conn: sqlite3.Connection,
    password: str,
    *,
    actor: str,
    overwrite: bool = False,
    now: datetime | None = None,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
    _precomputed_hash: str | None = None,
) -> bool:
    """Validate, hash, and write the single admin credential row inside one transaction.

    When ``overwrite=True``, upserts the credential row, revokes all active
    sessions, and records an ``admin.password.set`` audit event. When
    ``overwrite=False``, inserts only if no credential row exists yet (returning
    ``False`` on conflict) and records an ``admin.setup`` audit event.
    """
    validate_password_policy(password)
    password_hash = (
        _precomputed_hash
        if _precomputed_hash is not None
        else hash_password(password, n=n, r=r, p=p)
    )
    now_iso = _utc_iso(_now_utc(now))
    try:
        with transaction(conn):
            if overwrite:
                existed = (
                    conn.execute(
                        "SELECT 1 FROM admin_credentials WHERE id = 1"
                    ).fetchone()
                    is not None
                )
                conn.execute(
                    "INSERT INTO admin_credentials (id, password_hash, created_at, updated_at) "
                    "VALUES (1, ?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "password_hash = excluded.password_hash, "
                    "updated_at = excluded.updated_at",
                    (password_hash, now_iso, now_iso),
                )
                revoked = max(0, conn.execute("DELETE FROM admin_sessions").rowcount)
                conn.execute(
                    "INSERT INTO audit_log (at, actor, action, target, change_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        now_iso,
                        actor,
                        "admin.password.set",
                        "admin_credentials",
                        json.dumps(
                            {"rotated": existed, "sessions_revoked": revoked},
                            sort_keys=True,
                        ),
                    ),
                )
                return True

            cursor = conn.execute(
                "INSERT INTO admin_credentials (id, password_hash, created_at, updated_at) "
                "VALUES (1, ?, ?, ?) "
                "ON CONFLICT(id) DO NOTHING",
                (password_hash, now_iso, now_iso),
            )
            if cursor.rowcount != 1:
                return False
            conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    now_iso,
                    actor,
                    "admin.setup",
                    "admin_credentials",
                    json.dumps({"event": "setup"}, sort_keys=True),
                ),
            )
            return True
    except sqlite3.IntegrityError as exc:
        raise DatabaseError(
            f"Could not save admin credential (database integrity error: {exc})"
        ) from exc


def verify_credential(conn: sqlite3.Connection, password: str) -> bool:
    """Verify ``password`` against the stored admin credential row."""
    encoded = get_credential_hash(conn)
    if encoded is None:
        return False
    return verify_password(password, encoded)


def delete_credential(
    conn: sqlite3.Connection,
    *,
    actor: str,
    now: datetime | None = None,
) -> bool:
    """Delete the admin credential row, revoke all sessions, and record an audit event."""
    now_iso = _utc_iso(_now_utc(now))
    with transaction(conn):
        cursor = conn.execute("DELETE FROM admin_credentials WHERE id = 1")
        existed = cursor.rowcount > 0
        revoked = max(0, conn.execute("DELETE FROM admin_sessions").rowcount)
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                now_iso,
                actor,
                "admin.password.reset",
                "admin_credentials",
                json.dumps(
                    {"existed": existed, "sessions_revoked": revoked}, sort_keys=True
                ),
            ),
        )
        return existed


def revoke_all_sessions(conn: sqlite3.Connection) -> int:
    """Delete all rows from ``admin_sessions`` and return the count removed."""
    with transaction(conn):
        cursor = conn.execute("DELETE FROM admin_sessions")
        return max(0, cursor.rowcount)


def load_or_create_session_secret(
    conn: sqlite3.Connection,
    env_secret: str | None = None,
    *,
    max_attempts: int = SESSION_SECRET_RETRY_ATTEMPTS,
    retry_delay: float = SESSION_SECRET_RETRY_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, bool]:
    """Return ``(session_secret, generated)``.

    A non-empty ``env_secret`` wins and is never persisted to SQLite. Otherwise
    read ``session_secret`` from the ``config`` table, generating and upserting
    32 random bytes as hex on first run. Retries bounded times on SQLite lock
    contention before raising a clear ``RuntimeError``.
    """
    if env_secret:
        return env_secret, False
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            with transaction(conn):
                row = conn.execute(
                    "SELECT value_json FROM config WHERE key = ?",
                    (SESSION_SECRET_CONFIG_KEY,),
                ).fetchone()
                if row is not None:
                    try:
                        parsed = json.loads(row["value_json"])
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, str) and parsed:
                        return parsed, False

                generated = secrets.token_bytes(SESSION_SECRET_BYTES).hex()
                conn.execute(
                    "INSERT INTO config (key, value_json) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (SESSION_SECRET_CONFIG_KEY, json.dumps(generated)),
                )
                return generated, True
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            if attempt >= max_attempts:
                raise RuntimeError(
                    "Panel startup failed: database remained locked while loading or "
                    f"generating session secret after {max_attempts} attempts"
                ) from exc
            sleep_fn(retry_delay)

    raise AssertionError("unreachable")  # pragma: no cover


def _is_session_expired(
    last_seen_raw: str | None,
    expires_raw: str | None,
    current: datetime,
) -> tuple[bool, datetime | None]:
    exp = _parse_iso_utc(expires_raw) if isinstance(expires_raw, str) else None
    last_seen = _parse_iso_utc(last_seen_raw) if isinstance(last_seen_raw, str) else None
    if exp is None or exp <= current:
        return True, last_seen
    if last_seen is None or last_seen + SESSION_IDLE_TTL <= current:
        return True, last_seen
    return False, last_seen


def prune_expired_sessions(
    conn: sqlite3.Connection,
    *,
    now: datetime | None = None,
) -> int:
    """Delete absolute- or idle-expired sessions from ``admin_sessions``."""
    current = _now_utc(now)
    with transaction(conn):
        rows = conn.execute(
            "SELECT token_hash, last_seen_at, expires_at FROM admin_sessions"
        ).fetchall()
        expired_hashes: list[tuple[str]] = []
        for row in rows:
            expired, _ = _is_session_expired(row["last_seen_at"], row["expires_at"], current)
            if expired:
                expired_hashes.append((row["token_hash"],))
        if not expired_hashes:
            return 0
        conn.executemany(
            "DELETE FROM admin_sessions WHERE token_hash = ?",
            expired_hashes,
        )
        return len(expired_hashes)


def create_session(
    conn: sqlite3.Connection,
    secret: str,
    *,
    now: datetime | None = None,
    old_token: str | None = None,
) -> str:
    """Prune expired sessions, rotate out ``old_token`` if given, and issue a new session."""
    current = _now_utc(now)
    now_iso = _utc_iso(current)
    expires_iso = _utc_iso(current + SESSION_TTL)

    token = secrets.token_bytes(SESSION_TOKEN_BYTES).hex()
    token_hash = hash_session_token(secret, token)

    with transaction(conn):
        prune_expired_sessions(conn, now=current)
        if old_token:
            old_hash = hash_session_token(secret, old_token)
            conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (old_hash,))
        conn.execute(
            "INSERT INTO admin_sessions (token_hash, created_at, last_seen_at, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (token_hash, now_iso, now_iso, expires_iso),
        )
    return token


def validate_session(
    conn: sqlite3.Connection,
    secret: str,
    token: str | None,
    *,
    now: datetime | None = None,
    touch: bool = True,
) -> bool:
    """Validate a session token against absolute and idle expiry, throttling ``last_seen_at`` writes.

    When ``touch=False``, skip updating ``last_seen_at`` while still enforcing absolute
    and idle expiry against the stored timestamps.
    """
    if not token or not isinstance(token, str):
        return False

    current = _now_utc(now)
    token_hash = hash_session_token(secret, token)
    row = conn.execute(
        "SELECT token_hash, last_seen_at, expires_at FROM admin_sessions WHERE token_hash = ?",
        (token_hash,),
    ).fetchone()
    if row is None:
        return False

    stored_hash = str(row["token_hash"])
    if not hmac.compare_digest(stored_hash.encode("utf-8"), token_hash.encode("utf-8")):
        return False

    expired, last_seen = _is_session_expired(row["last_seen_at"], row["expires_at"], current)
    if expired:
        with transaction(conn):
            conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (token_hash,))
        return False

    assert last_seen is not None
    if touch and current - last_seen >= SESSION_TOUCH_INTERVAL:
        with transaction(conn):
            conn.execute(
                "UPDATE admin_sessions SET last_seen_at = ? WHERE token_hash = ?",
                (_utc_iso(current), token_hash),
            )
    return True


def revoke_session(
    conn: sqlite3.Connection,
    secret: str,
    token: str | None,
) -> bool:
    """Delete a session from ``admin_sessions`` by its cookie token."""
    if not token or not isinstance(token, str):
        return False
    token_hash = hash_session_token(secret, token)
    with transaction(conn):
        cursor = conn.execute(
            "DELETE FROM admin_sessions WHERE token_hash = ?",
            (token_hash,),
        )
        return cursor.rowcount > 0


def list_sessions(
    conn: sqlite3.Connection,
    secret: str,
    current_token: str | None = None,
    *,
    now: datetime | None = None,
) -> list[dict[str, object]]:
    """Prune expired sessions and return active sessions newest-first without hashes."""
    current = _now_utc(now)
    current_hash = (
        hash_session_token(secret, current_token)
        if isinstance(current_token, str) and current_token
        else None
    )
    with transaction(conn):
        prune_expired_sessions(conn, now=current)
        rows = conn.execute(
            "SELECT token_hash, created_at, last_seen_at, expires_at "
            "FROM admin_sessions ORDER BY created_at DESC, token_hash ASC"
        ).fetchall()

    sessions: list[dict[str, object]] = []
    for row in rows:
        stored_hash = str(row["token_hash"])
        is_current = current_hash is not None and hmac.compare_digest(
            stored_hash.encode("utf-8"),
            current_hash.encode("utf-8"),
        )
        sessions.append(
            {
                "id": session_ref_id(secret, stored_hash),
                "created_at": str(row["created_at"]),
                "last_seen_at": str(row["last_seen_at"]),
                "expires_at": str(row["expires_at"]),
                "is_current": is_current,
            }
        )
    return sessions


def revoke_session_by_id(
    conn: sqlite3.Connection,
    secret: str,
    session_id: str | None,
    *,
    current_token: str | None = None,
    actor: str = PANEL_ACTOR,
    now: datetime | None = None,
) -> tuple[bool, bool]:
    """Revoke one session by derived ``session_id`` and audit count only.

    Returns ``(revoked, was_current)``.
    """
    if not session_id or not isinstance(session_id, str):
        return False, False

    current = _now_utc(now)
    now_iso = _utc_iso(current)
    submitted_bytes = session_id.encode("utf-8")
    current_hash = (
        hash_session_token(secret, current_token)
        if isinstance(current_token, str) and current_token
        else None
    )

    with transaction(conn):
        prune_expired_sessions(conn, now=current)
        rows = conn.execute("SELECT token_hash FROM admin_sessions").fetchall()
        matched_hash: str | None = None
        for row in rows:
            stored_hash = str(row["token_hash"])
            ref_id = session_ref_id(secret, stored_hash)
            if hmac.compare_digest(ref_id.encode("utf-8"), submitted_bytes):
                matched_hash = stored_hash

        if matched_hash is None:
            return False, False

        cursor = conn.execute(
            "DELETE FROM admin_sessions WHERE token_hash = ?",
            (matched_hash,),
        )
        revoked = max(0, cursor.rowcount)
        if revoked == 0:
            return False, False

        was_current = current_hash is not None and hmac.compare_digest(
            matched_hash.encode("utf-8"),
            current_hash.encode("utf-8"),
        )
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                now_iso,
                actor,
                "admin.session.revoke",
                "admin_sessions",
                json.dumps(
                    {"current_session": was_current, "sessions_revoked": revoked},
                    sort_keys=True,
                ),
            ),
        )
        return True, was_current


def revoke_all_sessions_audited(
    conn: sqlite3.Connection,
    *,
    actor: str = PANEL_ACTOR,
    now: datetime | None = None,
) -> int:
    """Prune expired sessions, revoke every active session, and record one audit row."""
    current = _now_utc(now)
    now_iso = _utc_iso(current)
    with transaction(conn):
        prune_expired_sessions(conn, now=current)
        cursor = conn.execute("DELETE FROM admin_sessions")
        revoked = max(0, cursor.rowcount)
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                now_iso,
                actor,
                "admin.sessions.revoke_all",
                "admin_sessions",
                json.dumps({"sessions_revoked": revoked}, sort_keys=True),
            ),
        )
        return revoked


def login_failure_delay(failure_count: int) -> float:
    """Return the progressive login response delay in seconds for ``failure_count``."""
    if failure_count <= 1:
        return 0.0
    if failure_count < len(LOGIN_DELAY_SCHEDULE):
        delay = LOGIN_DELAY_SCHEDULE[failure_count]
    else:
        delay = LOGIN_DELAY_SCHEDULE[-1]
    return min(delay, LOGIN_DELAY_CAP_SECONDS)


def prune_login_failures(
    conn: sqlite3.Connection,
    *,
    now: datetime | None = None,
) -> int:
    """Delete ``login_failures`` rows older than 24 hours and return the count removed."""
    current = _now_utc(now)
    cutoff_iso = _utc_iso(current - LOGIN_FAILURE_RETENTION)
    with transaction(conn):
        cursor = conn.execute(
            "DELETE FROM login_failures WHERE at < ?",
            (cutoff_iso,),
        )
        return max(0, cursor.rowcount)


def count_recent_failures(
    conn: sqlite3.Connection,
    account: str = PANEL_ACTOR,
    *,
    now: datetime | None = None,
) -> int:
    """Count failed login attempts for ``account`` within the last 15 minutes."""
    current = _now_utc(now)
    cutoff = current - LOGIN_WINDOW
    prefilter = _utc_iso(cutoff - timedelta(seconds=1))
    rows = conn.execute(
        "SELECT at FROM login_failures WHERE account = ? AND at >= ?",
        (account, prefilter),
    ).fetchall()
    count = 0
    for row in rows:
        ts = _parse_iso_utc(row["at"])
        if ts is not None and cutoff <= ts <= current + timedelta(seconds=1):
            count += 1
    return count


def record_login_failure(
    conn: sqlite3.Connection,
    client: str,
    account: str = PANEL_ACTOR,
    *,
    now: datetime | None = None,
) -> None:
    """Record a failed login attempt in ``login_failures``."""
    current = _now_utc(now)
    with transaction(conn):
        conn.execute(
            "INSERT INTO login_failures (at, client, account) VALUES (?, ?, ?)",
            (_utc_iso(current), client, account),
        )


def clear_login_failures(
    conn: sqlite3.Connection,
    account: str = PANEL_ACTOR,
) -> int:
    """Delete all ``login_failures`` rows for ``account`` and return the count removed."""
    with transaction(conn):
        cursor = conn.execute(
            "DELETE FROM login_failures WHERE account = ?",
            (account,),
        )
        return max(0, cursor.rowcount)
