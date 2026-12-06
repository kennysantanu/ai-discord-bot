"""Password hashing, server-side sessions, CSRF tokens, and login throttling."""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
import sqlite3

from aibot.core.db import transaction

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_SALT_BYTES = 16
SCRYPT_MAXMEM = 64 * 1024 * 1024
SCRYPT_MAX_P = 64
SCRYPT_MAX_PR = 1 << 20

PANEL_ACTOR = "admin"

SESSION_COOKIE_NAME = "aibot_session"
PROD_SESSION_COOKIE_NAME = "__Host-aibot_session"
SESSION_TTL = timedelta(hours=12)
SESSION_IDLE_TTL = timedelta(hours=2)
SESSION_TOUCH_INTERVAL = timedelta(seconds=60)
SESSION_TOKEN_BYTES = 32

LOGIN_WINDOW = timedelta(minutes=15)
LOGIN_FAILURE_RETENTION = timedelta(hours=24)
LOGIN_DELAY_CAP_SECONDS = 5.0
LOGIN_DELAY_SCHEDULE: tuple[float, ...] = (0.0, 0.0, 0.5, 1.0, 2.0, 4.0)


def session_cookie_name(env: str) -> str:
    """Return the session cookie name for the configured ``AIBOT_ENV``."""
    return PROD_SESSION_COOKIE_NAME if env == "prod" else SESSION_COOKIE_NAME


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
) -> bool:
    """Validate a session token against absolute and idle expiry, throttling ``last_seen_at`` writes."""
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
    if current - last_seen >= SESSION_TOUCH_INTERVAL:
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
