"""Typed SQLite chat settings storage with revision CAS and origin-bound Fernet keys.

Any committed settings change, including a fallback-only edit, increments the
singleton ``chat_settings.revision`` counter. Callers can compare a captured
revision against ``get_chat_settings_revision`` to suppress stale in-flight
replies; invalidating in-flight replies on fallback-only edits is an intentional
tradeoff for a single monotonic revision check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hmac
import ipaddress
import json
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import urlsplit

from aibot.core.config import Secret
from aibot.core.db import transaction
from aibot.core.logging import get_logger

try:
    from cryptography.fernet import Fernet, InvalidToken

    HAS_CRYPTOGRAPHY = True
except ModuleNotFoundError:  # pragma: no cover - host tests may run without cryptography
    Fernet = None  # type: ignore[assignment,misc]
    InvalidToken = Exception  # type: ignore[assignment,misc]
    HAS_CRYPTOGRAPHY = False

logger = get_logger(__name__)

CHAT_SETTINGS_ROW_ID = 1
DEFAULT_FALLBACK_REPLY = "zzz"
MAX_FALLBACK_REPLY_CHARS = 2000
MAX_BASE_URL_CHARS = 2048
MAX_MODEL_CHARS = 256
MAX_API_KEY_CHARS = 4096
MAX_ACTOR_LENGTH = 128
MAX_KEY_FILE_BYTES = 1024
KEY_PAYLOAD_VERSION = 1

_VALID_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}
_PAYLOAD_KEYS = frozenset({"v", "origin", "api_key"})


class KeyAction(str, Enum):
    """Explicit intent for the stored provider API key on settings update."""

    RETAIN = "retain"
    REPLACE = "replace"
    CLEAR = "clear"


class StoredKeyStatus(str, Enum):
    """Safe, non-disclosing status of the stored API key ciphertext."""

    NONE = "none"
    CONFIGURED = "configured"
    UNREADABLE = "unreadable"


class ChatSettingsError(Exception):
    """Base error for chat settings storage operations with a fixed diagnostic category."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


class ChatSettingsValidationError(ChatSettingsError, ValueError):
    """Raised when chat settings inputs or state transitions are invalid."""


class ChatSettingsMissingError(ChatSettingsError):
    """Raised when the singleton ``chat_settings`` row is missing."""

    def __init__(self) -> None:
        super().__init__(
            "settings_row_missing",
            "Chat settings row is missing; ensure database migrations have been applied.",
        )


class ChatSettingsConflictError(ChatSettingsError):
    """Raised when a compare-and-swap revision check fails."""

    def __init__(self, *, expected_revision: int, actual_revision: int) -> None:
        super().__init__(
            "revision_conflict",
            "Chat settings changed concurrently; reload and retry.",
        )
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision


class ChatKeyError(ChatSettingsError):
    """Raised when chat key file loading, encryption, or decryption fails closed."""


class ChatKeyFileError(ChatKeyError):
    """Raised when the mounted Fernet key file is missing, unreadable, or invalid."""


class ChatKeyUnreadableError(ChatKeyError):
    """Raised when stored ciphertext cannot be decrypted or validated."""


class ChatKeyOriginMismatchError(ChatKeyUnreadableError):
    """Raised when decrypted ciphertext origin binding does not match expected origin."""


@dataclass(frozen=True)
class ChatSettingsRow:
    """Typed representation of the singleton ``chat_settings`` SQLite row."""

    revision: int
    enabled: bool
    fallback_reply: str
    base_url: str | None
    model: str | None
    api_key_ciphertext: str | None = field(default=None, repr=False)
    updated_at: str = ""

    @property
    def has_api_key(self) -> bool:
        return self.api_key_ciphertext is not None

    @property
    def canonical_origin(self) -> str | None:
        if self.base_url is None:
            return None
        try:
            return canonical_origin(self.base_url)
        except ChatSettingsValidationError:
            return None


@dataclass(frozen=True)
class ChatSettingsView:
    """Safe view of chat settings for status/GET surfaces without secret disclosure."""

    revision: int
    enabled: bool
    fallback_reply: str
    base_url: str | None
    canonical_origin: str | None
    model: str | None
    key_status: StoredKeyStatus
    key_diagnostic: str
    key_file_ready: bool
    updated_at: str

    @property
    def has_api_key(self) -> bool:
        return self.key_status != StoredKeyStatus.NONE


@dataclass(frozen=True)
class ChatRuntimeConfig:
    """Resolved chat settings for runtime handling and upstream calls."""

    revision: int
    enabled: bool
    fallback_reply: str
    base_url: str | None
    canonical_origin: str | None
    model: str | None
    api_key: Secret | None = field(default=None, repr=False)
    updated_at: str = ""


@dataclass(frozen=True)
class ChatSettingsUpdate:
    """Candidate settings update submitted for validation and CAS commit."""

    expected_revision: int
    enabled: bool
    fallback_reply: str
    base_url: str | None
    model: str | None
    key_action: KeyAction = KeyAction.RETAIN
    api_key: Secret | str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class PreparedChatSettingsUpdate:
    """Validated settings update ready for optional external probe and CAS commit."""

    expected_revision: int
    enabled: bool
    fallback_reply: str
    base_url: str | None
    canonical_origin: str | None
    model: str | None
    key_action: KeyAction
    api_key_ciphertext: str | None = field(default=None, repr=False)
    probe_api_key: Secret | None = field(default=None, repr=False)
    requires_probe: bool = False
    fallback_changed: bool = False


def _utc_iso(now: datetime | None = None) -> str:
    if now is None:
        current = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        current = now.replace(tzinfo=timezone.utc)
    else:
        current = now.astimezone(timezone.utc)
    return current.isoformat()


def _parse_url_parts(raw_url: str) -> tuple[str, str, int, str]:
    """Validate and normalize ``raw_url`` into ``(scheme, canonical_host, port, path)``."""
    if not isinstance(raw_url, str):
        raise ChatSettingsValidationError("invalid_base_url", "Base URL must be a string.")

    text = raw_url.strip()
    if not text:
        raise ChatSettingsValidationError("invalid_base_url", "Base URL must not be empty.")
    if len(text) > MAX_BASE_URL_CHARS:
        raise ChatSettingsValidationError(
            "invalid_base_url",
            f"Base URL must be at most {MAX_BASE_URL_CHARS} characters.",
        )
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text):
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL must not contain whitespace or control characters.",
        )
    if "?" in text or "#" in text or "\\" in text:
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL must not contain query strings, fragments, or backslashes.",
        )

    try:
        parsed = urlsplit(text)
    except ValueError:
        raise ChatSettingsValidationError(
            "invalid_base_url", "Base URL has an invalid host or port.",
        ) from None
    scheme = parsed.scheme.lower()
    if scheme not in _VALID_SCHEMES:
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL must use the http or https scheme.",
        )
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL must not contain userinfo.",
        )
    if not parsed.netloc or parsed.netloc.endswith(":"):
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL has an invalid host or port.",
        )

    raw_host = parsed.hostname
    if not raw_host or not parsed.netloc.isascii() or "%" in raw_host or raw_host.endswith("."):
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL has an invalid host.",
        )

    try:
        port = parsed.port if parsed.port is not None else _DEFAULT_PORTS[scheme]
    except ValueError:
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL has an invalid port.",
        ) from None
    if not 1 <= port <= 65535:
        raise ChatSettingsValidationError(
            "invalid_base_url",
            "Base URL port must be in 1-65535.",
        )

    try:
        host_ip = ipaddress.ip_address(raw_host)
    except ValueError:
        host_ip = None

    if host_ip is not None:
        if isinstance(host_ip, ipaddress.IPv6Address) and host_ip.ipv4_mapped is not None:
            raise ChatSettingsValidationError(
                "invalid_base_url",
                "Base URL must not use an IPv4-mapped IPv6 address.",
            )
        canonical_host = (
            f"[{host_ip.compressed}]"
            if isinstance(host_ip, ipaddress.IPv6Address)
            else host_ip.compressed
        )
    else:
        ascii_host = raw_host.lower()
        labels = ascii_host.split(".")
        if not labels or len(ascii_host) > 253:
            raise ChatSettingsValidationError(
                "invalid_base_url",
                "Base URL has an invalid hostname.",
            )
        for label in labels:
            if (
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not all(ch.isalnum() or ch == "-" for ch in label)
            ):
                raise ChatSettingsValidationError(
                    "invalid_base_url",
                    "Base URL has an invalid hostname.",
                )
        final_label = labels[-1]
        if final_label.isdigit() or (
            final_label.startswith("0x")
            and len(final_label) > 2
            and all(ch in "0123456789abcdef" for ch in final_label[2:])
        ):
            raise ChatSettingsValidationError(
                "invalid_base_url",
                "Base URL has an invalid hostname.",
            )
        canonical_host = ascii_host

    raw_path = parsed.path
    if raw_path:
        if "//" in raw_path:
            raise ChatSettingsValidationError(
                "invalid_base_url",
                "Base URL path must not contain empty segments.",
            )
        segments = raw_path.split("/")
        if any(seg in (".", "..") for seg in segments):
            raise ChatSettingsValidationError(
                "invalid_base_url",
                "Base URL path must not contain dot segments.",
            )
        normalized_path = raw_path.rstrip("/")
    else:
        normalized_path = ""

    return scheme, canonical_host, port, normalized_path


def canonical_origin(url: str) -> str:
    """Return canonical ``scheme://host:effective_port`` for ``url``."""
    scheme, canonical_host, port, _ = _parse_url_parts(url)
    return f"{scheme}://{canonical_host}:{port}"


def canonicalize_base_url(url: str) -> str:
    """Return canonical base URL with normalized scheme/host, non-default port, and trimmed path."""
    scheme, canonical_host, port, path = _parse_url_parts(url)
    if port == _DEFAULT_PORTS[scheme]:
        netloc = canonical_host
    else:
        netloc = f"{canonical_host}:{port}"
    return f"{scheme}://{netloc}{path}"


def _normalize_optional_base_url(raw: str | None) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        raise ChatSettingsValidationError("invalid_base_url", "Base URL must be a string.")
    if not raw.strip():
        return None, None
    canon_url = canonicalize_base_url(raw)
    return canon_url, canonical_origin(canon_url)


def _normalize_optional_model(raw: str | None) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ChatSettingsValidationError("invalid_model", "Model must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_MODEL_CHARS:
        raise ChatSettingsValidationError(
            "invalid_model",
            f"Model must be at most {MAX_MODEL_CHARS} characters.",
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ChatSettingsValidationError(
            "invalid_model",
            "Model must not contain control characters.",
        )
    return cleaned


def _normalize_fallback_reply(raw: str) -> str:
    if not isinstance(raw, str):
        raise ChatSettingsValidationError(
            "invalid_fallback",
            "Fallback reply must be a string.",
        )
    if "\x00" in raw:
        raise ChatSettingsValidationError(
            "invalid_fallback",
            "Fallback reply must not contain NUL bytes.",
        )
    cleaned = raw.strip()
    if not cleaned:
        raise ChatSettingsValidationError(
            "invalid_fallback",
            "Fallback reply must not be empty.",
        )
    if len(cleaned) > MAX_FALLBACK_REPLY_CHARS:
        raise ChatSettingsValidationError(
            "invalid_fallback",
            f"Fallback reply must be at most {MAX_FALLBACK_REPLY_CHARS} characters.",
        )
    return cleaned


def _normalize_actor(actor: str) -> str:
    if not isinstance(actor, str):
        raise ChatSettingsValidationError("invalid_actor", "Actor must be a string.")
    cleaned = actor.strip()
    if not cleaned:
        raise ChatSettingsValidationError("invalid_actor", "Actor must not be empty.")
    if len(actor) > MAX_ACTOR_LENGTH:
        raise ChatSettingsValidationError(
            "invalid_actor",
            f"Actor must be at most {MAX_ACTOR_LENGTH} characters.",
        )
    return cleaned


def _extract_raw_api_key(value: Secret | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Secret):
        return value.reveal()
    if isinstance(value, str):
        return value
    raise ChatSettingsValidationError("invalid_key_action", "API key must be a string or Secret.")


def _normalize_replacement_key(value: Secret | str | None) -> str:
    raw = _extract_raw_api_key(value)
    if raw is None:
        raise ChatSettingsValidationError(
            "replacement_key_empty",
            "Replacement API key must not be empty.",
        )
    cleaned = raw.strip()
    if not cleaned:
        raise ChatSettingsValidationError(
            "replacement_key_empty",
            "Replacement API key must not be empty.",
        )
    if len(cleaned) > MAX_API_KEY_CHARS:
        raise ChatSettingsValidationError(
            "replacement_key_too_long",
            f"API key must be at most {MAX_API_KEY_CHARS} characters.",
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ChatSettingsValidationError(
            "invalid_key_action",
            "API key must not contain control characters.",
        )
    return cleaned


def _load_fernet(key_file: Path | None) -> Any:
    """Load a Fernet cipher from a read-only secret file, failing closed without leaking data."""
    if not HAS_CRYPTOGRAPHY or Fernet is None:
        logger.warning(
            "chat key load failed",
            extra={"category": "crypto_unavailable"},
        )
        raise ChatKeyFileError(
            "crypto_unavailable",
            "Chat encryption support is unavailable.",
        )

    if key_file is None:
        raise ChatKeyFileError(
            "key_file_unconfigured",
            "Chat encryption key file is not configured.",
        )

    path = Path(key_file)
    try:
        with path.open("rb") as fh:
            raw = fh.read(MAX_KEY_FILE_BYTES + 1)
    except FileNotFoundError:
        logger.warning(
            "chat key load failed",
            extra={"category": "key_file_missing"},
        )
        raise ChatKeyFileError(
            "key_file_missing",
            "Chat encryption key file is missing.",
        ) from None
    except OSError:
        logger.warning(
            "chat key load failed",
            extra={"category": "key_file_unreadable"},
        )
        raise ChatKeyFileError(
            "key_file_unreadable",
            "Chat encryption key file cannot be read.",
        ) from None

    if len(raw) > MAX_KEY_FILE_BYTES:
        logger.warning(
            "chat key load failed",
            extra={"category": "key_file_invalid"},
        )
        raise ChatKeyFileError(
            "key_file_invalid",
            "Chat encryption key file is invalid.",
        )

    key_bytes = raw.strip()
    if not key_bytes:
        logger.warning(
            "chat key load failed",
            extra={"category": "key_file_invalid"},
        )
        raise ChatKeyFileError(
            "key_file_invalid",
            "Chat encryption key file is invalid.",
        )

    try:
        return Fernet(key_bytes)
    except (ValueError, TypeError):
        logger.warning(
            "chat key load failed",
            extra={"category": "key_file_invalid"},
        )
        raise ChatKeyFileError(
            "key_file_invalid",
            "Chat encryption key file is invalid.",
        ) from None


def check_key_file(key_file: Path | None) -> tuple[bool, str]:
    """Return ``(ready, diagnostic_category)`` for the configured Fernet key file."""
    try:
        _load_fernet(key_file)
    except ChatKeyFileError as exc:
        return False, exc.category
    return True, "ok"


def _encrypt_with_fernet(fernet: Any, api_key: str, origin: str) -> str:
    payload = json.dumps(
        {
            "v": KEY_PAYLOAD_VERSION,
            "origin": origin,
            "api_key": api_key,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    token: bytes = fernet.encrypt(payload)
    return token.decode("ascii")


def _decrypt_with_fernet(fernet: Any, ciphertext: str, expected_origin: str) -> Secret:
    if not isinstance(ciphertext, str) or not ciphertext:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "ciphertext_invalid"},
        )
        raise ChatKeyUnreadableError(
            "ciphertext_invalid",
            "Stored API key cannot be decrypted.",
        )

    try:
        token_bytes = ciphertext.encode("ascii")
    except UnicodeEncodeError:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "ciphertext_invalid"},
        )
        raise ChatKeyUnreadableError(
            "ciphertext_invalid",
            "Stored API key cannot be decrypted.",
        ) from None

    try:
        plaintext = fernet.decrypt(token_bytes)
    except InvalidToken:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "ciphertext_invalid"},
        )
        raise ChatKeyUnreadableError(
            "ciphertext_invalid",
            "Stored API key cannot be decrypted.",
        ) from None
    except Exception:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "ciphertext_invalid"},
        )
        raise ChatKeyUnreadableError(
            "ciphertext_invalid",
            "Stored API key cannot be decrypted.",
        ) from None

    try:
        decoded = json.loads(plaintext.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "payload_invalid"},
        )
        raise ChatKeyUnreadableError(
            "payload_invalid",
            "Stored API key payload is invalid.",
        ) from None

    if not isinstance(decoded, dict) or set(decoded.keys()) != _PAYLOAD_KEYS:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "payload_invalid"},
        )
        raise ChatKeyUnreadableError(
            "payload_invalid",
            "Stored API key payload is invalid.",
        )

    version = decoded.get("v")
    bound_origin = decoded.get("origin")
    raw_api_key = decoded.get("api_key")

    if (
        type(version) is not int
        or version != KEY_PAYLOAD_VERSION
        or not isinstance(bound_origin, str)
        or not isinstance(raw_api_key, str)
        or not raw_api_key
        or len(raw_api_key) > MAX_API_KEY_CHARS
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_api_key)
    ):
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "payload_invalid"},
        )
        raise ChatKeyUnreadableError(
            "payload_invalid",
            "Stored API key payload is invalid.",
        )

    try:
        canonical_bound_origin = canonical_origin(bound_origin)
    except ChatSettingsValidationError:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "payload_invalid"},
        )
        raise ChatKeyUnreadableError(
            "payload_invalid",
            "Stored API key payload is invalid.",
        ) from None

    if bound_origin != canonical_bound_origin:
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "payload_invalid"},
        )
        raise ChatKeyUnreadableError(
            "payload_invalid",
            "Stored API key payload is invalid.",
        )

    if not hmac.compare_digest(
        canonical_bound_origin.encode("utf-8"),
        expected_origin.encode("utf-8"),
    ):
        logger.warning(
            "chat key decrypt failed",
            extra={"category": "origin_mismatch"},
        )
        raise ChatKeyOriginMismatchError(
            "origin_mismatch",
            "Stored API key is not valid for the configured provider origin.",
        )

    return Secret(raw_api_key)


def encrypt_api_key(
    api_key: Secret | str,
    origin_or_url: str,
    *,
    key_file: Path | None,
) -> str:
    """Encrypt ``api_key`` bound to ``canonical_origin(origin_or_url)`` using ``key_file``."""
    cleaned_key = _normalize_replacement_key(api_key)
    origin = canonical_origin(origin_or_url)
    fernet = _load_fernet(key_file)
    return _encrypt_with_fernet(fernet, cleaned_key, origin)


def decrypt_api_key(
    ciphertext: str,
    expected_origin_or_url: str,
    *,
    key_file: Path | None,
) -> Secret:
    """Decrypt ``ciphertext`` and verify its authenticated binding to ``expected_origin_or_url``."""
    expected_origin = canonical_origin(expected_origin_or_url)
    fernet = _load_fernet(key_file)
    return _decrypt_with_fernet(fernet, ciphertext, expected_origin)


def _row_from_sqlite(row: sqlite3.Row) -> ChatSettingsRow:
    return ChatSettingsRow(
        revision=int(row["revision"]),
        enabled=bool(row["enabled"]),
        fallback_reply=str(row["fallback_reply"]),
        base_url=str(row["base_url"]) if row["base_url"] is not None else None,
        model=str(row["model"]) if row["model"] is not None else None,
        api_key_ciphertext=(
            str(row["api_key_ciphertext"])
            if row["api_key_ciphertext"] is not None
            else None
        ),
        updated_at=str(row["updated_at"]),
    )


def get_chat_settings_revision(conn: sqlite3.Connection) -> int:
    """Return the current monotonic revision of ``chat_settings``."""
    row = conn.execute(
        "SELECT revision FROM chat_settings WHERE id = ?",
        (CHAT_SETTINGS_ROW_ID,),
    ).fetchone()
    if row is None:
        raise ChatSettingsMissingError()
    return int(row["revision"])


def load_chat_settings_row(conn: sqlite3.Connection) -> ChatSettingsRow:
    """Read the singleton ``chat_settings`` row without touching any key file."""
    row = conn.execute(
        "SELECT revision, enabled, fallback_reply, base_url, model, "
        "api_key_ciphertext, updated_at "
        "FROM chat_settings WHERE id = ?",
        (CHAT_SETTINGS_ROW_ID,),
    ).fetchone()
    if row is None:
        raise ChatSettingsMissingError()
    return _row_from_sqlite(row)


def load_chat_settings_view(
    conn: sqlite3.Connection,
    *,
    key_file: Path | None,
) -> ChatSettingsView:
    """Load safe status view for GET/UI without disclosing secrets or blocking on bad key files."""
    row = load_chat_settings_row(conn)
    row_origin = row.canonical_origin

    fernet: Any = None
    key_file_ready = False
    key_file_diag = "ok"
    try:
        fernet = _load_fernet(key_file)
        key_file_ready = True
    except ChatKeyFileError as exc:
        key_file_diag = exc.category

    if row.api_key_ciphertext is None:
        key_status = StoredKeyStatus.NONE
        key_diagnostic = "no_key_stored"
    elif not key_file_ready:
        key_status = StoredKeyStatus.UNREADABLE
        key_diagnostic = key_file_diag
    elif row_origin is None:
        key_status = StoredKeyStatus.UNREADABLE
        key_diagnostic = "origin_missing"
    else:
        try:
            _decrypt_with_fernet(fernet, row.api_key_ciphertext, row_origin)
        except ChatKeyError as exc:
            key_status = StoredKeyStatus.UNREADABLE
            key_diagnostic = exc.category
        else:
            key_status = StoredKeyStatus.CONFIGURED
            key_diagnostic = "ok"

    return ChatSettingsView(
        revision=row.revision,
        enabled=row.enabled,
        fallback_reply=row.fallback_reply,
        base_url=row.base_url,
        canonical_origin=row_origin,
        model=row.model,
        key_status=key_status,
        key_diagnostic=key_diagnostic,
        key_file_ready=key_file_ready,
        updated_at=row.updated_at,
    )


def load_runtime_chat_settings(
    conn: sqlite3.Connection,
    *,
    key_file: Path | None,
) -> ChatRuntimeConfig:
    """Load fresh runtime settings; skip decryption when disabled or keyless, fail closed otherwise."""
    row = load_chat_settings_row(conn)
    if not row.enabled:
        return ChatRuntimeConfig(
            revision=row.revision,
            enabled=False,
            fallback_reply=row.fallback_reply,
            base_url=row.base_url,
            canonical_origin=row.canonical_origin,
            model=row.model,
            api_key=None,
            updated_at=row.updated_at,
        )

    if row.base_url is None or row.model is None:
        raise ChatSettingsValidationError(
            "enabled_requires_provider",
            "Enabled chat settings require both base_url and model.",
        )

    canon_url = canonicalize_base_url(row.base_url)
    origin = canonical_origin(canon_url)
    canon_model = _normalize_optional_model(row.model)
    if canon_model is None:
        raise ChatSettingsValidationError(
            "enabled_requires_provider",
            "Enabled chat settings require a non-empty model.",
        )

    api_key: Secret | None = None
    if row.api_key_ciphertext is not None:
        api_key = decrypt_api_key(row.api_key_ciphertext, origin, key_file=key_file)

    return ChatRuntimeConfig(
        revision=row.revision,
        enabled=True,
        fallback_reply=row.fallback_reply,
        base_url=canon_url,
        canonical_origin=origin,
        model=canon_model,
        api_key=api_key,
        updated_at=row.updated_at,
    )


def prepare_chat_settings_update(
    current: ChatSettingsRow,
    update: ChatSettingsUpdate,
    *,
    key_file: Path | None,
) -> PreparedChatSettingsUpdate:
    """Validate and resolve a candidate update without holding a SQLite write transaction."""
    if isinstance(update.expected_revision, bool) or not isinstance(update.expected_revision, int):
        raise ChatSettingsValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    if update.expected_revision < 0:
        raise ChatSettingsValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    if update.expected_revision != current.revision:
        raise ChatSettingsConflictError(
            expected_revision=update.expected_revision,
            actual_revision=current.revision,
        )
    if not isinstance(update.enabled, bool):
        raise ChatSettingsValidationError("invalid_enabled", "Enabled flag must be a boolean.")
    if not isinstance(update.key_action, KeyAction):
        raise ChatSettingsValidationError("invalid_key_action", "Invalid API key action.")

    fallback_reply = _normalize_fallback_reply(update.fallback_reply)
    new_base_url, new_origin = _normalize_optional_base_url(update.base_url)
    new_model = _normalize_optional_model(update.model)

    raw_submitted_key = _extract_raw_api_key(update.api_key)
    if update.key_action != KeyAction.REPLACE and raw_submitted_key is not None and raw_submitted_key.strip():
        raise ChatSettingsValidationError(
            "invalid_key_action",
            "An API key value may only be provided when replacing the API key.",
        )

    if update.enabled and (new_base_url is None or new_model is None):
        raise ChatSettingsValidationError(
            "enabled_requires_provider",
            "Base URL and model are required when chat is enabled.",
        )

    old_origin = current.canonical_origin
    origin_changed = new_origin != old_origin
    base_url_changed = new_base_url != current.base_url
    model_changed = new_model != current.model
    key_changed = (update.key_action == KeyAction.REPLACE) or (
        update.key_action == KeyAction.CLEAR and current.api_key_ciphertext is not None
    )
    provider_changed = base_url_changed or model_changed or key_changed
    enabling = (not current.enabled) and update.enabled
    disabling = current.enabled and not update.enabled
    has_complete_provider = new_base_url is not None and new_model is not None
    requires_probe = not disabling and (enabling or (provider_changed and has_complete_provider))
    fallback_changed = fallback_reply != current.fallback_reply

    new_ciphertext: str | None
    probe_api_key: Secret | None = None

    if update.key_action == KeyAction.CLEAR:
        new_ciphertext = None
        probe_api_key = None
    elif update.key_action == KeyAction.REPLACE:
        if new_origin is None:
            raise ChatSettingsValidationError(
                "replacement_key_without_base_url",
                "A valid base URL is required to store an API key.",
            )
        if urlsplit(new_origin).scheme == "http":
            raise ChatSettingsValidationError(
                "local_credentials_rejected",
                "HTTP providers require keyless operation.",
            )
        cleaned_key = _normalize_replacement_key(update.api_key)
        fernet = _load_fernet(key_file)
        new_ciphertext = _encrypt_with_fernet(fernet, cleaned_key, new_origin)
        probe_api_key = Secret(cleaned_key)
    else:
        if current.api_key_ciphertext is None:
            new_ciphertext = None
            probe_api_key = None
        else:
            if origin_changed:
                raise ChatSettingsValidationError(
                    "origin_change_requires_key_action",
                    "Changing the provider origin while an API key is stored requires replacing or clearing the API key.",
                )
            if not disabling and (enabling or provider_changed):
                if new_origin is None:
                    raise ChatSettingsValidationError(
                        "retained_key_unreadable",
                        "Stored API key cannot be read; replace or clear it before enabling or changing provider.",
                    )
                try:
                    probe_api_key = decrypt_api_key(
                        current.api_key_ciphertext,
                        new_origin,
                        key_file=key_file,
                    )
                except ChatKeyError:
                    raise ChatSettingsValidationError(
                        "retained_key_unreadable",
                        "Stored API key cannot be read; replace or clear it before enabling or changing provider.",
                    ) from None
                new_ciphertext = current.api_key_ciphertext
            else:
                new_ciphertext = current.api_key_ciphertext
                probe_api_key = None

    return PreparedChatSettingsUpdate(
        expected_revision=update.expected_revision,
        enabled=update.enabled,
        fallback_reply=fallback_reply,
        base_url=new_base_url,
        canonical_origin=new_origin,
        model=new_model,
        key_action=update.key_action,
        api_key_ciphertext=new_ciphertext,
        probe_api_key=probe_api_key,
        requires_probe=requires_probe,
        fallback_changed=fallback_changed,
    )


def commit_chat_settings_update(
    conn: sqlite3.Connection,
    prepared: PreparedChatSettingsUpdate,
    *,
    actor: str,
    now: datetime | None = None,
) -> ChatSettingsRow:
    """Atomically apply ``prepared`` using revision CAS and write a redacted audit entry.

    Every committed update, including a fallback-only edit, bumps ``revision`` by 1,
    which intentionally invalidates any in-flight reply started on an earlier revision.
    """
    clean_actor = _normalize_actor(actor)
    updated_at = _utc_iso(now)

    with transaction(conn):
        cursor = conn.execute(
            "UPDATE chat_settings "
            "SET revision = revision + 1, "
            "    enabled = ?, "
            "    fallback_reply = ?, "
            "    base_url = ?, "
            "    model = ?, "
            "    api_key_ciphertext = ?, "
            "    updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (
                1 if prepared.enabled else 0,
                prepared.fallback_reply,
                prepared.base_url,
                prepared.model,
                prepared.api_key_ciphertext,
                updated_at,
                CHAT_SETTINGS_ROW_ID,
                prepared.expected_revision,
            ),
        )
        if cursor.rowcount == 0:
            row = conn.execute(
                "SELECT revision FROM chat_settings WHERE id = ?",
                (CHAT_SETTINGS_ROW_ID,),
            ).fetchone()
            if row is None:
                raise ChatSettingsMissingError()
            raise ChatSettingsConflictError(
                expected_revision=prepared.expected_revision,
                actual_revision=int(row["revision"]),
            )

        new_revision = prepared.expected_revision + 1
        audit_change = {
            "base_url": prepared.base_url,
            "enabled": prepared.enabled,
            "fallback_changed": prepared.fallback_changed,
            "fallback_length": len(prepared.fallback_reply),
            "has_api_key": prepared.api_key_ciphertext is not None,
            "key_action": prepared.key_action.value,
            "model": prepared.model,
            "revision": new_revision,
        }
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                clean_actor,
                "chat.settings.update",
                "chat_settings",
                json.dumps(audit_change, sort_keys=True),
            ),
        )
        return ChatSettingsRow(
            revision=new_revision,
            enabled=prepared.enabled,
            fallback_reply=prepared.fallback_reply,
            base_url=prepared.base_url,
            model=prepared.model,
            api_key_ciphertext=prepared.api_key_ciphertext,
            updated_at=updated_at,
        )


def update_chat_settings(
    conn: sqlite3.Connection,
    update: ChatSettingsUpdate,
    *,
    key_file: Path | None,
    actor: str,
    now: datetime | None = None,
) -> ChatSettingsRow:
    """Prepare and commit a chat settings update atomically without an external probe."""
    with transaction(conn):
        current = load_chat_settings_row(conn)
        prepared = prepare_chat_settings_update(current, update, key_file=key_file)
        return commit_chat_settings_update(conn, prepared, actor=actor, now=now)


def disable_chat_settings(
    conn: sqlite3.Connection,
    *,
    expected_revision: int,
    actor: str,
    now: datetime | None = None,
) -> ChatSettingsRow:
    """Disable chat via revision CAS without reading the key file or validating provider fields."""
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
        raise ChatSettingsValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    clean_actor = _normalize_actor(actor)
    updated_at = _utc_iso(now)

    with transaction(conn):
        cursor = conn.execute(
            "UPDATE chat_settings "
            "SET revision = revision + 1, "
            "    enabled = 0, "
            "    updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (updated_at, CHAT_SETTINGS_ROW_ID, expected_revision),
        )
        if cursor.rowcount == 0:
            row = conn.execute(
                "SELECT revision FROM chat_settings WHERE id = ?",
                (CHAT_SETTINGS_ROW_ID,),
            ).fetchone()
            if row is None:
                raise ChatSettingsMissingError()
            raise ChatSettingsConflictError(
                expected_revision=expected_revision,
                actual_revision=int(row["revision"]),
            )

        updated_row = load_chat_settings_row(conn)
        audit_change = {
            "base_url": updated_row.base_url,
            "enabled": False,
            "fallback_changed": False,
            "fallback_length": len(updated_row.fallback_reply),
            "has_api_key": updated_row.has_api_key,
            "key_action": KeyAction.RETAIN.value,
            "model": updated_row.model,
            "revision": updated_row.revision,
        }
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                clean_actor,
                "chat.settings.update",
                "chat_settings",
                json.dumps(audit_change, sort_keys=True),
            ),
        )
        return updated_row
