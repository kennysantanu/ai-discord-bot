"""Typed SQLite chat settings storage with revision CAS and origin-bound Fernet keys.

Any committed settings change, including a fallback-only edit, increments the
singleton ``chat_settings.revision`` counter. Callers can compare a captured
revision against ``get_chat_settings_revision`` to suppress stale in-flight
replies; invalidating in-flight replies on fallback-only edits is an intentional
tradeoff for a single monotonic revision check.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import stat
from typing import Any
from urllib.parse import urlsplit

from aibot.core.channels import channel_allowed
from aibot.core.character_cards import CharacterCardRecord, load_character_card_record
from aibot.core.chat_emoji import DEFAULT_ACK_EMOJI, normalize_ack_emoji
from aibot.core.config import Secret
from aibot.core.db import read_transaction, transaction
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
DEFAULT_CONTEXT_TOKENS = 4096
MIN_CONTEXT_TOKENS = 2048
MAX_CONTEXT_TOKENS = 32768
DEFAULT_CONTEXT_MESSAGES = 10
MIN_CONTEXT_MESSAGES = 0
MAX_CONTEXT_MESSAGES = 25
DEFAULT_TOOLS_ENABLED = False
DEFAULT_TOOL_TURN_TIMEOUT_S = 30
MIN_TOOL_TURN_TIMEOUT_S = 17
MAX_TOOL_TURN_TIMEOUT_S = 30
DEFAULT_WEB_SEARCH_TIMEOUT_S = 4
VALID_WEB_SEARCH_TIMEOUTS = frozenset({3, 4})
TOOL_ROUND_TWO_RESERVE_S = 6
MIN_TOOL_FIRST_ROUND_TIMEOUT_S = 8
DEFAULT_TOOL_OUTPUT_BYTES = 2048
MIN_TOOL_OUTPUT_BYTES = 512
MAX_TOOL_OUTPUT_BYTES = 3072
DEFAULT_WEB_SEARCH_MAX_RESULTS = 4
MIN_WEB_SEARCH_MAX_RESULTS = 1
MAX_WEB_SEARCH_MAX_RESULTS = 6
DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE = 12
MIN_WEB_SEARCH_REQUESTS_PER_MINUTE = 1
MAX_WEB_SEARCH_REQUESTS_PER_MINUTE = 30
TOOL_SCHEMA_RESERVE_TOKENS = 256
TOOLS_CONTEXT_FIXED_OVERHEAD = 1048
MIN_TOOLS_REMAINING_CONTEXT_TOKENS = 1024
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


@dataclass(frozen=True, slots=True)
class PrivacySettings:
    privacy_host_location: bool = True
    privacy_email: bool = True
    privacy_government_id: bool = True
    privacy_secrets: bool = True
    privacy_crypto_wallet: bool = True
    privacy_discord_identity: bool = True
    privacy_prompt_leakage: bool = True
    privacy_phone: bool = True
    privacy_street_address: bool = True

    @property
    def enabled(self) -> bool:
        return any(getattr(self, name) for name in PRIVACY_FIELDS)

    @property
    def core_filters_enabled(self) -> bool:
        return any(
            getattr(self, name) for name in PRIVACY_FIELDS
            if name != "privacy_prompt_leakage"
        )


PRIVACY_FIELDS = tuple(PrivacySettings.__dataclass_fields__)

CHAT_BEHAVIOR_TOGGLES = (
    "reply_trigger_enabled",
    "ack_reaction_enabled",
    "typing_indicator_enabled",
)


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
    default_character_id: int | None = None
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    context_messages: int = DEFAULT_CONTEXT_MESSAGES
    tools_enabled: bool = DEFAULT_TOOLS_ENABLED
    tool_turn_timeout_s: int = DEFAULT_TOOL_TURN_TIMEOUT_S
    web_search_timeout_s: int = DEFAULT_WEB_SEARCH_TIMEOUT_S
    tool_output_bytes: int = DEFAULT_TOOL_OUTPUT_BYTES
    web_search_max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    web_search_requests_per_minute: int = DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE
    privacy: PrivacySettings = PrivacySettings()
    reply_trigger_enabled: bool = True
    ack_reaction_enabled: bool = True
    typing_indicator_enabled: bool = True
    ack_emoji: str = DEFAULT_ACK_EMOJI

    @property
    def has_api_key(self) -> bool:
        return self.api_key_ciphertext is not None

    @property
    def tool_first_round_timeout_s(self) -> int:
        return derive_tool_first_round_timeout_s(
            self.tool_turn_timeout_s,
            self.web_search_timeout_s,
        )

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
    default_character_id: int | None = None
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    context_messages: int = DEFAULT_CONTEXT_MESSAGES
    tools_enabled: bool = DEFAULT_TOOLS_ENABLED
    tool_turn_timeout_s: int = DEFAULT_TOOL_TURN_TIMEOUT_S
    web_search_timeout_s: int = DEFAULT_WEB_SEARCH_TIMEOUT_S
    tool_output_bytes: int = DEFAULT_TOOL_OUTPUT_BYTES
    web_search_max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    web_search_requests_per_minute: int = DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE
    privacy: PrivacySettings = PrivacySettings()
    reply_trigger_enabled: bool = True
    ack_reaction_enabled: bool = True
    typing_indicator_enabled: bool = True
    ack_emoji: str = DEFAULT_ACK_EMOJI

    @property
    def has_api_key(self) -> bool:
        return self.key_status != StoredKeyStatus.NONE

    @property
    def tool_first_round_timeout_s(self) -> int:
        return derive_tool_first_round_timeout_s(
            self.tool_turn_timeout_s,
            self.web_search_timeout_s,
        )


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
    default_character_id: int | None = None
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    context_messages: int = DEFAULT_CONTEXT_MESSAGES
    tools_enabled: bool = DEFAULT_TOOLS_ENABLED
    tool_turn_timeout_s: int = DEFAULT_TOOL_TURN_TIMEOUT_S
    web_search_timeout_s: int = DEFAULT_WEB_SEARCH_TIMEOUT_S
    tool_output_bytes: int = DEFAULT_TOOL_OUTPUT_BYTES
    web_search_max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    web_search_requests_per_minute: int = DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE
    privacy: PrivacySettings = PrivacySettings()
    reply_trigger_enabled: bool = True
    ack_reaction_enabled: bool = True
    typing_indicator_enabled: bool = True
    ack_emoji: str = DEFAULT_ACK_EMOJI


@dataclass(frozen=True)
class ChannelOverrideSnapshot:
    """Captured row from ``channel_chat_overrides``.

    Presence of this record means an explicit override row exists:
    - ``character_id is None`` selects the Built-in assistant.
    - ``character_id is int`` selects that character card.
    Absence (``None``) means Inherit from ``chat_settings.default_character_id``.
    """

    guild_id: str
    channel_id: str
    character_id: int | None


@dataclass(frozen=True)
class ChannelOverrideChange:
    """Desired per-channel override update for an allowed channel."""

    guild_id: str
    channel_id: str
    inherit: bool = True
    character_id: int | None = None


@dataclass(frozen=True)
class ChatProfilesUpdate:
    """Candidate assistant profile, context size, recent channel context, and channel override update."""

    expected_revision: int
    default_character_id: int | None
    context_tokens: int
    channel_overrides: tuple[ChannelOverrideChange, ...] = ()
    context_messages: int | None = None


@dataclass(frozen=True)
class ChannelToolRow:
    """Captured opt-in row from ``channel_chat_tools``."""

    guild_id: str
    channel_id: str
    tool_name: str


@dataclass(frozen=True)
class ChannelToolChange:
    """Explicit per-channel tool opt-in toggle submitted for commit."""

    guild_id: str
    channel_id: str
    tool_name: str
    enabled: bool


@dataclass(frozen=True)
class ChatToolsUpdate:
    """Candidate tools settings and per-channel toggle update."""

    expected_revision: int
    tools_enabled: bool
    tool_turn_timeout_s: int
    web_search_timeout_s: int
    tool_output_bytes: int
    web_search_max_results: int
    web_search_requests_per_minute: int
    channel_tools: tuple[ChannelToolChange, ...] = ()


@dataclass(frozen=True)
class MentionSnapshot:
    """Coherent read snapshot for one eligible direct mention."""

    settings: ChatSettingsRow
    override: ChannelOverrideSnapshot | None
    card: CharacterCardRecord | None
    is_thread: bool
    enabled_tools: tuple[str, ...] = ()
    tool_policy_channel_id: str | None = None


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


def _is_zero_byte_regular_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size == 0


def _fsync_directory(directory: Path) -> None:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(directory, dir_flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def ensure_default_chat_key(
    conn: sqlite3.Connection,
    *,
    key_file: Path | None,
    is_default: bool,
) -> bool:
    """Atomically create the default Fernet key file on first panel startup.

    Returns ``True`` when this call created the key file, ``False`` otherwise.
    Never creates an explicit key path, never overwrites an existing non-empty
    file, and refuses to create a replacement when
    ``chat_settings.api_key_ciphertext`` is already populated. A leftover
    zero-byte regular file at the default path is replaced only when
    ``chat_settings.api_key_ciphertext`` is NULL.
    """
    if not is_default or key_file is None:
        return False

    try:
        row = conn.execute(
            "SELECT api_key_ciphertext FROM chat_settings WHERE id = ?",
            (CHAT_SETTINGS_ROW_ID,),
        ).fetchone()
    except sqlite3.OperationalError:
        return False

    if row is None:
        return False

    path = Path(key_file)
    if row["api_key_ciphertext"] is not None:
        if not path.exists():
            logger.warning(
                "default chat key file is missing while an encrypted api key is stored",
                extra={"category": "default_key_missing_with_ciphertext"},
            )
        return False

    try:
        existing_stat = os.lstat(path)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "default chat key generation failed",
            extra={"category": "key_file_create_failed"},
        )
        return False
    else:
        if not (stat.S_ISREG(existing_stat.st_mode) and existing_stat.st_size == 0):
            return False

    if not HAS_CRYPTOGRAPHY or Fernet is None:
        logger.warning(
            "default chat key generation skipped",
            extra={"category": "crypto_unavailable"},
        )
        return False

    key_bytes: bytes = Fernet.generate_key()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    tmp_path: Path | None = None
    fd: int | None = None
    published = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(16):
            candidate = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, flags, 0o600)
                tmp_path = candidate
                break
            except FileExistsError:
                continue
        if fd is None or tmp_path is None:
            raise OSError("could not create temporary key file")

        view = memoryview(key_bytes)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None

        try:
            os.link(tmp_path, path)
            published = True
        except FileExistsError:
            if _is_zero_byte_regular_file(path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                try:
                    os.link(tmp_path, path)
                    published = True
                except FileExistsError:
                    published = False
            else:
                published = False
    except OSError:
        logger.warning(
            "default chat key generation failed",
            extra={"category": "key_file_create_failed"},
        )
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not published:
        return False

    try:
        _fsync_directory(path.parent)
    except OSError:
        logger.warning(
            "default chat key directory fsync failed",
            extra={"category": "key_file_dir_fsync_failed"},
        )

    logger.info("generated default chat key file")
    return True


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
    keys = row.keys()
    raw_default = row["default_character_id"] if "default_character_id" in keys else None
    raw_context = row["context_tokens"] if "context_tokens" in keys else DEFAULT_CONTEXT_TOKENS
    raw_context_messages = (
        row["context_messages"] if "context_messages" in keys else DEFAULT_CONTEXT_MESSAGES
    )
    raw_tools_enabled = row["tools_enabled"] if "tools_enabled" in keys else DEFAULT_TOOLS_ENABLED
    raw_turn_timeout = (
        row["tool_turn_timeout_s"] if "tool_turn_timeout_s" in keys else DEFAULT_TOOL_TURN_TIMEOUT_S
    )
    raw_search_timeout = (
        row["web_search_timeout_s"]
        if "web_search_timeout_s" in keys
        else DEFAULT_WEB_SEARCH_TIMEOUT_S
    )
    raw_output_bytes = (
        row["tool_output_bytes"] if "tool_output_bytes" in keys else DEFAULT_TOOL_OUTPUT_BYTES
    )
    raw_max_results = (
        row["web_search_max_results"]
        if "web_search_max_results" in keys
        else DEFAULT_WEB_SEARCH_MAX_RESULTS
    )
    raw_rpm = (
        row["web_search_requests_per_minute"]
        if "web_search_requests_per_minute" in keys
        else DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE
    )
    return ChatSettingsRow(
        privacy=PrivacySettings(**{name: bool(row[name]) for name in PRIVACY_FIELDS}),
        reply_trigger_enabled=bool(row["reply_trigger_enabled"]),
        ack_reaction_enabled=bool(row["ack_reaction_enabled"]),
        typing_indicator_enabled=bool(row["typing_indicator_enabled"]),
        ack_emoji=row["ack_emoji"],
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
        default_character_id=int(raw_default) if raw_default is not None else None,
        context_tokens=int(raw_context) if raw_context is not None else DEFAULT_CONTEXT_TOKENS,
        context_messages=(
            int(raw_context_messages)
            if raw_context_messages is not None
            else DEFAULT_CONTEXT_MESSAGES
        ),
        tools_enabled=bool(raw_tools_enabled),
        tool_turn_timeout_s=(
            int(raw_turn_timeout) if raw_turn_timeout is not None else DEFAULT_TOOL_TURN_TIMEOUT_S
        ),
        web_search_timeout_s=(
            int(raw_search_timeout)
            if raw_search_timeout is not None
            else DEFAULT_WEB_SEARCH_TIMEOUT_S
        ),
        tool_output_bytes=(
            int(raw_output_bytes) if raw_output_bytes is not None else DEFAULT_TOOL_OUTPUT_BYTES
        ),
        web_search_max_results=(
            int(raw_max_results)
            if raw_max_results is not None
            else DEFAULT_WEB_SEARCH_MAX_RESULTS
        ),
        web_search_requests_per_minute=(
            int(raw_rpm) if raw_rpm is not None else DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE
        ),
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
        "api_key_ciphertext, updated_at, default_character_id, context_tokens, context_messages, "
        "tools_enabled, tool_turn_timeout_s, web_search_timeout_s, tool_output_bytes, "
        "web_search_max_results, web_search_requests_per_minute, "
        "privacy_host_location, privacy_email, privacy_government_id, privacy_secrets, "
        "privacy_crypto_wallet, privacy_discord_identity, privacy_prompt_leakage, "
        "privacy_phone, privacy_street_address, "
        "reply_trigger_enabled, ack_reaction_enabled, typing_indicator_enabled, ack_emoji "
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
        default_character_id=row.default_character_id,
        context_tokens=row.context_tokens,
        context_messages=row.context_messages,
        tools_enabled=row.tools_enabled,
        tool_turn_timeout_s=row.tool_turn_timeout_s,
        web_search_timeout_s=row.web_search_timeout_s,
        tool_output_bytes=row.tool_output_bytes,
        web_search_max_results=row.web_search_max_results,
        web_search_requests_per_minute=row.web_search_requests_per_minute,
        privacy=row.privacy,
        reply_trigger_enabled=row.reply_trigger_enabled,
        ack_reaction_enabled=row.ack_reaction_enabled,
        typing_indicator_enabled=row.typing_indicator_enabled,
        ack_emoji=row.ack_emoji,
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
            default_character_id=row.default_character_id,
            context_tokens=row.context_tokens,
            context_messages=row.context_messages,
            tools_enabled=row.tools_enabled,
            tool_turn_timeout_s=row.tool_turn_timeout_s,
            web_search_timeout_s=row.web_search_timeout_s,
            tool_output_bytes=row.tool_output_bytes,
            web_search_max_results=row.web_search_max_results,
            web_search_requests_per_minute=row.web_search_requests_per_minute,
            privacy=row.privacy,
            reply_trigger_enabled=row.reply_trigger_enabled,
            ack_reaction_enabled=row.ack_reaction_enabled,
            typing_indicator_enabled=row.typing_indicator_enabled,
            ack_emoji=row.ack_emoji,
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
        default_character_id=row.default_character_id,
        context_tokens=row.context_tokens,
        context_messages=row.context_messages,
        tools_enabled=row.tools_enabled,
        tool_turn_timeout_s=row.tool_turn_timeout_s,
        web_search_timeout_s=row.web_search_timeout_s,
        tool_output_bytes=row.tool_output_bytes,
        web_search_max_results=row.web_search_max_results,
        web_search_requests_per_minute=row.web_search_requests_per_minute,
        privacy=row.privacy,
        reply_trigger_enabled=row.reply_trigger_enabled,
        ack_reaction_enabled=row.ack_reaction_enabled,
        typing_indicator_enabled=row.typing_indicator_enabled,
        ack_emoji=row.ack_emoji,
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
        return load_chat_settings_row(conn)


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


def _normalize_context_tokens(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ChatSettingsValidationError(
            "invalid_context_tokens",
            f"Context tokens must be an integer between {MIN_CONTEXT_TOKENS} and {MAX_CONTEXT_TOKENS}.",
        )
    if not (MIN_CONTEXT_TOKENS <= raw <= MAX_CONTEXT_TOKENS):
        raise ChatSettingsValidationError(
            "invalid_context_tokens",
            f"Context tokens must be between {MIN_CONTEXT_TOKENS} and {MAX_CONTEXT_TOKENS}.",
        )
    return raw


def _normalize_context_messages(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ChatSettingsValidationError(
            "invalid_context_messages",
            f"Recent channel context must be an integer between {MIN_CONTEXT_MESSAGES} and {MAX_CONTEXT_MESSAGES}.",
        )
    if not (MIN_CONTEXT_MESSAGES <= raw <= MAX_CONTEXT_MESSAGES):
        raise ChatSettingsValidationError(
            "invalid_context_messages",
            f"Recent channel context must be between {MIN_CONTEXT_MESSAGES} and {MAX_CONTEXT_MESSAGES}.",
        )
    return raw


def _normalize_optional_card_id(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ChatSettingsValidationError(
            "invalid_character_id",
            "Character card ID must be a positive integer or None.",
        )
    return raw


def _normalize_text_id(raw: int | str | None) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped if stripped else None
    return None


def load_channel_chat_override(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str,
    channel_id: int | str,
) -> ChannelOverrideSnapshot | None:
    """Read a channel override row, returning ``None`` when the channel inherits the default."""
    norm_guild = _normalize_text_id(guild_id)
    norm_channel = _normalize_text_id(channel_id)
    if norm_guild is None or norm_channel is None:
        return None
    row = conn.execute(
        "SELECT guild_id, channel_id, character_id "
        "FROM channel_chat_overrides WHERE guild_id = ? AND channel_id = ?",
        (norm_guild, norm_channel),
    ).fetchone()
    if row is None:
        return None
    raw_cid = row["character_id"]
    return ChannelOverrideSnapshot(
        guild_id=str(row["guild_id"]),
        channel_id=str(row["channel_id"]),
        character_id=int(raw_cid) if raw_cid is not None else None,
    )


def list_channel_chat_overrides(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str | None = None,
) -> list[ChannelOverrideSnapshot]:
    """List explicit per-channel assistant overrides ordered by guild and channel."""
    if guild_id is not None:
        norm_guild = _normalize_text_id(guild_id)
        if norm_guild is None:
            return []
        rows = conn.execute(
            "SELECT guild_id, channel_id, character_id "
            "FROM channel_chat_overrides WHERE guild_id = ? "
            "ORDER BY channel_id",
            (norm_guild,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT guild_id, channel_id, character_id "
            "FROM channel_chat_overrides ORDER BY guild_id, channel_id"
        ).fetchall()
    return [
        ChannelOverrideSnapshot(
            guild_id=str(row["guild_id"]),
            channel_id=str(row["channel_id"]),
            character_id=int(row["character_id"]) if row["character_id"] is not None else None,
        )
        for row in rows
    ]


def update_chat_profiles(
    conn: sqlite3.Connection,
    update: ChatProfilesUpdate,
    *,
    actor: str,
    now: datetime | None = None,
    require_catalog: bool = False,
) -> ChatSettingsRow:
    """Atomically update default assistant, context_tokens, and channel overrides via revision CAS.

    Never reads the encryption key file, validates provider fields, or probes the provider.
    """
    if isinstance(update.expected_revision, bool) or not isinstance(update.expected_revision, int) or update.expected_revision < 0:
        raise ChatSettingsValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    default_character_id = _normalize_optional_card_id(update.default_character_id)
    context_tokens = _normalize_context_tokens(update.context_tokens)
    explicit_context_messages = (
        _normalize_context_messages(update.context_messages)
        if update.context_messages is not None
        else None
    )
    clean_actor = _normalize_actor(actor)
    updated_at = _utc_iso(now)

    normalized_overrides: list[ChannelOverrideChange] = []
    seen_channels: set[tuple[str, str]] = set()
    for change in update.channel_overrides:
        if not isinstance(change, ChannelOverrideChange):
            raise ChatSettingsValidationError(
                "invalid_override",
                "Channel override entry is invalid.",
            )
        norm_guild = _normalize_text_id(change.guild_id)
        norm_channel = _normalize_text_id(change.channel_id)
        if norm_guild is None or norm_channel is None:
            raise ChatSettingsValidationError(
                "invalid_override",
                "Channel override guild_id and channel_id must be non-empty.",
            )
        if not isinstance(change.inherit, bool):
            raise ChatSettingsValidationError(
                "invalid_override",
                "Channel override inherit flag must be a boolean.",
            )
        card_id = None if change.inherit else _normalize_optional_card_id(change.character_id)
        key = (norm_guild, norm_channel)
        if key in seen_channels:
            raise ChatSettingsValidationError(
                "duplicate_override",
                "Duplicate channel override in update.",
            )
        seen_channels.add(key)
        normalized_overrides.append(
            ChannelOverrideChange(
                guild_id=norm_guild,
                channel_id=norm_channel,
                inherit=change.inherit,
                character_id=card_id,
            )
        )

    with transaction(conn):
        current = load_chat_settings_row(conn)
        if current.revision != update.expected_revision:
            raise ChatSettingsConflictError(
                expected_revision=update.expected_revision,
                actual_revision=current.revision,
            )

        validate_tools_context_budget(
            context_tokens=context_tokens,
            tool_output_bytes=current.tool_output_bytes,
            tools_enabled=current.tools_enabled,
        )

        referenced_card_ids: set[int] = set()
        if default_character_id is not None:
            referenced_card_ids.add(default_character_id)
        for change in normalized_overrides:
            if not change.inherit and change.character_id is not None:
                referenced_card_ids.add(change.character_id)

        for card_id in sorted(referenced_card_ids):
            exists = conn.execute(
                "SELECT 1 FROM character_cards WHERE id = ?",
                (card_id,),
            ).fetchone()
            if exists is None:
                raise ChatSettingsValidationError(
                    "invalid_character_id",
                    f"Character card {card_id} does not exist.",
                )

        for change in normalized_overrides:
            allowed = conn.execute(
                "SELECT 1 FROM channel_allowlist WHERE guild_id = ? AND channel_id = ?",
                (change.guild_id, change.channel_id),
            ).fetchone()
            if allowed is None:
                raise ChatSettingsValidationError(
                    "channel_not_allowed",
                    "Channel overrides require an allowed channel.",
                )
            if require_catalog:
                catalogued = conn.execute(
                    "SELECT 1 FROM guild_channels WHERE guild_id = ? AND channel_id = ?",
                    (change.guild_id, change.channel_id),
                ).fetchone()
                if catalogued is None:
                    raise ChatSettingsValidationError(
                        "channel_not_catalogued",
                        "Channel overrides require a catalogued channel.",
                    )

        context_messages = (
            explicit_context_messages
            if explicit_context_messages is not None
            else current.context_messages
        )

        cursor = conn.execute(
            "UPDATE chat_settings "
            "SET revision = revision + 1, "
            "    default_character_id = ?, "
            "    context_tokens = ?, "
            "    context_messages = ?, "
            "    updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (
                default_character_id,
                context_tokens,
                context_messages,
                updated_at,
                CHAT_SETTINGS_ROW_ID,
                update.expected_revision,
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
                expected_revision=update.expected_revision,
                actual_revision=int(row["revision"]),
            )

        for change in normalized_overrides:
            if change.inherit:
                conn.execute(
                    "DELETE FROM channel_chat_overrides WHERE guild_id = ? AND channel_id = ?",
                    (change.guild_id, change.channel_id),
                )
            else:
                conn.execute(
                    "INSERT INTO channel_chat_overrides (guild_id, channel_id, character_id) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(guild_id, channel_id) DO UPDATE SET character_id = excluded.character_id",
                    (change.guild_id, change.channel_id, change.character_id),
                )

        updated_row = load_chat_settings_row(conn)
        override_total = conn.execute(
            "SELECT COUNT(*) FROM channel_chat_overrides"
        ).fetchone()[0]
        audit_change = {
            "context_messages": updated_row.context_messages,
            "context_tokens": updated_row.context_tokens,
            "default_character_id": updated_row.default_character_id,
            "override_count": int(override_total),
            "overrides_submitted": len(normalized_overrides),
            "revision": updated_row.revision,
        }
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                clean_actor,
                "chat.profiles.update",
                "chat_settings",
                json.dumps(audit_change, sort_keys=True),
            ),
        )
        return updated_row


def derive_tool_first_round_timeout_s(
    tool_turn_timeout_s: int,
    web_search_timeout_s: int,
) -> int:
    """Derive the round-one provider cap preserving the 6-second round-two reserve."""
    return tool_turn_timeout_s - web_search_timeout_s - TOOL_ROUND_TWO_RESERVE_S


def validate_tools_context_budget(
    *,
    context_tokens: int,
    tool_output_bytes: int,
    tools_enabled: bool,
) -> None:
    """Reject tool-enabled settings whose remaining prompt budget falls below 1,024 tokens."""
    if not tools_enabled:
        return
    remaining = (
        context_tokens
        - TOOLS_CONTEXT_FIXED_OVERHEAD
        - math.ceil(tool_output_bytes / 2)
        - TOOL_SCHEMA_RESERVE_TOKENS
    )
    if remaining < MIN_TOOLS_REMAINING_CONTEXT_TOKENS:
        min_required = (
            MIN_TOOLS_REMAINING_CONTEXT_TOKENS
            + TOOLS_CONTEXT_FIXED_OVERHEAD
            + math.ceil(tool_output_bytes / 2)
            + TOOL_SCHEMA_RESERVE_TOKENS
        )
        raise ChatSettingsValidationError(
            "insufficient_context_for_tools",
            f"Model context size must be at least {min_required} tokens when tools are enabled "
            f"with a {tool_output_bytes}-byte tool output cap.",
        )


def _normalize_tool_timeouts(raw_turn: Any, raw_search: Any) -> tuple[int, int]:
    if isinstance(raw_search, bool) or not isinstance(raw_search, int):
        raise ChatSettingsValidationError(
            "invalid_web_search_timeout",
            "Web search timeout must be 3 or 4 seconds.",
        )
    if raw_search not in VALID_WEB_SEARCH_TIMEOUTS:
        raise ChatSettingsValidationError(
            "invalid_web_search_timeout",
            "Web search timeout must be 3 or 4 seconds.",
        )
    if isinstance(raw_turn, bool) or not isinstance(raw_turn, int):
        raise ChatSettingsValidationError(
            "invalid_tool_turn_timeout",
            f"Tool turn timeout must be an integer between {MIN_TOOL_TURN_TIMEOUT_S} and {MAX_TOOL_TURN_TIMEOUT_S} seconds.",
        )
    if not (MIN_TOOL_TURN_TIMEOUT_S <= raw_turn <= MAX_TOOL_TURN_TIMEOUT_S):
        raise ChatSettingsValidationError(
            "invalid_tool_turn_timeout",
            f"Tool turn timeout must be between {MIN_TOOL_TURN_TIMEOUT_S} and {MAX_TOOL_TURN_TIMEOUT_S} seconds.",
        )
    first_round = derive_tool_first_round_timeout_s(raw_turn, raw_search)
    if first_round < MIN_TOOL_FIRST_ROUND_TIMEOUT_S:
        min_turn = raw_search + TOOL_ROUND_TWO_RESERVE_S + MIN_TOOL_FIRST_ROUND_TIMEOUT_S
        raise ChatSettingsValidationError(
            "invalid_tool_timeout_combination",
            f"Tool turn timeout must be at least {min_turn} seconds for a {raw_search}-second search timeout.",
        )
    return raw_turn, raw_search


def _normalize_tool_output_bytes(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ChatSettingsValidationError(
            "invalid_tool_output_bytes",
            f"Tool output cap must be an integer between {MIN_TOOL_OUTPUT_BYTES} and {MAX_TOOL_OUTPUT_BYTES} bytes.",
        )
    if not (MIN_TOOL_OUTPUT_BYTES <= raw <= MAX_TOOL_OUTPUT_BYTES):
        raise ChatSettingsValidationError(
            "invalid_tool_output_bytes",
            f"Tool output cap must be between {MIN_TOOL_OUTPUT_BYTES} and {MAX_TOOL_OUTPUT_BYTES} bytes.",
        )
    return raw


def _normalize_web_search_max_results(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ChatSettingsValidationError(
            "invalid_web_search_max_results",
            f"Web search max results must be an integer between {MIN_WEB_SEARCH_MAX_RESULTS} and {MAX_WEB_SEARCH_MAX_RESULTS}.",
        )
    if not (MIN_WEB_SEARCH_MAX_RESULTS <= raw <= MAX_WEB_SEARCH_MAX_RESULTS):
        raise ChatSettingsValidationError(
            "invalid_web_search_max_results",
            f"Web search max results must be between {MIN_WEB_SEARCH_MAX_RESULTS} and {MAX_WEB_SEARCH_MAX_RESULTS}.",
        )
    return raw


def _normalize_web_search_rpm(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ChatSettingsValidationError(
            "invalid_web_search_rpm",
            f"Web search rate limit must be an integer between {MIN_WEB_SEARCH_REQUESTS_PER_MINUTE} and {MAX_WEB_SEARCH_REQUESTS_PER_MINUTE} requests per minute.",
        )
    if not (MIN_WEB_SEARCH_REQUESTS_PER_MINUTE <= raw <= MAX_WEB_SEARCH_REQUESTS_PER_MINUTE):
        raise ChatSettingsValidationError(
            "invalid_web_search_rpm",
            f"Web search rate limit must be between {MIN_WEB_SEARCH_REQUESTS_PER_MINUTE} and {MAX_WEB_SEARCH_REQUESTS_PER_MINUTE} requests per minute.",
        )
    return raw


def list_channel_chat_tools(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str | None = None,
) -> list[ChannelToolRow]:
    """List saved per-channel tool opt-in rows ordered by guild, channel, and tool name."""
    if guild_id is not None:
        norm_guild = _normalize_text_id(guild_id)
        if norm_guild is None:
            return []
        rows = conn.execute(
            "SELECT guild_id, channel_id, tool_name "
            "FROM channel_chat_tools WHERE guild_id = ? "
            "ORDER BY channel_id, tool_name",
            (norm_guild,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT guild_id, channel_id, tool_name "
            "FROM channel_chat_tools ORDER BY guild_id, channel_id, tool_name"
        ).fetchall()
    return [
        ChannelToolRow(
            guild_id=str(row["guild_id"]),
            channel_id=str(row["channel_id"]),
            tool_name=str(row["tool_name"]),
        )
        for row in rows
    ]


def update_chat_tools(
    conn: sqlite3.Connection,
    update: ChatToolsUpdate,
    *,
    registered_tools: Collection[str],
    actor: str,
    now: datetime | None = None,
    require_catalog_for_enable: bool = True,
) -> ChatSettingsRow:
    """Atomically update chat tool budgets and explicit per-channel tool toggles via revision CAS.

    Preserves ``base_url``, ``model``, and ``api_key_ciphertext`` untouched and performs zero
    provider probes or search requests.
    """
    if isinstance(update.expected_revision, bool) or not isinstance(update.expected_revision, int) or update.expected_revision < 0:
        raise ChatSettingsValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    if not isinstance(update.tools_enabled, bool):
        raise ChatSettingsValidationError(
            "invalid_tools_enabled",
            "Tools enabled flag must be a boolean.",
        )
    tool_turn_timeout_s, web_search_timeout_s = _normalize_tool_timeouts(
        update.tool_turn_timeout_s,
        update.web_search_timeout_s,
    )
    tool_output_bytes = _normalize_tool_output_bytes(update.tool_output_bytes)
    web_search_max_results = _normalize_web_search_max_results(update.web_search_max_results)
    web_search_rpm = _normalize_web_search_rpm(update.web_search_requests_per_minute)
    clean_actor = _normalize_actor(actor)
    updated_at = _utc_iso(now)

    allowed_tool_names = frozenset(registered_tools)
    normalized_changes: list[ChannelToolChange] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for change in update.channel_tools:
        if not isinstance(change, ChannelToolChange):
            raise ChatSettingsValidationError(
                "invalid_channel_tool",
                "Channel tool toggle entry is invalid.",
            )
        norm_guild = _normalize_text_id(change.guild_id)
        norm_channel = _normalize_text_id(change.channel_id)
        if norm_guild is None or norm_channel is None:
            raise ChatSettingsValidationError(
                "invalid_channel_tool",
                "Channel tool guild_id and channel_id must be non-empty.",
            )
        if not isinstance(change.tool_name, str) or change.tool_name not in allowed_tool_names:
            raise ChatSettingsValidationError(
                "unknown_tool",
                "Unknown tool name.",
            )
        if not isinstance(change.enabled, bool):
            raise ChatSettingsValidationError(
                "invalid_channel_tool",
                "Channel tool toggle value must be a boolean.",
            )
        key = (norm_guild, norm_channel, change.tool_name)
        if key in seen_pairs:
            raise ChatSettingsValidationError(
                "duplicate_channel_tool",
                "Duplicate channel tool toggle in update.",
            )
        seen_pairs.add(key)
        normalized_changes.append(
            ChannelToolChange(
                guild_id=norm_guild,
                channel_id=norm_channel,
                tool_name=change.tool_name,
                enabled=change.enabled,
            )
        )

    with transaction(conn):
        current = load_chat_settings_row(conn)
        if current.revision != update.expected_revision:
            raise ChatSettingsConflictError(
                expected_revision=update.expected_revision,
                actual_revision=current.revision,
            )

        validate_tools_context_budget(
            context_tokens=current.context_tokens,
            tool_output_bytes=tool_output_bytes,
            tools_enabled=update.tools_enabled,
        )

        existing_states: dict[tuple[str, str, str], bool] = {}
        for change in normalized_changes:
            allowed = conn.execute(
                "SELECT 1 FROM channel_allowlist WHERE guild_id = ? AND channel_id = ?",
                (change.guild_id, change.channel_id),
            ).fetchone()
            if allowed is None:
                raise ChatSettingsValidationError(
                    "channel_not_allowed",
                    "Channel tool toggles require an allowed channel.",
                )
            existing_row = conn.execute(
                "SELECT 1 FROM channel_chat_tools "
                "WHERE guild_id = ? AND channel_id = ? AND tool_name = ?",
                (change.guild_id, change.channel_id, change.tool_name),
            ).fetchone()
            has_existing = existing_row is not None
            existing_states[(change.guild_id, change.channel_id, change.tool_name)] = has_existing
            if require_catalog_for_enable:
                catalogued = conn.execute(
                    "SELECT 1 FROM guild_channels WHERE guild_id = ? AND channel_id = ?",
                    (change.guild_id, change.channel_id),
                ).fetchone()
                if catalogued is None:
                    if change.enabled or not has_existing:
                        raise ChatSettingsValidationError(
                            "channel_not_catalogued",
                            "Enabling a tool requires a catalogued channel.",
                        )

        cursor = conn.execute(
            "UPDATE chat_settings "
            "SET revision = revision + 1, "
            "    tools_enabled = ?, "
            "    tool_turn_timeout_s = ?, "
            "    web_search_timeout_s = ?, "
            "    tool_output_bytes = ?, "
            "    web_search_max_results = ?, "
            "    web_search_requests_per_minute = ?, "
            "    updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (
                1 if update.tools_enabled else 0,
                tool_turn_timeout_s,
                web_search_timeout_s,
                tool_output_bytes,
                web_search_max_results,
                web_search_rpm,
                updated_at,
                CHAT_SETTINGS_ROW_ID,
                update.expected_revision,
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
                expected_revision=update.expected_revision,
                actual_revision=int(row["revision"]),
            )

        toggled_audit: list[dict[str, Any]] = []
        for change in normalized_changes:
            was_enabled = existing_states[(change.guild_id, change.channel_id, change.tool_name)]
            if change.enabled:
                conn.execute(
                    "INSERT OR IGNORE INTO channel_chat_tools (guild_id, channel_id, tool_name) "
                    "VALUES (?, ?, ?)",
                    (change.guild_id, change.channel_id, change.tool_name),
                )
            else:
                conn.execute(
                    "DELETE FROM channel_chat_tools "
                    "WHERE guild_id = ? AND channel_id = ? AND tool_name = ?",
                    (change.guild_id, change.channel_id, change.tool_name),
                )
            if was_enabled != change.enabled:
                toggled_audit.append(
                    {
                        "after": change.enabled,
                        "before": was_enabled,
                        "channel_id": change.channel_id,
                        "guild_id": change.guild_id,
                        "tool_name": change.tool_name,
                    }
                )

        updated_row = load_chat_settings_row(conn)
        changed_fields: dict[str, dict[str, Any]] = {}
        for field_name in (
            "tools_enabled",
            "tool_turn_timeout_s",
            "web_search_timeout_s",
            "tool_output_bytes",
            "web_search_max_results",
            "web_search_requests_per_minute",
        ):
            before_val = getattr(current, field_name)
            after_val = getattr(updated_row, field_name)
            if before_val != after_val:
                changed_fields[field_name] = {"after": after_val, "before": before_val}

        toggled_audit.sort(
            key=lambda item: (item["guild_id"], item["channel_id"], item["tool_name"])
        )
        audit_change = {
            "changed_fields": changed_fields,
            "channel_tool_toggles": toggled_audit,
            "revision": updated_row.revision,
            "tool_output_bytes": updated_row.tool_output_bytes,
            "tool_turn_timeout_s": updated_row.tool_turn_timeout_s,
            "tools_enabled": updated_row.tools_enabled,
            "web_search_max_results": updated_row.web_search_max_results,
            "web_search_requests_per_minute": updated_row.web_search_requests_per_minute,
            "web_search_timeout_s": updated_row.web_search_timeout_s,
        }
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                clean_actor,
                "chat.tools.update",
                "chat_settings",
                json.dumps(audit_change, sort_keys=True),
            ),
        )
        return updated_row


def update_chat_privacy(
    conn: sqlite3.Connection,
    privacy: PrivacySettings,
    *,
    expected_revision: int,
    actor: str,
) -> ChatSettingsRow:
    if type(expected_revision) is not int or not 0 <= expected_revision <= 2**63 - 1:
        raise ChatSettingsValidationError("invalid_revision", "Invalid settings revision.")
    values = {name: getattr(privacy, name) for name in PRIVACY_FIELDS}
    if any(type(value) is not bool for value in values.values()):
        raise ChatSettingsValidationError("invalid_privacy", "Invalid privacy settings.")

    with transaction(conn):
        current = load_chat_settings_row(conn)
        if current.revision != expected_revision:
            raise ChatSettingsConflictError(
                expected_revision=expected_revision,
                actual_revision=current.revision,
            )
        changed = {
            name: {"before": getattr(current.privacy, name), "after": value}
            for name, value in values.items()
            if getattr(current.privacy, name) != value
        }
        if not changed:
            return current

        updated_at = _utc_iso()
        assignments = ", ".join(f"{name} = ?" for name in changed)
        cursor = conn.execute(
            f"UPDATE chat_settings SET {assignments}, revision = revision + 1, updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (*(values[name] for name in changed), updated_at, CHAT_SETTINGS_ROW_ID, expected_revision),
        )
        if cursor.rowcount != 1:
            raise ChatSettingsConflictError(
                expected_revision=expected_revision,
                actual_revision=get_chat_settings_revision(conn),
            )
        updated = load_chat_settings_row(conn)
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                _normalize_actor(actor),
                "chat.privacy.update",
                "chat_settings",
                json.dumps({"changed_fields": changed, "revision": updated.revision}, sort_keys=True),
            ),
        )
        return updated


def update_chat_behavior(
    conn: sqlite3.Connection,
    *,
    expected_revision: int,
    actor: str,
    reply_trigger_enabled: bool,
    ack_reaction_enabled: bool,
    typing_indicator_enabled: bool,
    ack_emoji: str,
) -> ChatSettingsRow:
    if type(expected_revision) is not int or not 0 <= expected_revision <= 2**63 - 1:
        raise ChatSettingsValidationError("invalid_revision", "Invalid settings revision.")
    toggles = {
        "reply_trigger_enabled": reply_trigger_enabled,
        "ack_reaction_enabled": ack_reaction_enabled,
        "typing_indicator_enabled": typing_indicator_enabled,
    }
    for name, value in toggles.items():
        if type(value) is not bool:
            raise ChatSettingsValidationError(name, "Choose On or Off.")
    try:
        emoji = normalize_ack_emoji(ack_emoji)
    except ValueError as exc:
        raise ChatSettingsValidationError("ack_emoji", str(exc)) from None

    with transaction(conn):
        current = load_chat_settings_row(conn)
        if current.revision != expected_revision:
            raise ChatSettingsConflictError(
                expected_revision=expected_revision,
                actual_revision=current.revision,
            )
        values = {**toggles, "ack_emoji": emoji}
        changed = {
            name: {"before": getattr(current, name), "after": value}
            for name, value in values.items()
            if getattr(current, name) != value
        }
        if not changed:
            return current

        updated_at = _utc_iso()
        cursor = conn.execute(
            "UPDATE chat_settings SET reply_trigger_enabled = ?, ack_reaction_enabled = ?, "
            "typing_indicator_enabled = ?, ack_emoji = ?, revision = revision + 1, updated_at = ? "
            "WHERE id = ? AND revision = ?",
            (reply_trigger_enabled, ack_reaction_enabled, typing_indicator_enabled, emoji,
             updated_at, CHAT_SETTINGS_ROW_ID, expected_revision),
        )
        if cursor.rowcount != 1:
            raise ChatSettingsConflictError(
                expected_revision=expected_revision,
                actual_revision=get_chat_settings_revision(conn),
            )
        updated = load_chat_settings_row(conn)
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                updated_at,
                _normalize_actor(actor),
                "chat.behavior.update",
                "chat_settings",
                json.dumps({"changed_fields": changed, "revision": updated.revision}, sort_keys=True),
            ),
        )
        return updated


def _load_card_snapshot_uncounted(
    conn: sqlite3.Connection,
    card_id: int,
) -> CharacterCardRecord | None:
    return load_character_card_record(conn, card_id, include_assignments=False)


def _read_effective_channel_tools(
    conn: sqlite3.Connection,
    *,
    norm_guild: str,
    norm_channel: str,
    norm_parent: str | None,
    is_thread: bool,
) -> tuple[tuple[str, ...], str | None]:
    """Read effective tool opt-ins inside an active transaction.

    Threads inherit tool policy only from an allowed parent channel.
    """
    if is_thread:
        assert norm_parent is not None
        parent_allowed = conn.execute(
            "SELECT 1 FROM channel_allowlist WHERE guild_id = ? AND channel_id = ?",
            (norm_guild, norm_parent),
        ).fetchone()
        if parent_allowed is None:
            return (), None
        policy_channel_id = norm_parent
    else:
        policy_channel_id = norm_channel

    rows = conn.execute(
        "SELECT tool_name FROM channel_chat_tools "
        "WHERE guild_id = ? AND channel_id = ? "
        "ORDER BY tool_name",
        (norm_guild, policy_channel_id),
    ).fetchall()
    return tuple(str(r["tool_name"]) for r in rows), policy_channel_id


def capture_mention_snapshot(
    conn: sqlite3.Connection,
    *,
    guild_id: int | str | None,
    channel_id: int | str | None,
    parent_id: int | str | None = None,
) -> MentionSnapshot | None:
    """Read eligibility, settings, applicable override, selected card, and effective tools in one deferred snapshot.

    Checks allowlist eligibility first inside the deferred transaction. Returns ``None``
    when the channel/thread is not eligible. Ends the read transaction before returning.
    """
    norm_guild = _normalize_text_id(guild_id)
    norm_channel = _normalize_text_id(channel_id)
    norm_parent = _normalize_text_id(parent_id)
    if norm_guild is None or norm_channel is None:
        return None

    is_thread = norm_parent is not None and norm_parent != norm_channel
    override_channel_id = norm_parent if is_thread else norm_channel

    with read_transaction(conn):
        if not channel_allowed(
            conn,
            guild_id=norm_guild,
            channel_id=norm_channel,
            parent_id=norm_parent,
        ):
            return None

        settings = load_chat_settings_row(conn)
        override = load_channel_chat_override(
            conn,
            guild_id=norm_guild,
            channel_id=override_channel_id,
        )
        selected_card_id = (
            override.character_id
            if override is not None
            else settings.default_character_id
        )
        card = (
            _load_card_snapshot_uncounted(conn, selected_card_id)
            if selected_card_id is not None
            else None
        )
        if settings.tools_enabled:
            enabled_tools, policy_channel_id = _read_effective_channel_tools(
                conn,
                norm_guild=norm_guild,
                norm_channel=norm_channel,
                norm_parent=norm_parent,
                is_thread=is_thread,
            )
        else:
            enabled_tools, policy_channel_id = (), None
        return MentionSnapshot(
            settings=settings,
            override=override,
            card=card,
            is_thread=is_thread,
            enabled_tools=enabled_tools,
            tool_policy_channel_id=policy_channel_id,
        )


def check_tool_turn_freshness(
    conn: sqlite3.Connection,
    *,
    expected_revision: int,
    guild_id: int | str | None,
    channel_id: int | str | None,
    parent_id: int | str | None = None,
    required_tools: Collection[str] = (),
) -> bool:
    """Verify revision, enabled chat, master tool switch, channel eligibility, and tool opt-ins.

    Runs in one short deferred read transaction and releases it before returning.
    """
    norm_guild = _normalize_text_id(guild_id)
    norm_channel = _normalize_text_id(channel_id)
    norm_parent = _normalize_text_id(parent_id)
    if norm_guild is None or norm_channel is None:
        return False

    is_thread = norm_parent is not None and norm_parent != norm_channel
    required = frozenset(required_tools)

    try:
        with read_transaction(conn):
            row = conn.execute(
                "SELECT revision, enabled, tools_enabled FROM chat_settings WHERE id = ?",
                (CHAT_SETTINGS_ROW_ID,),
            ).fetchone()
            if row is None:
                return False
            if int(row["revision"]) != expected_revision:
                return False
            if not bool(row["enabled"]) or not bool(row["tools_enabled"]):
                return False
            if not channel_allowed(
                conn,
                guild_id=norm_guild,
                channel_id=norm_channel,
                parent_id=norm_parent,
            ):
                return False
            enabled_tools, policy_channel_id = _read_effective_channel_tools(
                conn,
                norm_guild=norm_guild,
                norm_channel=norm_channel,
                norm_parent=norm_parent,
                is_thread=is_thread,
            )
            if policy_channel_id is None:
                return False
            if required and not required.issubset(enabled_tools):
                return False
            return True
    except sqlite3.Error:
        return False
