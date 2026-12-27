"""Typed configuration loading."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hmac
import ipaddress
import os
from pathlib import Path
from urllib.parse import urlsplit

from aibot.core.logging import get_logger

logger = get_logger(__name__)

VALID_ENVS = frozenset({"dev", "prod", "test"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigError(ValueError):
    """Raised when configuration values are missing or invalid."""


class Secret:
    """Redacted string wrapper for sensitive configuration values."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        """Return the underlying secret string."""
        return self._value

    def __repr__(self) -> str:
        return "Secret(***)"

    def __str__(self) -> str:
        return "***"

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Secret):
            return hmac.compare_digest(
                self._value.encode("utf-8"),
                other._value.encode("utf-8"),
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)


@dataclass(frozen=True)
class Config:
    env: str
    db_path: Path
    guild_id: int | None
    discord_token: Secret | None = field(repr=False)
    log_level: str
    panel_host: str = "127.0.0.1"
    panel_port: int = 8080
    session_secret: Secret | None = field(default=None, repr=False)
    chat_key_file: Path | None = None
    chat_local_origin: str | None = None
    chat_local_ip: str | None = None
    chat_key_file_is_default: bool = False
    searxng_origin: str | None = None
    privacy_host_ips: frozenset[str] = field(default_factory=frozenset, repr=False)
    reaction_roles_member_intent: bool = False
    panel_address: str = "127.0.0.1"

    @property
    def panel_tls(self) -> bool:
        """Return True when the configured panel address is non-loopback and requires HTTPS."""
        if self.panel_address.lower() == "localhost":
            return False
        addr_text = self.panel_address
        if addr_text.startswith("[") and addr_text.endswith("]"):
            addr_text = addr_text[1:-1]
        try:
            return not ipaddress.ip_address(addr_text).is_loopback
        except ValueError:
            return True


def _parse_panel_address(raw_address: str | None) -> str:
    if not raw_address:
        return "127.0.0.1"
    if raw_address.lower() == "localhost":
        return "localhost"
    if "%" in raw_address:
        raise ConfigError(
            f"AIBOT_PANEL_ADDRESS must not include a scope ID, got {raw_address!r}"
        )
    if raw_address.startswith("[") or raw_address.endswith("]"):
        if not (raw_address.startswith("[") and raw_address.endswith("]")):
            raise ConfigError(
                f"AIBOT_PANEL_ADDRESS must be localhost or a valid IP address, got {raw_address!r}"
            )
        inner = raw_address[1:-1]
        try:
            addr = ipaddress.IPv6Address(inner)
        except ValueError as exc:
            raise ConfigError(
                f"AIBOT_PANEL_ADDRESS must be localhost or a valid IP address, got {raw_address!r}"
            ) from exc
        return addr.compressed
    try:
        addr = ipaddress.ip_address(raw_address)
    except ValueError as exc:
        raise ConfigError(
            f"AIBOT_PANEL_ADDRESS must be localhost or a valid IP address, got {raw_address!r}"
        ) from exc
    return addr.compressed


def canonical_privacy_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return str(address.ipv4_mapped)
    return address.compressed.split("%", 1)[0]


def _get_stripped(source: Mapping[str, str], key: str) -> str | None:
    if key not in source:
        return None
    return source[key].strip()


def _parse_chat_local_policy(
    raw_origin: str | None,
    raw_ip: str | None,
) -> tuple[str | None, str | None]:
    origin_text = raw_origin or ""
    ip_text = raw_ip or ""
    if not origin_text and not ip_text:
        return None, None
    if not origin_text or not ip_text:
        raise ConfigError(
            "AIBOT_CHAT_LOCAL_ORIGIN and AIBOT_CHAT_LOCAL_IP must both be set together"
        )

    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in origin_text):
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must not contain whitespace or control characters")
    if "?" in origin_text or "#" in origin_text:
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must not contain query or fragment")

    try:
        parsed = urlsplit(origin_text)
    except ValueError:
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid host") from None
    if parsed.scheme.lower() != "http":
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must use the http scheme")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must not contain userinfo")
    if parsed.path not in ("", "/"):
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must not contain a path")

    raw_host = parsed.hostname
    if (
        not raw_host
        or not parsed.netloc.isascii()
        or "%" in raw_host
        or raw_host.endswith(".")
        or parsed.netloc.endswith(":")
    ):
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid host")

    try:
        port = parsed.port if parsed.port is not None else 80
    except ValueError as exc:
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid port") from exc
    if not 1 <= port <= 65535:
        raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN port must be in 1-65535")

    try:
        expected_ip = ipaddress.ip_address(ip_text)
    except ValueError as exc:
        raise ConfigError(f"AIBOT_CHAT_LOCAL_IP must be a valid IP address, got {ip_text!r}") from exc
    if isinstance(expected_ip, ipaddress.IPv6Address) and expected_ip.ipv4_mapped is not None:
        raise ConfigError("AIBOT_CHAT_LOCAL_IP must not be an IPv4-mapped IPv6 address")

    try:
        host_ip = ipaddress.ip_address(raw_host)
    except ValueError:
        host_ip = None

    if host_ip is not None:
        if isinstance(host_ip, ipaddress.IPv6Address) and host_ip.ipv4_mapped is not None:
            raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN must not use an IPv4-mapped IPv6 address")
        if host_ip != expected_ip:
            raise ConfigError(
                "AIBOT_CHAT_LOCAL_ORIGIN IP literal must match AIBOT_CHAT_LOCAL_IP"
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
            raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid hostname")
        for label in labels:
            if (
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not all(ch.isalnum() or ch == "-" for ch in label)
            ):
                raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid hostname")
        final_label = labels[-1]
        if final_label.isdigit() or (
            final_label.startswith("0x")
            and len(final_label) > 2
            and all(ch in "0123456789abcdef" for ch in final_label[2:])
        ):
            raise ConfigError("AIBOT_CHAT_LOCAL_ORIGIN has an invalid hostname")
        canonical_host = ascii_host

    return f"http://{canonical_host}:{port}", expected_ip.compressed


def parse_searxng_origin(raw_origin: str | None) -> str | None:
    """Validate and canonicalize one exact internal HTTP origin with an explicit port.

    Returns ``None`` when absent or invalid so search is unavailable while chat remains usable.
    """
    if not isinstance(raw_origin, str):
        return None
    origin_text = raw_origin.strip()
    if not origin_text:
        return None

    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in origin_text):
        return None
    if "?" in origin_text or "#" in origin_text or "\\" in origin_text:
        return None

    try:
        parsed = urlsplit(origin_text)
    except ValueError:
        return None
    if parsed.scheme.lower() != "http":
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    if parsed.path != "":
        return None
    if not parsed.netloc or not parsed.netloc.isascii() or parsed.netloc.endswith(":"):
        return None

    raw_host = parsed.hostname
    if not raw_host or "%" in raw_host or raw_host.endswith("."):
        return None

    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None or not 1 <= port <= 65535:
        return None

    try:
        host_ip = ipaddress.ip_address(raw_host)
    except ValueError:
        host_ip = None

    if host_ip is not None:
        if not isinstance(host_ip, ipaddress.IPv4Address):
            return None
        canonical_host = host_ip.compressed
    else:
        ascii_host = raw_host.lower()
        labels = ascii_host.split(".")
        if not labels or len(ascii_host) > 253:
            return None
        for label in labels:
            if (
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not all(ch.isalnum() or ch == "-" for ch in label)
            ):
                return None
        final_label = labels[-1]
        if final_label.isdigit() or (
            final_label.startswith("0x")
            and len(final_label) > 2
            and all(ch in "0123456789abcdef" for ch in final_label[2:])
        ):
            return None
        canonical_host = ascii_host

    return f"http://{canonical_host}:{port}"


def load_config(
    env: Mapping[str, str] | None = None,
    *,
    require_bot: bool = False,
    require_panel: bool = False,
) -> Config:
    """Load and validate configuration from a mapping or ``os.environ``."""
    source: Mapping[str, str] = os.environ if env is None else env

    raw_env = _get_stripped(source, "AIBOT_ENV")
    app_env = "dev" if raw_env is None else raw_env
    if app_env not in VALID_ENVS:
        allowed = ", ".join(sorted(VALID_ENVS))
        raise ConfigError(f"AIBOT_ENV must be one of ({allowed}), got {app_env!r}")

    raw_db_path = _get_stripped(source, "AIBOT_DB_PATH")
    if raw_db_path is None:
        db_path = Path("data/aibot.db")
    elif not raw_db_path:
        raise ConfigError("AIBOT_DB_PATH must not be empty")
    else:
        db_path = Path(raw_db_path)

    raw_guild_id = _get_stripped(source, "AIBOT_GUILD_ID")
    guild_id: int | None
    if raw_guild_id is None or raw_guild_id == "":
        guild_id = None
    else:
        try:
            guild_id = int(raw_guild_id)
        except ValueError as exc:
            raise ConfigError(f"AIBOT_GUILD_ID must be an integer, got {raw_guild_id!r}") from exc
        if guild_id <= 0:
            raise ConfigError(f"AIBOT_GUILD_ID must be a positive integer, got {guild_id}")

    if require_panel and not require_bot:
        discord_token = None
    else:
        raw_token = _get_stripped(source, "DISCORD_TOKEN")
        discord_token = Secret(raw_token) if raw_token else None

    raw_log_level = _get_stripped(source, "AIBOT_LOG_LEVEL")
    log_level = "INFO" if raw_log_level is None else raw_log_level.upper()
    if log_level not in VALID_LOG_LEVELS:
        allowed_levels = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ConfigError(
            f"AIBOT_LOG_LEVEL must be one of ({allowed_levels}), got {raw_log_level!r}"
        )

    panel_address = _parse_panel_address(_get_stripped(source, "AIBOT_PANEL_ADDRESS"))
    panel_host = _get_stripped(source, "AIBOT_PANEL_LISTEN_HOST") or panel_address

    raw_panel_port = _get_stripped(source, "AIBOT_PANEL_PORT")
    if raw_panel_port is None:
        panel_port = 8080
    else:
        try:
            panel_port = int(raw_panel_port)
        except ValueError as exc:
            raise ConfigError(
                f"AIBOT_PANEL_PORT must be an integer, got {raw_panel_port!r}"
            ) from exc
        if not 1 <= panel_port <= 65535:
            raise ConfigError(f"AIBOT_PANEL_PORT must be in 1-65535, got {panel_port}")

    if app_env in {"dev", "test"}:
        raw_session_secret = _get_stripped(source, "AIBOT_SESSION_SECRET")
        session_secret = Secret(raw_session_secret) if raw_session_secret else None
    else:
        session_secret = None

    raw_chat_key_file = _get_stripped(source, "AIBOT_CHAT_KEY_FILE")
    if raw_chat_key_file:
        chat_key_file = Path(raw_chat_key_file)
        chat_key_file_is_default = False
    else:
        chat_key_file = db_path.parent / "chat.key"
        chat_key_file_is_default = True

    raw_local_origin = _get_stripped(source, "AIBOT_CHAT_LOCAL_ORIGIN")
    raw_local_ip = _get_stripped(source, "AIBOT_CHAT_LOCAL_IP")
    chat_local_origin, chat_local_ip = _parse_chat_local_policy(
        raw_local_origin,
        raw_local_ip,
    )

    raw_searxng_origin = _get_stripped(source, "AIBOT_SEARXNG_ORIGIN")
    searxng_origin = parse_searxng_origin(raw_searxng_origin)
    raw_host_ips = _get_stripped(source, "AIBOT_PRIVACY_HOST_IPS") or ""
    try:
        privacy_host_ips = frozenset(
            canonical_privacy_ip(ipaddress.ip_address(token))
            for token in raw_host_ips.replace(",", " ").split()
        )
    except ValueError:
        raise ConfigError("AIBOT_PRIVACY_HOST_IPS must contain only IP literals.") from None
    if raw_searxng_origin and searxng_origin is None:
        logger.warning(
            "invalid AIBOT_SEARXNG_ORIGIN; web search disabled",
            extra={"category": "invalid_searxng_origin"},
        )

    if require_panel and not require_bot:
        reaction_roles_member_intent = False
    else:
        raw_new_intent = _get_stripped(source, "AIBOT_SERVER_MEMBERS_INTENT")
        if raw_new_intent:
            intent_key = "AIBOT_SERVER_MEMBERS_INTENT"
            raw_member_intent: str | None = raw_new_intent
        else:
            raw_legacy_intent = _get_stripped(source, "AIBOT_REACTION_ROLES_MEMBER_INTENT")
            if raw_legacy_intent:
                intent_key = "AIBOT_REACTION_ROLES_MEMBER_INTENT"
                raw_member_intent = raw_legacy_intent
                logger.warning(
                    "AIBOT_REACTION_ROLES_MEMBER_INTENT is deprecated; use AIBOT_SERVER_MEMBERS_INTENT instead",
                    extra={"category": "deprecated_env_var"},
                )
            else:
                intent_key = "AIBOT_SERVER_MEMBERS_INTENT"
                raw_member_intent = None
        if raw_member_intent is None:
            reaction_roles_member_intent = False
        elif raw_member_intent.lower() in {"1", "true", "yes"}:
            reaction_roles_member_intent = True
        elif raw_member_intent.lower() in {"0", "false", "no"}:
            reaction_roles_member_intent = False
        else:
            raise ConfigError(
                f"{intent_key} must be 0 or 1, got {raw_member_intent!r}"
            )

    if require_bot:
        missing: list[str] = []
        if discord_token is None:
            missing.append("DISCORD_TOKEN")
        if guild_id is None:
            missing.append("AIBOT_GUILD_ID")
        if missing:
            raise ConfigError(f"missing required bot configuration: {', '.join(missing)}")

    return Config(
        env=app_env,
        db_path=db_path,
        guild_id=guild_id,
        discord_token=discord_token,
        log_level=log_level,
        panel_host=panel_host,
        panel_port=panel_port,
        session_secret=session_secret,
        chat_key_file=chat_key_file,
        chat_local_origin=chat_local_origin,
        chat_local_ip=chat_local_ip,
        chat_key_file_is_default=chat_key_file_is_default,
        searxng_origin=searxng_origin,
        privacy_host_ips=privacy_host_ips,
        reaction_roles_member_intent=reaction_roles_member_intent,
        panel_address=panel_address,
    )
