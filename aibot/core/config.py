"""Typed configuration loading for aibot v2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hmac
import os
from pathlib import Path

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
    admin_password_hash: Secret | None = field(default=None, repr=False)
    session_secret: Secret | None = field(default=None, repr=False)


def _get_stripped(source: Mapping[str, str], key: str) -> str | None:
    if key not in source:
        return None
    return source[key].strip()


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

    raw_panel_host = _get_stripped(source, "AIBOT_PANEL_HOST")
    if raw_panel_host is None:
        panel_host = "127.0.0.1"
    elif not raw_panel_host:
        raise ConfigError("AIBOT_PANEL_HOST must not be empty")
    else:
        panel_host = raw_panel_host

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

    raw_admin_hash = _get_stripped(source, "AIBOT_ADMIN_PASSWORD_HASH")
    admin_password_hash = Secret(raw_admin_hash) if raw_admin_hash else None

    raw_session_secret = _get_stripped(source, "AIBOT_SESSION_SECRET")
    session_secret = Secret(raw_session_secret) if raw_session_secret else None

    if require_bot:
        missing: list[str] = []
        if discord_token is None:
            missing.append("DISCORD_TOKEN")
        if guild_id is None:
            missing.append("AIBOT_GUILD_ID")
        if missing:
            raise ConfigError(f"missing required bot configuration: {', '.join(missing)}")

    if require_panel:
        missing_panel: list[str] = []
        if admin_password_hash is None:
            missing_panel.append("AIBOT_ADMIN_PASSWORD_HASH")
        if session_secret is None:
            missing_panel.append("AIBOT_SESSION_SECRET")
        if missing_panel:
            raise ConfigError(
                f"missing required panel configuration: {', '.join(missing_panel)}"
            )

    return Config(
        env=app_env,
        db_path=db_path,
        guild_id=guild_id,
        discord_token=discord_token,
        log_level=log_level,
        panel_host=panel_host,
        panel_port=panel_port,
        admin_password_hash=admin_password_hash,
        session_secret=session_secret,
    )
