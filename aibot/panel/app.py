"""FastAPI server-rendered admin panel application."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
import hmac
from http.cookies import SimpleCookie
import json
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
import jinja2
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from aibot.core import registry
from aibot.core.character_cards import (
    DEFAULT_LORE_SCAN_DEPTH,
    MAX_UPLOAD_BYTES,
    CharacterCardConflictError,
    CharacterCardDraft,
    CharacterCardError,
    CharacterCardFormValidationError,
    CharacterCardImportResult,
    CharacterCardNotFoundError,
    CharacterCardParseError,
    CharacterCardRecord,
    CharacterCardRevisionConflictError,
    CharacterCardSaveResult,
    CharacterCardValidationError,
    analyze_card_macro_compatibility,
    create_character_card,
    delete_character_card,
    get_character_card,
    import_character_card,
    is_upload_import_hash,
    list_character_cards,
    load_character_card_snapshot,
    render_textarea_value,
    serialize_examples_for_editor,
    update_character_card,
)
from aibot.core.chat_emoji import normalize_ack_emoji
from aibot.core.chat_privacy import phone_detection_available
from aibot.core.config import Config
from aibot.core.chat_prompt import estimate_usable_content_bytes
from aibot.core.chat_provider import ChatProvider, ChatProviderError
from aibot.core.chat_settings import (
    CHAT_BEHAVIOR_TOGGLES,
    DEFAULT_CONTEXT_MESSAGES,
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_TOOL_OUTPUT_BYTES,
    DEFAULT_TOOL_TURN_TIMEOUT_S,
    DEFAULT_WEB_SEARCH_MAX_RESULTS,
    DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE,
    DEFAULT_WEB_SEARCH_TIMEOUT_S,
    MAX_CONTEXT_MESSAGES,
    MAX_CONTEXT_TOKENS,
    MAX_TOOL_OUTPUT_BYTES,
    MAX_TOOL_TURN_TIMEOUT_S,
    MAX_WEB_SEARCH_MAX_RESULTS,
    MAX_WEB_SEARCH_REQUESTS_PER_MINUTE,
    MIN_CONTEXT_MESSAGES,
    MIN_CONTEXT_TOKENS,
    MIN_TOOL_OUTPUT_BYTES,
    MIN_TOOL_TURN_TIMEOUT_S,
    MIN_WEB_SEARCH_MAX_RESULTS,
    MIN_WEB_SEARCH_REQUESTS_PER_MINUTE,
    PRIVACY_FIELDS,
    VALID_WEB_SEARCH_TIMEOUTS,
    ChannelOverrideChange,
    ChannelToolChange,
    ChatProfilesUpdate,
    ChatSettingsConflictError,
    ChatSettingsError,
    ChatSettingsUpdate,
    ChatSettingsValidationError,
    ChatSettingsView,
    ChatToolsUpdate,
    KeyAction,
    PreparedChatSettingsUpdate,
    PrivacySettings,
    commit_chat_settings_update,
    derive_tool_first_round_timeout_s,
    disable_chat_settings,
    ensure_default_chat_key,
    load_chat_settings_row,
    load_chat_settings_view,
    prepare_chat_settings_update,
    update_chat_behavior,
    update_chat_privacy,
    update_chat_profiles,
    update_chat_tools,
)
from aibot.core.chat_tools import (
    has_valid_tool_timeout_budget,
    registered_tool_names,
    registered_tool_specs,
)
from aibot.core.db import connect, read_transaction, transaction
from aibot.core.logging import get_logger
from aibot.core.migrate import MigrationError, current_version, latest_migration_version
from aibot.core.registry import (
    MANIFESTS,
    REQUIRED_INTENTS,
    Capabilities,
    FeatureManifest,
    ToggleError,
    UnknownFeatureError,
    list_features,
)
from aibot.panel.auth import (
    LOGIN_USERNAME_CONFIG_KEY,
    PANEL_ACTOR,
    SESSION_TTL,
    SETTINGS_PASSWORD_ACCOUNT,
    SETTINGS_PASSWORD_MAX_FAILURES,
    SETUP_NONCE_BYTES,
    LoginUsernameError,
    PasswordPolicyError,
    clear_login_failures,
    count_recent_failures,
    create_session,
    csrf_token,
    get_credential_hash,
    get_login_username,
    hash_password,
    list_sessions,
    load_or_create_session_secret,
    login_failure_delay,
    needs_setup,
    normalize_login_username,
    prune_login_failures,
    record_login_failure,
    revoke_all_sessions_audited,
    revoke_session,
    revoke_session_by_id,
    session_cookie_name,
    set_credential,
    set_login_username,
    setup_cookie_name,
    setup_csrf_token,
    validate_password_policy,
    validate_session,
    verify_csrf,
    verify_password,
    verify_setup_csrf,
)

from aibot.panel.reaction_roles import register_reaction_role_routes
from modules.deadlock.theme import (
    CARD_THEME_CONFIG_KEY,
    THEMES as DEADLOCK_CARD_THEMES,
    resolve_card_theme,
)

logger = get_logger("aibot.panel.http")

PANEL_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PANEL_DIR / "templates"
STYLE_CSS_PATH = PANEL_DIR / "static" / "style.css"
APP_JS_PATH = PANEL_DIR / "static" / "app.js"
SETTINGS_JS_PATH = PANEL_DIR / "static" / "settings.js"

PANEL_BUSY_TIMEOUT_MS = 1000
MAX_BODY_BYTES = 512 * 1024
HEARTBEAT_STALE_SECONDS = 90.0
AUDIT_WINDOW_LIMIT = 100
AUDIT_PAGE_SIZE = 25

MAX_PERSONA_NAME_BYTES = 64
MAX_PERSONA_PROMPT_BYTES = 20000
MAX_PERSONA_EXAMPLES = 50
MAX_PERSONA_EXAMPLE_BYTES = 500
SESSION_COOKIE_MAX_AGE = int(SESSION_TTL.total_seconds())

_STATIC_PATHS = frozenset({"/static/style.css", "/static/app.js", "/static/settings.js"})
_ALWAYS_PUBLIC_PATHS = frozenset(
    {"/healthz", "/static/style.css", "/static/app.js", "/static/settings.js"}
)
_UNAUTH_PATHS = frozenset(
    {"/healthz", "/login", "/setup", "/static/style.css", "/static/app.js", "/static/settings.js"}
)
_DB_BUSY_MESSAGE = "Service temporarily unavailable: database busy"
_SETUP_NONCE_RE = re.compile(rf"[0-9a-fA-F]{{{SETUP_NONCE_BYTES * 2}}}")
NOTICE_SEVERITIES = frozenset({"success", "info", "warning", "error"})
# Notice keys map to (severity, fixed text, destination path prefix).
NOTICES: dict[str, tuple[str, str, str]] = {
    "setup-complete": ("success", "Setup complete.", "/"),
    "persona-saved": ("success", "Persona saved.", "/persona"),
    "persona-restored": ("success", "Persona restored from history.", "/persona"),
    "password-changed": ("info", "Password updated. Sign in with your new password.", "/login"),
    "signed-in": ("info", "Signed in.", "/"),
    "signed-out": ("info", "Signed out.", "/login"),
    "signed-out-everywhere": (
        "info",
        "All sessions were signed out. Sign in again to continue.",
        "/login",
    ),
    "session-revoked": ("success", "Session revoked.", "/login"),
    "session-revoked-other": ("success", "Session revoked.", "/settings"),
    "character-deleted": ("success", "Character card deleted.", "/characters"),
    "character-imported": ("success", "Character card imported.", "/characters/"),
    "character-imported-warnings": (
        "warning",
        "Character card imported with compatibility warnings. Review the warnings below.",
        "/characters/",
    ),
    "character-duplicate": (
        "info",
        "This character card is already in the catalog. Showing the existing card.",
        "/characters/",
    ),
    "character-created": ("success", "Character card created.", "/characters/"),
    "character-saved": ("success", "Character card saved.", "/characters/"),
    "character-unchanged": ("info", "No changes to save.", "/characters/"),
    "chat-behavior-saved": ("success", "Reply behavior saved", "/chat"),
    "chat-privacy-saved": ("success", "Privacy filters saved", "/chat"),
    "chat-profiles-saved": ("success", "Chat profiles saved", "/chat"),
    "chat-tools-saved": ("success", "Tool settings saved", "/chat"),
    "chat-saved": ("success", "Chat settings saved", "/chat"),
    "chat-disabled": ("success", "Chat disabled.", "/chat"),
    "channel-allowed": ("success", "Channel allowed", "/channels"),
    "channel-removed": ("success", "Channel removed", "/channels"),
    "feature-updated": ("success", "Feature setting saved", "/features"),
    "feature-pending": ("info", "Feature change pending.", "/features"),
    "feature-failed": ("warning", "Could not apply the feature change.", "/features"),
    "card-theme-saved": ("success", "Card theme saved", "/features"),
    "login-username-saved": ("success", "Login username saved.", "/settings"),
    "reaction-role-created": (
        "success",
        "Reaction role board created and queued for posting.",
        "/reaction-roles/",
    ),
    "reaction-role-duplicate": (
        "info",
        "This board was already created. Showing the existing board.",
        "/reaction-roles/",
    ),
    "reaction-role-saved": (
        "success",
        "Board changes saved and queued for Discord sync.",
        "/reaction-roles/",
    ),
    "reaction-role-paused": (
        "info",
        "Board paused. New opt-ins are stopped immediately.",
        "/reaction-roles/",
    ),
    "reaction-role-enabled": (
        "success",
        "Board enabled. Catch-up sync queued.",
        "/reaction-roles/",
    ),
    "reaction-role-retried": ("info", "Retry queued for this board.", "/reaction-roles/"),
    "reaction-role-deleting": (
        "info",
        "Board deletion staged. Message removal is in progress.",
        "/reaction-roles/",
    ),
}
_SQLITE_INT64_MAX = (1 << 63) - 1
_MAX_PANEL_ERROR_CHARS = 500
_CHARACTER_CONFLICT_ERROR = "This character card or chat settings changed while you were editing."
_CHARACTER_DELETED_CONFLICT_ERROR = "This character card or chat settings changed, and the card may have been removed."
_CHARACTER_EDITOR_ALLOWED_FIELDS = frozenset(
    {
        "csrf_token",
        "revision",
        "name",
        "description",
        "personality",
        "scenario",
        "system_prompt",
        "post_history_instructions",
        "examples",
    }
)
_CHARACTER_EDITOR_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("name", "character-name", "Name"),
    ("description", "character-description", "Description"),
    ("personality", "character-personality", "Personality"),
    ("scenario", "character-scenario", "Scenario"),
    ("system_prompt", "character-system_prompt", "System prompt"),
    (
        "post_history_instructions",
        "character-post_history_instructions",
        "Post-history instructions",
    ),
    ("examples", "character-examples", "Example dialogue"),
)


def connect_panel(db_path: Path) -> sqlite3.Connection:
    """Open the panel's dedicated SQLite connection with ``busy_timeout=1000``."""
    return connect(
        db_path,
        busy_timeout_ms=PANEL_BUSY_TIMEOUT_MS,
        check_same_thread=False,
    )


def panel_capabilities(manifests: Iterable[FeatureManifest] = MANIFESTS) -> Capabilities:
    """Compute panel toggle-validation capabilities without importing extensions or discord."""
    available = frozenset(
        manifest.extension for manifest in manifests if manifest.extension is not None
    )
    return Capabilities(
        has_llm=False,
        intents=REQUIRED_INTENTS,
        available_extensions=available,
    )


def _utf8_len(value: str) -> int:
    return len(value.encode("utf-8"))


def _truncate_panel_error(message: str, *, max_chars: int = _MAX_PANEL_ERROR_CHARS) -> str:
    """Bound panel alert error text by Unicode code points before Jinja escaping."""
    if len(message) <= max_chars:
        return message
    if max_chars <= 3:
        return message[:max_chars]
    return f"{message[: max_chars - 3]}..."


def _default_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _format_uptime(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = int(max(0.0, seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _format_heartbeat_age(seconds: float | None) -> str:
    if seconds is None:
        return "none"
    return f"{_format_uptime(seconds)} ago"


def _format_utc_timestamp(raw: str | None) -> str:
    if not raw:
        return "unknown"
    dt = _parse_iso_utc(raw)
    if dt is None:
        return raw
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def _load_sessions_view(
    conn: sqlite3.Connection,
    secret: str,
    current_token: str | None,
    *,
    now: datetime,
) -> list[dict[str, Any]]:
    rows = list_sessions(conn, secret, current_token, now=now)
    items: list[dict[str, Any]] = []
    for row in rows:
        created_raw = str(row["created_at"])
        last_seen_raw = str(row["last_seen_at"])
        expires_raw = str(row["expires_at"])
        items.append(
            {
                "id": str(row["id"]),
                "created_at": _format_utc_timestamp(created_raw),
                "last_seen_at": _format_utc_timestamp(last_seen_raw),
                "expires_at": _format_utc_timestamp(expires_raw),
                "is_current": bool(row["is_current"]),
            }
        )
    return items


def _escape_like(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _parse_page_param(raw: str | None) -> int:
    if raw is None:
        return 1
    try:
        return int(raw.strip())
    except ValueError:
        return 1


def _audit_page_url(page_num: int, action: str, target: str) -> str:
    params: list[tuple[str, str]] = []
    if action:
        params.append(("action", action))
    if target:
        params.append(("target", target))
    params.append(("page", str(page_num)))
    return f"/audit?{urlencode(params)}"


def _query_audit_page(
    conn: sqlite3.Connection,
    *,
    action: str,
    target: str,
    requested_page: int,
) -> dict[str, Any]:
    where_clauses: list[str] = []
    filter_params: list[Any] = []
    if action:
        where_clauses.append("LOWER(action) LIKE LOWER(?) ESCAPE '\\'")
        filter_params.append(f"%{_escape_like(action)}%")
    if target:
        where_clauses.append("LOWER(target) LIKE LOWER(?) ESCAPE '\\'")
        filter_params.append(f"%{_escape_like(target)}%")

    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    cte_sql = (
        "WITH recent AS ("
        "SELECT id, at, actor, action, target, change_json "
        "FROM audit_log ORDER BY id DESC LIMIT ?"
        ") "
    )

    total_recent = int(
        conn.execute(cte_sql + "SELECT COUNT(*) FROM recent", (AUDIT_WINDOW_LIMIT,)).fetchone()[0]
    )
    filtered_count = int(
        conn.execute(
            cte_sql + "SELECT COUNT(*) FROM recent" + where_sql,
            (AUDIT_WINDOW_LIMIT, *filter_params),
        ).fetchone()[0]
    )

    total_pages = max(1, (filtered_count + AUDIT_PAGE_SIZE - 1) // AUDIT_PAGE_SIZE)
    page = max(1, min(requested_page, total_pages))
    offset = (page - 1) * AUDIT_PAGE_SIZE

    rows = conn.execute(
        cte_sql
        + "SELECT id, at, actor, action, target, change_json FROM recent"
        + where_sql
        + " ORDER BY id DESC LIMIT ? OFFSET ?",
        (AUDIT_WINDOW_LIMIT, *filter_params, AUDIT_PAGE_SIZE, offset),
    ).fetchall()

    entries = [
        {
            "id": int(r["id"]),
            "at": r["at"],
            "actor": r["actor"],
            "action": r["action"],
            "target": r["target"],
            "change_json": r["change_json"],
        }
        for r in rows
    ]

    if entries:
        show_start = offset + 1
        show_end = offset + len(entries)
    else:
        show_start = 0
        show_end = 0

    prev_url = _audit_page_url(page - 1, action, target) if page > 1 else None
    next_url = _audit_page_url(page + 1, action, target) if page < total_pages else None

    return {
        "rows": entries,
        "action_filter": action,
        "target_filter": target,
        "has_filters": bool(action or target),
        "total_recent": total_recent,
        "filtered_count": filtered_count,
        "page": page,
        "total_pages": total_pages,
        "show_start": show_start,
        "show_end": show_end,
        "window_limit": AUDIT_WINDOW_LIMIT,
        "prev_url": prev_url,
        "next_url": next_url,
    }


def _parse_cookies(scope: dict[str, Any]) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() == b"cookie":
            jar: SimpleCookie[str] = SimpleCookie()
            try:
                jar.load(raw_value.decode("latin-1"))
            except Exception:
                continue
            for key, morsel in jar.items():
                cookies[key] = morsel.value
    return cookies


def _is_poll_request(scope: dict[str, Any]) -> bool:
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() == b"x-panel-poll" and raw_value.strip() == b"1":
            return True
    return False


def _build_status_payload(
    conn: sqlite3.Connection,
    *,
    now: datetime,
) -> dict[str, Any]:
    bot_row = conn.execute(
        "SELECT started_at, last_beat_at, guild_id, command_count, version, "
        "gateway_connected, last_reconcile_at FROM bot_status WHERE id = 1"
    ).fetchone()

    started_at: str | None = None
    last_beat_at: str | None = None
    guild_id: str | None = None
    command_count = 0
    version: str | None = None
    gateway_connected = False
    last_reconcile_at: str | None = None
    heartbeat_age_seconds: float | None = None
    uptime_seconds: float | None = None

    if bot_row is not None:
        started_at = bot_row["started_at"]
        last_beat_at = bot_row["last_beat_at"]
        guild_id = bot_row["guild_id"]
        command_count = int(bot_row["command_count"])
        version = bot_row["version"]
        gateway_connected = bool(bot_row["gateway_connected"])
        last_reconcile_at = bot_row["last_reconcile_at"]

        beat_dt = _parse_iso_utc(last_beat_at)
        if beat_dt is not None:
            heartbeat_age_seconds = round(max(0.0, (now - beat_dt).total_seconds()), 1)

        start_dt = _parse_iso_utc(started_at)
        if start_dt is not None:
            uptime_seconds = round(max(0.0, (now - start_dt).total_seconds()), 1)

    heartbeat_stale = (
        heartbeat_age_seconds is None
        or heartbeat_age_seconds > HEARTBEAT_STALE_SECONDS
    )

    feature_counts: dict[str, int] = {
        "applied": 0,
        "pending": 0,
        "disabled": 0,
        "failed": 0,
        "total": 0,
    }
    for state in list_features(conn):
        if state.status in feature_counts:
            feature_counts[state.status] += 1
        feature_counts["total"] += 1

    audit_rows = conn.execute(
        "SELECT id, at, actor, action, target, change_json "
        "FROM audit_log ORDER BY id DESC LIMIT 5"
    ).fetchall()
    recent_audit = [
        {
            "id": int(row["id"]),
            "at": row["at"],
            "actor": row["actor"],
            "action": row["action"],
            "target": row["target"],
            "change_json": row["change_json"],
        }
        for row in audit_rows
    ]

    return {
        "bot_present": bot_row is not None,
        "started_at": started_at,
        "last_beat_at": last_beat_at,
        "heartbeat_age_seconds": heartbeat_age_seconds,
        "heartbeat_stale": heartbeat_stale,
        "gateway_connected": gateway_connected,
        "guild_id": guild_id,
        "command_count": command_count,
        "last_reconcile_at": last_reconcile_at,
        "version": version,
        "uptime_seconds": uptime_seconds,
        "feature_counts": feature_counts,
        "recent_audit": recent_audit,
    }


def _load_persona_view(conn: sqlite3.Connection) -> tuple[dict[str, str], list[dict[str, Any]]]:
    row = conn.execute(
        "SELECT name, system_prompt, examples_json FROM persona WHERE id = 1"
    ).fetchone()
    if row is None:
        persona_data = {"name": "", "system_prompt": "", "examples_text": ""}
    else:
        try:
            examples = json.loads(row["examples_json"])
            if not isinstance(examples, list):
                examples = []
        except ValueError:
            examples = []
        persona_data = {
            "name": str(row["name"]),
            "system_prompt": str(row["system_prompt"]),
            "examples_text": "\n".join(str(item) for item in examples),
        }

    history_rows = conn.execute(
        "SELECT id, at, actor, name, system_prompt, examples_json "
        "FROM persona_history ORDER BY id DESC LIMIT 20"
    ).fetchall()
    history: list[dict[str, Any]] = []
    for h in history_rows:
        prompt = str(h["system_prompt"])
        preview = prompt if len(prompt) <= 120 else prompt[:117] + "..."
        try:
            ex = json.loads(h["examples_json"])
            ex_count = len(ex) if isinstance(ex, list) else 0
        except ValueError:
            ex_count = 0
        history.append(
            {
                "id": int(h["id"]),
                "at": h["at"],
                "actor": h["actor"],
                "name": h["name"],
                "prompt_preview": preview,
                "examples_count": ex_count,
            }
        )
    return persona_data, history


def _load_characters_list_view(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return [
        {
            "id": item.id,
            "name": item.name,
            "source_spec": item.source_spec,
            "normalizer_version": item.normalizer_version,
            "import_hash": item.import_hash,
            "created_at": item.created_at,
            "created_at_display": _format_utc_timestamp(item.created_at),
            "assignment_count": item.assignment_count,
        }
        for item in list_character_cards(conn)
    ]


def _load_character_editor_revision(conn: sqlite3.Connection) -> int:
    with read_transaction(conn):
        row = conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()
        if row is None:
            raise CharacterCardError("settings_missing", "Chat settings row is missing.")
        return int(row["revision"])


def _blank_character_editor_values() -> dict[str, str]:
    return {
        "name": "",
        "description": "",
        "personality": "",
        "scenario": "",
        "system_prompt": "",
        "post_history_instructions": "",
        "examples": "",
    }


def _card_to_editor_values(card: CharacterCardRecord) -> dict[str, str]:
    defn = card.definition if isinstance(card.definition, dict) else {}
    raw_examples = defn.get("examples", [])
    examples_list = raw_examples if isinstance(raw_examples, list) else []
    return {
        "name": card.name,
        "description": render_textarea_value(str(defn.get("description", ""))),
        "personality": render_textarea_value(str(defn.get("personality", ""))),
        "scenario": render_textarea_value(str(defn.get("scenario", ""))),
        "system_prompt": render_textarea_value(str(defn.get("system_prompt", ""))),
        "post_history_instructions": render_textarea_value(
            str(defn.get("post_history_instructions", ""))
        ),
        "examples": render_textarea_value(serialize_examples_for_editor(examples_list)),
    }


def _draft_to_editor_values(draft: CharacterCardDraft) -> dict[str, str]:
    return {
        "name": draft.name,
        "description": render_textarea_value(draft.description),
        "personality": render_textarea_value(draft.personality),
        "scenario": render_textarea_value(draft.scenario),
        "system_prompt": render_textarea_value(draft.system_prompt),
        "post_history_instructions": render_textarea_value(draft.post_history_instructions),
        "examples": render_textarea_value(draft.examples_text),
    }


def _parse_character_editor_form(items: list[tuple[str, Any]]) -> tuple[int, CharacterCardDraft]:
    seen: dict[str, str] = {}
    for key, value in items:
        if (
            key not in _CHARACTER_EDITOR_ALLOWED_FIELDS
            or key in seen
            or not isinstance(value, str)
        ):
            raise ValueError("Invalid character form submission")
        seen[key] = value
    if seen.keys() != _CHARACTER_EDITOR_ALLOWED_FIELDS:
        raise ValueError("Invalid character form submission")
    revision = _parse_strict_int(seen["revision"])
    if revision < 0:
        raise ValueError("Negative revision")
    draft = CharacterCardDraft(
        name=seen["name"],
        description=seen["description"],
        personality=seen["personality"],
        scenario=seen["scenario"],
        system_prompt=seen["system_prompt"],
        post_history_instructions=seen["post_history_instructions"],
        examples_text=seen["examples"],
    )
    return revision, draft


def _build_character_error_summary(
    raw_errors: dict[str, str],
) -> tuple[dict[str, str], list[dict[str, str | None]]]:
    field_errors: dict[str, str] = {}
    summary: list[dict[str, str | None]] = []
    if "__all__" in raw_errors:
        msg = _truncate_panel_error(raw_errors["__all__"])
        field_errors["__all__"] = msg
        summary.append(
            {
                "field": "__all__",
                "id": None,
                "label": "Character card",
                "message": msg,
            }
        )
    for field_key, input_id, label in _CHARACTER_EDITOR_FIELDS:
        if field_key in raw_errors:
            msg = _truncate_panel_error(raw_errors[field_key])
            field_errors[field_key] = msg
            summary.append(
                {
                    "field": field_key,
                    "id": input_id,
                    "label": label,
                    "message": msg,
                }
            )
    return field_errors, summary


def _build_character_detail_view(card: CharacterCardRecord) -> dict[str, Any]:
    defn = card.definition if isinstance(card.definition, dict) else {}
    raw_greetings = defn.get("greetings")
    greetings = raw_greetings if isinstance(raw_greetings, dict) else {}
    raw_creator = defn.get("creator_metadata")
    creator_meta = raw_creator if isinstance(raw_creator, dict) else {}

    warnings = [str(w) for w in defn.get("warnings", [])]
    lore_skip_warnings = [
        w for w in warnings if w.startswith("Lore entry ") and " skipped: " in w
    ]

    creator_view = {
        "creator": str(creator_meta.get("creator", "")),
        "character_version": str(creator_meta.get("character_version", "")),
        "creator_notes": str(creator_meta.get("creator_notes", "")),
        "tags": [str(tag) for tag in creator_meta.get("tags", [])],
        "nickname": str(creator_meta.get("nickname", "")),
    }
    has_creator_metadata = bool(
        creator_view["creator"]
        or creator_view["character_version"]
        or creator_view["creator_notes"]
        or creator_view["tags"]
        or creator_view["nickname"]
    )

    examples_view = [
        [
            {
                "speaker": str(turn.get("speaker", "")),
                "content": str(turn.get("content", "")),
            }
            for turn in block
            if isinstance(turn, dict)
        ]
        for block in defn.get("examples", [])
        if isinstance(block, list)
    ]

    lore_entries_view = [
        {
            "keys": [str(k) for k in entry.get("keys", [])],
            "secondary_keys": [str(k) for k in entry.get("secondary_keys", [])],
            "content": str(entry.get("content", "")),
            "enabled": bool(entry.get("enabled", False)),
            "constant": bool(entry.get("constant", False)),
            "selective": bool(entry.get("selective", False)),
            "selective_logic": str(entry.get("selective_logic", "")),
            "case_sensitive": bool(entry.get("case_sensitive", False)),
            "match_whole_words": bool(entry.get("match_whole_words", False)),
            "scan_depth": int(entry.get("scan_depth", DEFAULT_LORE_SCAN_DEPTH)),
            "use_probability": bool(entry.get("use_probability", True)),
            "probability": entry.get("probability", 100),
            "position": str(entry.get("position", "")),
            "insertion_order": entry.get("insertion_order", 0),
        }
        for entry in defn.get("lore_entries", [])
        if isinstance(entry, dict)
    ]

    diagnostics = analyze_card_macro_compatibility(card.name, defn)
    recovered_examples_view = [
        {
            "raw_text": block.raw_text,
            "turns": [
                {
                    "speaker": str(turn.get("speaker", "")),
                    "content": str(turn.get("content", "")),
                }
                for turn in block.turns
            ],
        }
        for block in diagnostics.recovered_examples
    ]
    macro_diagnostics_view = {
        "has_findings": diagnostics.has_findings,
        "supported_active": [
            {
                "token": item.token,
                "field": item.field,
                "status": item.status,
                "detail": item.detail,
            }
            for item in diagnostics.supported_active
        ],
        "unsupported_literal": [
            {
                "token": item.token,
                "field": item.field,
                "status": item.status,
                "detail": item.detail,
            }
            for item in diagnostics.unsupported_literal
        ],
        "stored_only_greetings": [
            {
                "token": item.token,
                "field": item.field,
                "status": item.status,
                "detail": item.detail,
            }
            for item in diagnostics.stored_only_greetings
        ],
        "skipped_example_tokens": [
            {
                "token": item.token,
                "field": item.field,
                "status": item.status,
                "detail": item.detail,
            }
            for item in diagnostics.skipped_example_tokens
        ],
        "lore_key_templates": [
            {
                "entry_index": item.entry_index,
                "keys": list(item.keys),
                "secondary_keys": list(item.secondary_keys),
                "detail": item.detail,
            }
            for item in diagnostics.lore_key_templates
        ],
        "recovered_example_count": len(diagnostics.recovered_examples),
        "still_unrecognized_example_count": len(diagnostics.still_unrecognized_examples),
        "truncated": diagnostics.truncated,
    }

    return {
        "id": card.id,
        "name": card.name,
        "source_spec": card.source_spec,
        "normalizer_version": card.normalizer_version,
        "import_hash": card.import_hash,
        "has_upload_hash": is_upload_import_hash(card.import_hash),
        "created_at": card.created_at,
        "created_at_display": _format_utc_timestamp(card.created_at),
        "assignment_count": card.assignment_count,
        "description": str(defn.get("description", "")),
        "personality": str(defn.get("personality", "")),
        "scenario": str(defn.get("scenario", "")),
        "system_prompt": str(defn.get("system_prompt", "")),
        "post_history_instructions": str(defn.get("post_history_instructions", "")),
        "examples": examples_view,
        "recovered_examples": recovered_examples_view,
        "unrecognized_examples": list(diagnostics.still_unrecognized_examples),
        "macro_diagnostics": macro_diagnostics_view,
        "greetings": {
            "first_mes": str(greetings.get("first_mes", "")),
            "alternate_greetings": [
                str(item) for item in greetings.get("alternate_greetings", [])
            ],
        },
        "creator_metadata": creator_view,
        "has_creator_metadata": has_creator_metadata,
        "lore_entries": lore_entries_view,
        "warnings": warnings,
        "lore_skip_warnings": lore_skip_warnings,
    }


def _load_features_view(
    conn: sqlite3.Connection,
    manifests: tuple[FeatureManifest, ...],
) -> list[dict[str, Any]]:
    by_key = {m.key: m for m in manifests}
    items: list[dict[str, Any]] = []
    for state in list_features(conn):
        manifest = by_key.get(state.key)
        items.append(
            {
                "key": state.key,
                "name": manifest.name if manifest is not None else state.key,
                "description": manifest.description if manifest is not None else "",
                "commands": list(manifest.commands) if manifest is not None else [],
                "desired": state.desired,
                "revision": state.revision,
                "applied_revision": state.applied_revision,
                "status": state.status,
                "reason": state.reason,
            }
        )
    return items


def _load_features_page_context(
    conn: sqlite3.Connection,
    manifests: tuple[FeatureManifest, ...],
) -> dict[str, Any]:
    return {
        "features": _load_features_view(conn, manifests),
        "card_theme": resolve_card_theme(conn).slug,
        "card_themes": tuple(DEADLOCK_CARD_THEMES.values()),
    }


def _current_guild_id(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT guild_id FROM bot_status WHERE id = 1").fetchone()
    if row is None or row["guild_id"] is None:
        return None
    guild_id = str(row["guild_id"]).strip()
    return guild_id or None


def _load_channels_view(conn: sqlite3.Connection) -> dict[str, Any]:
    guild_id = _current_guild_id(conn)
    allow_rows = conn.execute(
        "SELECT guild_id, channel_id, added_at, added_by "
        "FROM channel_allowlist ORDER BY guild_id, channel_id"
    ).fetchall()
    allowed_current_ids = {
        str(row["channel_id"])
        for row in allow_rows
        if guild_id is not None and str(row["guild_id"]) == guild_id
    }

    categories: list[dict[str, Any]] = []
    catalog_ids: set[str] = set()
    if guild_id is not None:
        catalog_rows = conn.execute(
            "SELECT channel_id, name, kind, category_id, category_name, updated_at "
            "FROM guild_channels "
            "WHERE guild_id = ? "
            "ORDER BY "
            "CASE WHEN category_name IS NULL THEN 1 ELSE 0 END, "
            "LOWER(COALESCE(category_name, '')), "
            "COALESCE(category_id, ''), "
            "LOWER(name), "
            "channel_id",
            (guild_id,),
        ).fetchall()

        grouped: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
        for row in catalog_rows:
            cid = str(row["channel_id"])
            catalog_ids.add(cid)
            cat_id = str(row["category_id"]) if row["category_id"] is not None else None
            cat_name = (
                str(row["category_name"])
                if row["category_name"] is not None and str(row["category_name"]).strip()
                else "Uncategorized"
            )
            key = (cat_id if row["category_name"] is not None else None, cat_name)
            grouped.setdefault(key, []).append(
                {
                    "channel_id": cid,
                    "name": str(row["name"]),
                    "kind": str(row["kind"]),
                    "category_id": cat_id,
                    "category_name": cat_name,
                    "allowed": cid in allowed_current_ids,
                    "updated_at": str(row["updated_at"]),
                }
            )

        for (cat_id, cat_name), ch_list in grouped.items():
            categories.append(
                {
                    "category_id": cat_id,
                    "category_name": cat_name,
                    "channels": ch_list,
                }
            )

    unavailable: list[dict[str, Any]] = []
    for row in allow_rows:
        row_gid = str(row["guild_id"])
        row_cid = str(row["channel_id"])
        if guild_id is not None and row_gid == guild_id and row_cid in catalog_ids:
            continue
        unavailable.append(
            {
                "guild_id": row_gid,
                "channel_id": row_cid,
                "added_at": _format_utc_timestamp(str(row["added_at"])),
                "added_by": str(row["added_by"]),
                "other_guild": guild_id is not None and row_gid != guild_id,
            }
        )

    return {
        "guild_id": guild_id,
        "categories": categories,
        "total_channels": len(catalog_ids),
        "allowed_count": len(allowed_current_ids),
        "unavailable": unavailable,
    }


def _parse_strict_int(raw: Any) -> int:
    if not isinstance(raw, str):
        raise ValueError("Expected integer string")
    text = raw.strip()
    if not text:
        raise ValueError("Blank integer string")
    digits = text[1:] if text[0] in ("+", "-") else text
    if not digits or not digits.isascii() or not digits.isdigit():
        raise ValueError("Invalid integer")
    return int(text)


def _load_chat_profiles_view(
    conn: sqlite3.Connection,
    settings: ChatSettingsView,
) -> dict[str, Any]:
    cards = list_character_cards(conn)
    name_counts: dict[str, int] = {}
    for card in cards:
        name_counts[card.name] = name_counts.get(card.name, 0) + 1

    card_options: list[dict[str, Any]] = []
    card_labels: dict[int, str] = {}
    for card in cards:
        label = (
            f"{card.name} (#{card.id})"
            if name_counts.get(card.name, 0) > 1
            else card.name
        )
        card_labels[card.id] = label
        card_options.append({"id": card.id, "name": card.name, "label": label})

    selected_default_name: str | None = None
    default_unavailable = False
    if settings.default_character_id is None:
        default_selection = ""
        default_assistant_label = "Stock assistant"
    else:
        default_selection = str(settings.default_character_id)
        if settings.default_character_id in card_labels:
            default_assistant_label = card_labels[settings.default_character_id]
            for card in cards:
                if card.id == settings.default_character_id:
                    selected_default_name = card.name
                    break
        else:
            default_unavailable = True
            default_assistant_label = "Stock assistant (selected character unavailable)"

    guild_id = _current_guild_id(conn)
    channel_assignments: list[dict[str, Any]] = []
    if guild_id is not None:
        rows = conn.execute(
            "SELECT gc.channel_id, gc.name, gc.kind, gc.category_name, "
            "       CASE WHEN o.channel_id IS NOT NULL THEN 1 ELSE 0 END AS has_override, "
            "       o.character_id AS override_character_id "
            "FROM channel_allowlist ca "
            "INNER JOIN guild_channels gc "
            "  ON gc.guild_id = ca.guild_id AND gc.channel_id = ca.channel_id "
            "LEFT JOIN channel_chat_overrides o "
            "  ON o.guild_id = ca.guild_id AND o.channel_id = ca.channel_id "
            "WHERE ca.guild_id = ? "
            "ORDER BY "
            "  CASE WHEN gc.category_name IS NULL THEN 1 ELSE 0 END, "
            "  LOWER(COALESCE(gc.category_name, '')), "
            "  COALESCE(gc.category_id, ''), "
            "  LOWER(gc.name), "
            "  gc.channel_id",
            (guild_id,),
        ).fetchall()
        for row in rows:
            cid = str(row["channel_id"])
            has_override = bool(row["has_override"])
            raw_override_id = row["override_character_id"]
            override_card_id = int(raw_override_id) if raw_override_id is not None else None
            inherited = False
            override_unavailable = False
            unavailable_card_id: int | None = None
            if not has_override:
                selection_value = "inherit"
                inherited = True
                effective_label = default_assistant_label
                if default_unavailable:
                    unavailable_card_id = settings.default_character_id
            elif override_card_id is None:
                selection_value = "builtin"
                effective_label = "Stock assistant"
            elif override_card_id in card_labels:
                selection_value = str(override_card_id)
                effective_label = card_labels[override_card_id]
            else:
                selection_value = str(override_card_id)
                override_unavailable = True
                unavailable_card_id = override_card_id
                effective_label = "Stock assistant (selected character unavailable)"
            cat_name = (
                str(row["category_name"])
                if row["category_name"] is not None and str(row["category_name"]).strip()
                else "Uncategorized"
            )
            channel_assignments.append(
                {
                    "channel_id": cid,
                    "name": str(row["name"]),
                    "kind": str(row["kind"]),
                    "category_name": cat_name,
                    "selection_value": selection_value,
                    "effective_label": effective_label,
                    "inherited": inherited,
                    "override_unavailable": override_unavailable,
                    "unavailable_card_id": unavailable_card_id,
                }
            )

    usable_bytes = estimate_usable_content_bytes(
        settings.context_tokens,
        char_name=selected_default_name,
        context_messages=settings.context_messages,
    )
    return {
        "cards": card_options,
        "default_selection": default_selection,
        "default_assistant_label": default_assistant_label,
        "default_unavailable": default_unavailable,
        "usable_bytes_estimate": usable_bytes,
        "min_context_tokens": MIN_CONTEXT_TOKENS,
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "default_context_tokens": DEFAULT_CONTEXT_TOKENS,
        "min_context_messages": MIN_CONTEXT_MESSAGES,
        "max_context_messages": MAX_CONTEXT_MESSAGES,
        "default_context_messages": DEFAULT_CONTEXT_MESSAGES,
        "guild_id": guild_id,
        "channel_assignments": channel_assignments,
    }


def _load_chat_tools_view(
    conn: sqlite3.Connection,
    settings: ChatSettingsView,
) -> dict[str, Any]:
    specs = registered_tool_specs()
    tool_items = [
        {"name": spec.name, "label": spec.label, "description": spec.description}
        for spec in specs
    ]
    guild_id = _current_guild_id(conn)
    channels: list[dict[str, Any]] = []
    if guild_id is not None:
        saved_rows = conn.execute(
            "SELECT channel_id, tool_name FROM channel_chat_tools "
            "WHERE guild_id = ? ORDER BY channel_id, tool_name",
            (guild_id,),
        ).fetchall()
        saved_by_channel: dict[str, set[str]] = {}
        for row in saved_rows:
            saved_by_channel.setdefault(str(row["channel_id"]), set()).add(
                str(row["tool_name"])
            )

        catalog_rows = conn.execute(
            "SELECT gc.channel_id, gc.name, gc.kind, gc.category_name "
            "FROM channel_allowlist ca "
            "INNER JOIN guild_channels gc "
            "  ON gc.guild_id = ca.guild_id AND gc.channel_id = ca.channel_id "
            "WHERE ca.guild_id = ? "
            "ORDER BY "
            "  CASE WHEN gc.category_name IS NULL THEN 1 ELSE 0 END, "
            "  LOWER(COALESCE(gc.category_name, '')), "
            "  COALESCE(gc.category_id, ''), "
            "  LOWER(gc.name), "
            "  gc.channel_id",
            (guild_id,),
        ).fetchall()
        catalog_ids: set[str] = set()
        for row in catalog_rows:
            cid = str(row["channel_id"])
            catalog_ids.add(cid)
            cat_name = (
                str(row["category_name"])
                if row["category_name"] is not None and str(row["category_name"]).strip()
                else "Uncategorized"
            )
            saved_set = saved_by_channel.get(cid, set())
            toggles = []
            for spec in specs:
                saved = spec.name in saved_set
                toggles.append(
                    {
                        "name": spec.name,
                        "label": spec.label,
                        "saved": saved,
                        "effective": saved and settings.enabled and settings.tools_enabled,
                    }
                )
            channels.append(
                {
                    "channel_id": cid,
                    "name": str(row["name"]),
                    "kind": str(row["kind"]),
                    "category_name": cat_name,
                    "in_catalog": True,
                    "toggles": toggles,
                }
            )

        for cid in sorted(saved_by_channel):
            if cid in catalog_ids:
                continue
            saved_set = saved_by_channel[cid]
            toggles = []
            for spec in specs:
                saved = spec.name in saved_set
                toggles.append(
                    {
                        "name": spec.name,
                        "label": spec.label,
                        "saved": saved,
                        "effective": saved and settings.enabled and settings.tools_enabled,
                    }
                )
            channels.append(
                {
                    "channel_id": cid,
                    "name": None,
                    "kind": None,
                    "category_name": "Not in catalog",
                    "in_catalog": False,
                    "toggles": toggles,
                }
            )

    return {
        "guild_id": guild_id,
        "tools": tool_items,
        "channels": channels,
        "effective_master": settings.enabled and settings.tools_enabled,
        "first_round_timeout_s": derive_tool_first_round_timeout_s(
            settings.tool_turn_timeout_s,
            settings.web_search_timeout_s,
        ),
        "min_turn_timeout_s": MIN_TOOL_TURN_TIMEOUT_S,
        "max_turn_timeout_s": MAX_TOOL_TURN_TIMEOUT_S,
        "default_turn_timeout_s": DEFAULT_TOOL_TURN_TIMEOUT_S,
        "valid_search_timeouts": sorted(VALID_WEB_SEARCH_TIMEOUTS),
        "default_search_timeout_s": DEFAULT_WEB_SEARCH_TIMEOUT_S,
        "min_output_bytes": MIN_TOOL_OUTPUT_BYTES,
        "max_output_bytes": MAX_TOOL_OUTPUT_BYTES,
        "default_output_bytes": DEFAULT_TOOL_OUTPUT_BYTES,
        "min_max_results": MIN_WEB_SEARCH_MAX_RESULTS,
        "max_max_results": MAX_WEB_SEARCH_MAX_RESULTS,
        "default_max_results": DEFAULT_WEB_SEARCH_MAX_RESULTS,
        "min_rpm": MIN_WEB_SEARCH_REQUESTS_PER_MINUTE,
        "max_rpm": MAX_WEB_SEARCH_REQUESTS_PER_MINUTE,
        "default_rpm": DEFAULT_WEB_SEARCH_REQUESTS_PER_MINUTE,
    }


def _load_feature_json_payload(
    conn: sqlite3.Connection,
    key: str,
    *,
    error: str | None = None,
) -> dict[str, Any]:
    row = conn.execute(
        "SELECT key, desired, revision, applied_revision, status, reason "
        "FROM features WHERE key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return {
            "key": key,
            "desired": False,
            "applied": False,
            "revision": 0,
            "applied_revision": 0,
            "status": "unknown",
            "reason": None,
            "error": error,
        }
    desired = bool(row["desired"])
    revision = int(row["revision"])
    applied_revision = int(row["applied_revision"])
    status = str(row["status"])
    return {
        "key": str(row["key"]),
        "desired": desired,
        "applied": status == "applied" and applied_revision == revision,
        "revision": revision,
        "applied_revision": applied_revision,
        "status": status,
        "reason": row["reason"],
        "error": error,
    }


def _feature_json_error(key: str, message: str, status: int) -> JSONResponse:
    return JSONResponse(
        {
            "key": key,
            "desired": False,
            "applied": False,
            "revision": 0,
            "applied_revision": 0,
            "status": "unknown",
            "reason": None,
            "error": message,
        },
        status_code=status,
    )


def _is_toggle_json_request(request: Request) -> bool:
    return request.headers.get("x-panel-toggle", "").strip() == "1"


def _parse_bool_form(raw: str | None) -> bool | None:
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    return None


def _write_csrf_audit(
    conn: sqlite3.Connection,
    db_lock: threading.Lock,
    *,
    method: str,
    path: str,
    now: datetime,
) -> bool:
    change = json.dumps({"method": method, "path": path}, sort_keys=True)
    try:
        with db_lock:
            with transaction(conn):
                conn.execute(
                    "INSERT INTO audit_log (at, actor, action, target, change_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        now.astimezone(timezone.utc).isoformat(),
                        PANEL_ACTOR,
                        "csrf.rejected",
                        path,
                        change,
                    ),
                )
    except sqlite3.OperationalError:
        return False
    return True


def _record_settings_password_failure(
    conn: sqlite3.Connection,
    *,
    client_ip: str,
    now: datetime,
) -> int:
    with transaction(conn):
        record_login_failure(conn, client_ip, SETTINGS_PASSWORD_ACCOUNT, now=now)
        failure_count = count_recent_failures(
            conn, SETTINGS_PASSWORD_ACCOUNT, now=now
        )
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, target, change_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                now.astimezone(timezone.utc).isoformat(),
                PANEL_ACTOR,
                "admin.password.failed",
                "admin_credentials",
                json.dumps(
                    {
                        "failure_count": failure_count,
                        "max_failures": SETTINGS_PASSWORD_MAX_FAILURES,
                    },
                    sort_keys=True,
                ),
            ),
        )
        return failure_count


class _RequestLogAndHeadersMiddleware:
    """Log request method, path, status, and duration; add baseline security headers."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET"))
        path = str(scope.get("path", "/"))
        start = time.monotonic()
        status_code = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers", ()))
                existing = {name.lower() for name, _ in headers}
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in existing:
                    headers.append((b"x-frame-options", b"DENY"))
                if b"referrer-policy" not in existing:
                    headers.append((b"referrer-policy", b"same-origin"))
                if path not in _STATIC_PATHS and b"cache-control" not in existing:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.monotonic() - start) * 1000.0, 2)
            logger.info(
                "%s %s %s",
                method,
                path,
                status_code,
                extra={
                    "method": method,
                    "path": path,
                    "status": status_code,
                    "duration_ms": duration_ms,
                },
            )


class _BodyLimitMiddleware:
    """Enforce a strict maximum HTTP request body size (512 KB) before parsing."""

    def __init__(self, app: Any, *, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for raw_name, raw_value in scope.get("headers", ()):
            if raw_name.lower() == b"content-length":
                try:
                    content_length = int(raw_value.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    resp = PlainTextResponse("Invalid Content-Length header", status_code=400)
                    await resp(scope, receive, send)
                    return
                if content_length < 0:
                    resp = PlainTextResponse("Invalid Content-Length header", status_code=400)
                    await resp(scope, receive, send)
                    return
                if content_length > self.max_bytes:
                    resp = PlainTextResponse("Request body too large", status_code=413)
                    await resp(scope, receive, send)
                    return

        method = str(scope.get("method", "GET")).upper()
        if method not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            body = message.get("body", b"")
            total += len(body)
            if total > self.max_bytes:
                resp = PlainTextResponse("Request body too large", status_code=413)
                await resp(scope, receive, send)
                return
            if body:
                chunks.append(body)
            if not message.get("more_body", False):
                break

        buffered = b"".join(chunks)
        sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


class _AuthMiddleware:
    """Enforce first-run setup gate and require a valid server-side session."""

    def __init__(
        self,
        app: Any,
        *,
        conn: sqlite3.Connection,
        db_lock: threading.Lock,
        session_secret: str,
        cookie_name: str,
        now_fn: Callable[[], datetime],
    ) -> None:
        self.app = app
        self.conn = conn
        self.db_lock = db_lock
        self.session_secret = session_secret
        self.cookie_name = cookie_name
        self.now_fn = now_fn

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", "/"))
        if path in _ALWAYS_PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return

        try:
            with self.db_lock:
                in_setup = needs_setup(self.conn)
        except sqlite3.OperationalError:
            if path.startswith("/api/"):
                err_resp: Response = JSONResponse(
                    {"detail": "Service temporarily unavailable"}, status_code=503
                )
            else:
                err_resp = PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            await err_resp(scope, receive, send)
            return

        if in_setup:
            if path == "/setup":
                await self.app(scope, receive, send)
                return
            method = str(scope.get("method", "GET")).upper()
            if method in ("GET", "HEAD"):
                setup_resp: Response = RedirectResponse("/setup", status_code=303)
            else:
                setup_resp = PlainTextResponse("Forbidden: initial setup required", status_code=403)
            await setup_resp(scope, receive, send)
            return

        if path in _UNAUTH_PATHS:
            await self.app(scope, receive, send)
            return

        cookies = _parse_cookies(scope)
        token = cookies.get(self.cookie_name)
        now = self.now_fn()
        touch_session = not _is_poll_request(scope)
        try:
            with self.db_lock:
                valid = validate_session(
                    self.conn,
                    self.session_secret,
                    token,
                    now=now,
                    touch=touch_session,
                )
        except sqlite3.OperationalError:
            if path.startswith("/api/"):
                err_resp = JSONResponse(
                    {"detail": "Service temporarily unavailable"}, status_code=503
                )
            else:
                err_resp = PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            await err_resp(scope, receive, send)
            return

        if not valid or token is None:
            if path.startswith("/api/"):
                resp: Response = JSONResponse({"detail": "unauthorized"}, status_code=401)
            else:
                resp = RedirectResponse("/login", status_code=303)
            await resp(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        state["session_token"] = token
        state["csrf_token"] = csrf_token(self.session_secret, token)
        await self.app(scope, receive, send)


def create_app(
    config: Config,
    conn: sqlite3.Connection | None = None,
    *,
    manifests: Iterable[FeatureManifest] = MANIFESTS,
    now_fn: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
) -> FastAPI:
    """Build the configured FastAPI admin panel application."""
    secure_cookie = config.env == "prod"
    clock = _default_now if now_fn is None else now_fn
    sleep = asyncio.sleep if sleep_fn is None else sleep_fn
    manifest_tuple = tuple(manifests)
    capabilities = panel_capabilities(manifest_tuple)

    owned_conn = conn is None
    active_conn = connect_panel(config.db_path) if conn is None else conn
    try:
        if not owned_conn:
            active_conn.execute(f"PRAGMA busy_timeout={PANEL_BUSY_TIMEOUT_MS}")

        env_secret = (
            config.session_secret.reveal()
            if config.session_secret is not None and config.session_secret.reveal()
            else None
        )
        session_secret, secret_generated = load_or_create_session_secret(
            active_conn, env_secret
        )
        cookie_name = session_cookie_name(config.env, session_secret)
        setup_cookie = setup_cookie_name(session_secret)
        if secret_generated:
            logger.info("generated and persisted panel session secret")

        ensure_default_chat_key(
            active_conn,
            key_file=config.chat_key_file,
            is_default=config.chat_key_file_is_default,
        )

        if needs_setup(active_conn):
            logger.warning(
                "no admin password configured; panel is in first-run setup mode at /setup"
            )
    except BaseException:
        if owned_conn:
            active_conn.close()
        raise

    db_lock = threading.Lock()
    login_lock = asyncio.Lock()
    style_css_bytes = STYLE_CSS_PATH.read_bytes()
    app_js_bytes = APP_JS_PATH.read_bytes()
    settings_js_bytes = SETTINGS_JS_PATH.read_bytes()
    chat_provider = ChatProvider(config)

    jinja_env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=jinja2.select_autoescape(["html", "xml"]),
    )
    templates = Jinja2Templates(env=jinja_env)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await app.state.chat_provider.close()
            if owned_conn:
                with db_lock:
                    active_conn.close()

    app = FastAPI(
        title="Bot Admin",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.db_conn = active_conn
    app.state.db_lock = db_lock
    app.state.login_lock = login_lock
    app.state.chat_provider = chat_provider

    # Middleware execution order (outermost -> innermost):
    # RequestLogAndHeaders -> BodyLimit -> Auth -> Router
    app.add_middleware(
        _AuthMiddleware,
        conn=active_conn,
        db_lock=db_lock,
        session_secret=session_secret,
        cookie_name=cookie_name,
        now_fn=clock,
    )
    app.add_middleware(_BodyLimitMiddleware, max_bytes=MAX_BODY_BYTES)
    app.add_middleware(_RequestLogAndHeadersMiddleware)

    def _template_ctx(
        request: Request,
        *,
        authenticated: bool = True,
        status_code: int = 200,
        **extra: Any,
    ) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "authenticated": authenticated,
            "csrf_token": getattr(request.state, "csrf_token", ""),
            "field_errors": {},
            "notice": None,
        }
        if request.method == "GET" and status_code < 400:
            entry = NOTICES.get(request.query_params.get("notice", "").strip())
            if entry is not None:
                severity, text, path_prefix = entry
                path = request.url.path
                if path == path_prefix or (
                    path_prefix != "/" and path_prefix.endswith("/") and path.startswith(path_prefix)
                ):
                    ctx["notice"] = {"severity": severity, "text": text}
        ctx.update(extra)
        return ctx

    def _check_csrf(request: Request, submitted: Any) -> Response | None:
        token = getattr(request.state, "session_token", "")
        raw_csrf = submitted if isinstance(submitted, str) else None
        if verify_csrf(session_secret, token, raw_csrf):
            return None
        if not _write_csrf_audit(
            active_conn,
            db_lock,
            method=request.method,
            path=request.url.path,
            now=clock(),
        ):
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return PlainTextResponse("Forbidden: invalid CSRF token", status_code=403)

    @app.get("/static/style.css")
    async def static_style_css() -> Response:
        return Response(content=style_css_bytes, media_type="text/css; charset=utf-8")

    @app.get("/static/app.js")
    async def static_app_js() -> Response:
        return Response(
            content=app_js_bytes,
            media_type="application/javascript; charset=utf-8",
        )

    @app.get("/static/settings.js")
    async def static_settings_js() -> Response:
        return Response(
            content=settings_js_bytes,
            media_type="application/javascript; charset=utf-8",
        )

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        try:
            db_path = Path(config.db_path)
            if not db_path.is_file():
                return JSONResponse(
                    {"status": "error", "db": False, "reason": "database file unavailable"},
                    status_code=503,
                )
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            with closing(
                sqlite3.connect(uri, uri=True, timeout=PANEL_BUSY_TIMEOUT_MS / 1000.0)
            ) as check_conn:
                check_conn.execute(f"PRAGMA busy_timeout={PANEL_BUSY_TIMEOUT_MS}")
                check_conn.execute("SELECT 1").fetchone()
                db_version = current_version(check_conn)
            expected_version = latest_migration_version()
        except (OSError, sqlite3.Error, MigrationError):
            return JSONResponse(
                {"status": "error", "db": False, "reason": "database unavailable"},
                status_code=503,
            )

        if db_version < expected_version:
            return JSONResponse(
                {
                    "status": "error",
                    "db": True,
                    "reason": f"schema version {db_version} is behind expected {expected_version}",
                },
                status_code=503,
            )
        if db_version > expected_version:
            return JSONResponse(
                {
                    "status": "error",
                    "db": True,
                    "reason": f"schema version {db_version} is ahead of expected {expected_version}",
                },
                status_code=503,
            )
        return JSONResponse({"status": "ok", "db": True}, status_code=200)

    @app.get("/setup")
    async def setup_get(request: Request) -> Response:
        try:
            with db_lock:
                in_setup = needs_setup(active_conn)
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if not in_setup:
            return PlainTextResponse("Not Found", status_code=404)

        existing_nonce = request.cookies.get(setup_cookie)
        if existing_nonce and _SETUP_NONCE_RE.fullmatch(existing_nonce):
            nonce = existing_nonce
        else:
            nonce = secrets.token_bytes(SETUP_NONCE_BYTES).hex()

        token = setup_csrf_token(session_secret, nonce)
        response = templates.TemplateResponse(
            request,
            "setup.html",
            _template_ctx(
                request,
                authenticated=False,
                setup_csrf_token=token,
                error=None,
                already_completed=False,
                login_username=login_username,
            ),
        )
        response.set_cookie(
            key=setup_cookie,
            value=nonce,
            max_age=3600,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    @app.post("/setup")
    async def setup_post(request: Request) -> Response:
        form = await request.form()
        try:
            with db_lock:
                in_setup = needs_setup(active_conn)
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if not in_setup:
            return PlainTextResponse("Forbidden: setup already completed", status_code=403)

        nonce = request.cookies.get(setup_cookie)
        raw_csrf = form.get("csrf_token")
        submitted_csrf = raw_csrf if isinstance(raw_csrf, str) else None
        if not verify_setup_csrf(session_secret, nonce, submitted_csrf):
            return PlainTextResponse("Forbidden: invalid setup CSRF token", status_code=403)

        assert nonce is not None
        current_csrf = setup_csrf_token(session_secret, nonce)

        raw_password = form.get("password")
        raw_confirm = form.get("confirm")
        password = raw_password if isinstance(raw_password, str) else ""
        confirm = raw_confirm if isinstance(raw_confirm, str) else ""

        try:
            validate_password_policy(password)
        except PasswordPolicyError as exc:
            return templates.TemplateResponse(
                request,
                "setup.html",
                _template_ctx(
                    request,
                    authenticated=False,
                    setup_csrf_token=current_csrf,
                    error=str(exc),
                    already_completed=False,
                    login_username=login_username,
                ),
                status_code=400,
            )

        if not hmac.compare_digest(password.encode("utf-8"), confirm.encode("utf-8")):
            return templates.TemplateResponse(
                request,
                "setup.html",
                _template_ctx(
                    request,
                    authenticated=False,
                    setup_csrf_token=current_csrf,
                    error="Passwords do not match.",
                    already_completed=False,
                    login_username=login_username,
                ),
                status_code=400,
            )

        password_hash = await run_in_threadpool(hash_password, password)

        try:
            with db_lock:
                with transaction(active_conn):
                    created = set_credential(
                        active_conn,
                        password,
                        actor=PANEL_ACTOR,
                        overwrite=False,
                        now=clock(),
                        _precomputed_hash=password_hash,
                    )
                    if created:
                        new_token = create_session(
                            active_conn,
                            session_secret,
                            now=clock(),
                        )
                    else:
                        new_token = None
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if not created:
            return templates.TemplateResponse(
                request,
                "setup.html",
                _template_ctx(
                    request,
                    authenticated=False,
                    setup_csrf_token=current_csrf,
                    error="Setup already completed.",
                    already_completed=True,
                    login_username=login_username,
                ),
                status_code=409,
            )

        assert new_token is not None
        response = RedirectResponse("/?notice=setup-complete", status_code=303)
        response.set_cookie(
            key=cookie_name,
            value=new_token,
            max_age=SESSION_COOKIE_MAX_AGE,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        response.delete_cookie(
            key=setup_cookie,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    @app.get("/login")
    async def login_get(request: Request) -> Response:
        token = request.cookies.get(cookie_name)
        try:
            with db_lock:
                if token and validate_session(
                    active_conn, session_secret, token, now=clock()
                ):
                    return RedirectResponse("/", status_code=303)
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return templates.TemplateResponse(
            request,
            "login.html",
            _template_ctx(
                request,
                authenticated=False,
                error=None,
                login_username=login_username,
            ),
        )

    @app.post("/login")
    async def login_post(request: Request) -> Response:
        form = await request.form()
        raw_password = form.get("password")
        password = raw_password if isinstance(raw_password, str) else ""

        client_ip = request.client.host if request.client is not None else "unknown"
        old_token = request.cookies.get(cookie_name)

        async with login_lock:
            now = clock()
            try:
                with db_lock:
                    prune_login_failures(active_conn, now=now)
                    prior_failures = count_recent_failures(
                        active_conn, PANEL_ACTOR, now=now
                    )
                    stored_hash = get_credential_hash(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

            delay = login_failure_delay(prior_failures)
            if delay > 0:
                await sleep(delay)

            password_ok = (
                bool(password)
                and stored_hash is not None
                and await run_in_threadpool(verify_password, password, stored_hash)
            )

            if not password_ok:
                record_now = clock()
                try:
                    with db_lock:
                        with transaction(active_conn):
                            record_login_failure(
                                active_conn, client_ip, PANEL_ACTOR, now=record_now
                            )
                            failure_count = count_recent_failures(
                                active_conn, PANEL_ACTOR, now=record_now
                            )
                            change = json.dumps(
                                {
                                    "account": PANEL_ACTOR,
                                    "client": client_ip,
                                    "delay_seconds": delay,
                                    "failure_count": failure_count,
                                },
                                sort_keys=True,
                            )
                            active_conn.execute(
                                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    record_now.astimezone(timezone.utc).isoformat(),
                                    PANEL_ACTOR,
                                    "login.failed",
                                    "login",
                                    change,
                                ),
                            )
                        login_username = get_login_username(active_conn)
                except sqlite3.OperationalError:
                    return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
                return templates.TemplateResponse(
                    request,
                    "login.html",
                    _template_ctx(
                        request,
                        authenticated=False,
                        error="Invalid credentials.",
                        login_username=login_username,
                    ),
                    status_code=401,
                )

            try:
                with db_lock:
                    new_token = create_session(
                        active_conn,
                        session_secret,
                        now=clock(),
                        old_token=old_token,
                    )
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        response = RedirectResponse("/?notice=signed-in", status_code=303)
        response.set_cookie(
            key=cookie_name,
            value=new_token,
            max_age=SESSION_COOKIE_MAX_AGE,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    @app.post("/logout")
    async def logout_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        token = getattr(request.state, "session_token", None)
        with db_lock:
            revoke_session(active_conn, session_secret, token)

        response = RedirectResponse("/login?notice=signed-out", status_code=303)
        response.delete_cookie(
            key=cookie_name,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    @app.get("/")
    async def dashboard_get(request: Request) -> Response:
        now = clock()
        with db_lock:
            status = _build_status_payload(active_conn, now=now)
            setup_needed = needs_setup(active_conn)
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            _template_ctx(
                request,
                status=status,
                heartbeat_age_display=_format_heartbeat_age(status["heartbeat_age_seconds"]),
                uptime_display=_format_uptime(status["uptime_seconds"]),
                updated_display=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                needs_setup=setup_needed,
            ),
        )

    @app.get("/api/status")
    async def api_status_get() -> JSONResponse:
        now = clock()
        with db_lock:
            status = _build_status_payload(active_conn, now=now)
        return JSONResponse(status, status_code=200)

    @app.get("/features")
    async def features_get(request: Request) -> Response:
        try:
            with db_lock:
                page_ctx = _load_features_page_context(active_conn, manifest_tuple)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return templates.TemplateResponse(
            request,
            "features.html",
            _template_ctx(request, error=None, **page_ctx),
        )

    @app.post("/features/deadlock/card-theme")
    async def features_deadlock_card_theme_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_values = form.getlist("card_theme")
        selected = (
            raw_values[0]
            if len(raw_values) == 1 and isinstance(raw_values[0], str)
            else None
        )
        if selected is None or selected not in DEADLOCK_CARD_THEMES:
            try:
                with db_lock:
                    page_ctx = _load_features_page_context(active_conn, manifest_tuple)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "features.html",
                _template_ctx(
                    request,
                    status_code=400,
                    error="Invalid card theme.",
                    **page_ctx,
                ),
                status_code=400,
            )

        now_iso = clock().astimezone(timezone.utc).isoformat()
        try:
            with db_lock:
                with transaction(active_conn):
                    previous = resolve_card_theme(active_conn).slug
                    active_conn.execute(
                        "INSERT INTO config (key, value_json) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                        (CARD_THEME_CONFIG_KEY, json.dumps(selected)),
                    )
                    change = json.dumps(
                        {"previous": previous, "selected": selected},
                        sort_keys=True,
                    )
                    active_conn.execute(
                        "INSERT INTO audit_log (at, actor, action, target, change_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            now_iso,
                            PANEL_ACTOR,
                            "deadlock.card_theme.set",
                            CARD_THEME_CONFIG_KEY,
                            change,
                        ),
                    )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except sqlite3.Error:
            try:
                with db_lock:
                    page_ctx = _load_features_page_context(active_conn, manifest_tuple)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "features.html",
                _template_ctx(
                    request,
                    status_code=500,
                    error="Could not save card theme due to a database error.",
                    **page_ctx,
                ),
                status_code=500,
            )

        return RedirectResponse("/features?notice=card-theme-saved", status_code=303)

    @app.post("/features/{key}")
    async def features_toggle_post(request: Request, key: str) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        is_json = _is_toggle_json_request(request)
        raw_desired = form.get("desired")
        desired = _parse_bool_form(raw_desired if isinstance(raw_desired, str) else None)
        if desired is None:
            if is_json:
                try:
                    with db_lock:
                        payload = _load_feature_json_payload(
                            active_conn,
                            key,
                            error="Invalid toggle value.",
                        )
                except sqlite3.OperationalError:
                    return _feature_json_error(key, _DB_BUSY_MESSAGE, 503)
                return JSONResponse(payload, status_code=400)
            try:
                with db_lock:
                    page_ctx = _load_features_page_context(active_conn, manifest_tuple)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "features.html",
                _template_ctx(
                    request,
                    status_code=400,
                    error="Invalid toggle value.",
                    **page_ctx,
                ),
                status_code=400,
            )

        try:
            with db_lock:
                registry.toggle(
                    active_conn,
                    key,
                    desired,
                    capabilities,
                    actor=PANEL_ACTOR,
                    manifests=manifest_tuple,
                )
                payload = _load_feature_json_payload(active_conn, key, error=None)
        except UnknownFeatureError as exc:
            if is_json:
                return _feature_json_error(key, str(exc), 404)
            try:
                with db_lock:
                    page_ctx = _load_features_page_context(active_conn, manifest_tuple)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "features.html",
                _template_ctx(request, status_code=400, error=str(exc), **page_ctx),
                status_code=400,
            )
        except ToggleError as exc:
            if is_json:
                try:
                    with db_lock:
                        rej_payload = _load_feature_json_payload(
                            active_conn,
                            key,
                            error=str(exc),
                        )
                except sqlite3.OperationalError:
                    return _feature_json_error(key, _DB_BUSY_MESSAGE, 503)
                return JSONResponse(rej_payload, status_code=400)
            try:
                with db_lock:
                    page_ctx = _load_features_page_context(active_conn, manifest_tuple)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "features.html",
                _template_ctx(request, status_code=400, error=str(exc), **page_ctx),
                status_code=400,
            )
        except sqlite3.OperationalError:
            if is_json:
                return _feature_json_error(key, _DB_BUSY_MESSAGE, 503)
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if is_json:
            return JSONResponse(payload, status_code=200)
        notice = {
            "failed": "feature-failed",
            "pending": "feature-pending",
        }.get(payload["status"], "feature-updated")
        return RedirectResponse(f"/features?notice={notice}", status_code=303)

    @app.get("/channels")
    async def channels_get(request: Request) -> Response:
        try:
            with db_lock:
                channels_ctx = _load_channels_view(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return templates.TemplateResponse(
            request,
            "channels.html",
            _template_ctx(request, error=None, **channels_ctx),
        )

    @app.post("/channels/allow")
    async def channels_allow_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_cid = form.get("channel_id")
        raw_gid = form.get("guild_id")
        channel_id = raw_cid.strip() if isinstance(raw_cid, str) else ""
        submitted_guild_id = raw_gid.strip() if isinstance(raw_gid, str) else ""

        error_msg: str | None = None
        channels_ctx: dict[str, Any] | None = None
        now_iso = clock().astimezone(timezone.utc).isoformat()
        try:
            with db_lock:
                with transaction(active_conn):
                    current_guild = _current_guild_id(active_conn)
                    if current_guild is None:
                        error_msg = "No active server is connected yet."
                    elif submitted_guild_id and submitted_guild_id != current_guild:
                        error_msg = "Server changed; reload the page and try again."
                    elif not channel_id:
                        error_msg = "Channel ID is required."
                    else:
                        catalog_row = active_conn.execute(
                            "SELECT name FROM guild_channels "
                            "WHERE guild_id = ? AND channel_id = ?",
                            (current_guild, channel_id),
                        ).fetchone()
                        if catalog_row is None:
                            error_msg = "Channel is not in the current server catalog."
                        else:
                            existing = active_conn.execute(
                                "SELECT 1 FROM channel_allowlist "
                                "WHERE guild_id = ? AND channel_id = ?",
                                (current_guild, channel_id),
                            ).fetchone()
                            if existing is None:
                                active_conn.execute(
                                    "INSERT INTO channel_allowlist "
                                    "(guild_id, channel_id, added_at, added_by) "
                                    "VALUES (?, ?, ?, ?)",
                                    (current_guild, channel_id, now_iso, PANEL_ACTOR),
                                )
                                active_conn.execute(
                                    "UPDATE chat_settings "
                                    "SET revision = revision + 1, updated_at = ? "
                                    "WHERE id = 1",
                                    (now_iso,),
                                )
                                change = json.dumps(
                                    {
                                        "after": "allowed",
                                        "before": "denied",
                                        "channel_id": channel_id,
                                        "channel_name": str(catalog_row["name"]),
                                        "guild_id": current_guild,
                                    },
                                    sort_keys=True,
                                )
                                active_conn.execute(
                                    "INSERT INTO audit_log "
                                    "(at, actor, action, target, change_json) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (
                                        now_iso,
                                        PANEL_ACTOR,
                                        "channel.allow",
                                        f"{current_guild}:{channel_id}",
                                        change,
                                    ),
                                )
                if error_msg is not None:
                    channels_ctx = _load_channels_view(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if error_msg is not None:
            assert channels_ctx is not None
            return templates.TemplateResponse(
                request,
                "channels.html",
                _template_ctx(request, error=error_msg, **channels_ctx),
                status_code=400,
            )
        return RedirectResponse("/channels?notice=channel-allowed", status_code=303)

    @app.post("/channels/remove")
    async def channels_remove_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_cid = form.get("channel_id")
        raw_gid = form.get("guild_id")
        channel_id = raw_cid.strip() if isinstance(raw_cid, str) else ""
        submitted_guild_id = raw_gid.strip() if isinstance(raw_gid, str) else ""

        error_msg: str | None = None
        channels_ctx: dict[str, Any] | None = None
        now_iso = clock().astimezone(timezone.utc).isoformat()
        try:
            with db_lock:
                with transaction(active_conn):
                    current_guild = _current_guild_id(active_conn)
                    target_guild = submitted_guild_id or current_guild
                    if not target_guild:
                        error_msg = "No active server is connected yet."
                    elif not channel_id:
                        error_msg = "Channel ID is required."
                    else:
                        existing = active_conn.execute(
                            "SELECT 1 FROM channel_allowlist "
                            "WHERE guild_id = ? AND channel_id = ?",
                            (target_guild, channel_id),
                        ).fetchone()
                        catalog_row = active_conn.execute(
                            "SELECT name FROM guild_channels "
                            "WHERE guild_id = ? AND channel_id = ?",
                            (target_guild, channel_id),
                        ).fetchone()
                        if existing is None and (
                            catalog_row is None or target_guild != current_guild
                        ):
                            error_msg = "Channel is not in the current server catalog."
                        elif existing is not None:
                            tool_rows = active_conn.execute(
                                "SELECT tool_name FROM channel_chat_tools "
                                "WHERE guild_id = ? AND channel_id = ? "
                                "ORDER BY tool_name",
                                (target_guild, channel_id),
                            ).fetchall()
                            tools_cleared = [str(r["tool_name"]) for r in tool_rows]
                            active_conn.execute(
                                "DELETE FROM channel_chat_tools "
                                "WHERE guild_id = ? AND channel_id = ?",
                                (target_guild, channel_id),
                            )
                            active_conn.execute(
                                "DELETE FROM channel_chat_overrides "
                                "WHERE guild_id = ? AND channel_id = ?",
                                (target_guild, channel_id),
                            )
                            active_conn.execute(
                                "DELETE FROM channel_allowlist "
                                "WHERE guild_id = ? AND channel_id = ?",
                                (target_guild, channel_id),
                            )
                            active_conn.execute(
                                "UPDATE chat_settings "
                                "SET revision = revision + 1, updated_at = ? "
                                "WHERE id = 1",
                                (now_iso,),
                            )
                            channel_name = (
                                str(catalog_row["name"]) if catalog_row is not None else None
                            )
                            change = json.dumps(
                                {
                                    "after": "denied",
                                    "before": "allowed",
                                    "channel_id": channel_id,
                                    "channel_name": channel_name,
                                    "guild_id": target_guild,
                                    "tools_cleared": tools_cleared,
                                },
                                sort_keys=True,
                            )
                            active_conn.execute(
                                "INSERT INTO audit_log "
                                "(at, actor, action, target, change_json) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    now_iso,
                                    PANEL_ACTOR,
                                    "channel.remove",
                                    f"{target_guild}:{channel_id}",
                                    change,
                                ),
                            )
                if error_msg is not None:
                    channels_ctx = _load_channels_view(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if error_msg is not None:
            assert channels_ctx is not None
            return templates.TemplateResponse(
                request,
                "channels.html",
                _template_ctx(request, error=error_msg, **channels_ctx),
                status_code=400,
            )
        return RedirectResponse("/channels?notice=channel-removed", status_code=303)

    @app.get("/persona")
    async def persona_get(request: Request) -> Response:
        with db_lock:
            persona_data, history = _load_persona_view(active_conn)
        return templates.TemplateResponse(
            request,
            "persona.html",
            _template_ctx(
                request,
                persona=persona_data,
                history=history,
                error=None,
            ),
        )

    @app.post("/persona")
    async def persona_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_name = form.get("name")
        raw_prompt = form.get("system_prompt")
        raw_examples = form.get("examples")

        name_submitted = (
            (raw_name if isinstance(raw_name, str) else "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        name = name_submitted.strip()
        system_prompt = (
            (raw_prompt if isinstance(raw_prompt, str) else "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        examples_text = (
            (raw_examples if isinstance(raw_examples, str) else "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        examples = [line for line in examples_text.split("\n") if line != ""] if examples_text else []

        errors: dict[str, str] = {}
        if not name:
            errors["name"] = "Name is required."
        elif _utf8_len(name) > MAX_PERSONA_NAME_BYTES:
            errors["name"] = f"Name must be at most {MAX_PERSONA_NAME_BYTES} UTF-8 bytes."

        if not system_prompt.strip():
            errors["system_prompt"] = "System prompt is required."
        elif _utf8_len(system_prompt) > MAX_PERSONA_PROMPT_BYTES:
            errors["system_prompt"] = (
                f"System prompt must be at most {MAX_PERSONA_PROMPT_BYTES} UTF-8 bytes."
            )

        if len(examples) > MAX_PERSONA_EXAMPLES:
            errors["examples"] = f"Examples must have at most {MAX_PERSONA_EXAMPLES} lines."
        elif any(_utf8_len(line) > MAX_PERSONA_EXAMPLE_BYTES for line in examples):
            errors["examples"] = (
                f"Examples: each line must be at most {MAX_PERSONA_EXAMPLE_BYTES} UTF-8 bytes."
            )

        if errors:
            with db_lock:
                _, history = _load_persona_view(active_conn)
            submitted = {
                "name": name_submitted,
                "system_prompt": system_prompt,
                "examples_text": examples_text,
            }
            return templates.TemplateResponse(
                request,
                "persona.html",
                _template_ctx(
                    request,
                    persona=submitted,
                    history=history,
                    error=None,
                    field_errors=errors,
                ),
                status_code=400,
            )

        examples_json = json.dumps(examples)
        now_iso = clock().astimezone(timezone.utc).isoformat()
        try:
            with db_lock:
                with transaction(active_conn):
                    active_conn.execute(
                        "INSERT INTO persona (id, name, system_prompt, examples_json) "
                        "VALUES (1, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET "
                        "name = excluded.name, "
                        "system_prompt = excluded.system_prompt, "
                        "examples_json = excluded.examples_json",
                        (name, system_prompt, examples_json),
                    )
                    cursor = active_conn.execute(
                        "INSERT INTO persona_history (at, actor, name, system_prompt, examples_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (now_iso, PANEL_ACTOR, name, system_prompt, examples_json),
                    )
                    history_id = int(cursor.lastrowid or 0)
                    change = json.dumps(
                        {
                            "history_id": history_id,
                            "name": name,
                            "system_prompt_len": _utf8_len(system_prompt),
                            "examples_count": len(examples),
                        },
                        sort_keys=True,
                    )
                    active_conn.execute(
                        "INSERT INTO audit_log (at, actor, action, target, change_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (now_iso, PANEL_ACTOR, "persona.save", "persona", change),
                    )
        except sqlite3.Error:
            with db_lock:
                _, history = _load_persona_view(active_conn)
            submitted = {
                "name": name_submitted,
                "system_prompt": system_prompt,
                "examples_text": examples_text,
            }
            return templates.TemplateResponse(
                request,
                "persona.html",
                _template_ctx(
                    request,
                    persona=submitted,
                    history=history,
                    error="Could not save persona due to a database error.",
                ),
                status_code=500,
            )

        return RedirectResponse("/persona?notice=persona-saved", status_code=303)

    @app.post("/persona/restore/{history_id}")
    async def persona_restore_post(request: Request, history_id: int) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        now_iso = clock().astimezone(timezone.utc).isoformat()
        try:
            with db_lock:
                with transaction(active_conn):
                    row = active_conn.execute(
                        "SELECT id, name, system_prompt, examples_json "
                        "FROM persona_history WHERE id = ?",
                        (history_id,),
                    ).fetchone()
                    if row is None:
                        persona_data, history = _load_persona_view(active_conn)
                        return templates.TemplateResponse(
                            request,
                            "persona.html",
                            _template_ctx(
                                request,
                                persona=persona_data,
                                history=history,
                                error="History entry not found.",
                            ),
                            status_code=404,
                        )

                    active_conn.execute(
                        "INSERT INTO persona (id, name, system_prompt, examples_json) "
                        "VALUES (1, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET "
                        "name = excluded.name, "
                        "system_prompt = excluded.system_prompt, "
                        "examples_json = excluded.examples_json",
                        (row["name"], row["system_prompt"], row["examples_json"]),
                    )
                    cursor = active_conn.execute(
                        "INSERT INTO persona_history (at, actor, name, system_prompt, examples_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (now_iso, PANEL_ACTOR, row["name"], row["system_prompt"], row["examples_json"]),
                    )
                    new_history_id = int(cursor.lastrowid or 0)
                    change = json.dumps(
                        {
                            "restored_from_id": history_id,
                            "history_id": new_history_id,
                            "name": row["name"],
                        },
                        sort_keys=True,
                    )
                    active_conn.execute(
                        "INSERT INTO audit_log (at, actor, action, target, change_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (now_iso, PANEL_ACTOR, "persona.restore", "persona", change),
                    )
        except sqlite3.Error:
            with db_lock:
                persona_data, history = _load_persona_view(active_conn)
            return templates.TemplateResponse(
                request,
                "persona.html",
                _template_ctx(
                    request,
                    persona=persona_data,
                    history=history,
                    error="Could not restore persona due to a database error.",
                ),
                status_code=500,
            )

        return RedirectResponse("/persona?notice=persona-restored", status_code=303)

    def _characters_list_page(
        request: Request,
        *,
        error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        try:
            with db_lock:
                cards = _load_characters_list_view(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except sqlite3.Error:
            return PlainTextResponse("Character catalog unavailable.", status_code=503)
        return templates.TemplateResponse(
            request,
            "characters.html",
            _template_ctx(
                request,
                cards=cards,
                status_code=status_code,
                error=_truncate_panel_error(error) if error is not None else None,
            ),
            status_code=status_code,
        )

    def _character_new_page(
        request: Request,
        *,
        editor_values: dict[str, str] | None = None,
        editor_revision: int | None = None,
        field_errors: dict[str, str] | None = None,
        error_summary: list[dict[str, str | None]] | None = None,
        error: str | None = None,
        conflict_error: str | None = None,
        stale_card_deleted: bool = False,
        latest_form_url: str = "/characters/new",
        status_code: int = 200,
    ) -> Response:
        revision = editor_revision
        if revision is None:
            try:
                with db_lock:
                    revision = _load_character_editor_revision(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            except (CharacterCardError, sqlite3.Error):
                return PlainTextResponse("Character catalog unavailable.", status_code=503)
        return templates.TemplateResponse(
            request,
            "character_new.html",
            _template_ctx(
                request,
                status_code=status_code,
                notice=None,
                editor_values=(
                    editor_values if editor_values is not None else _blank_character_editor_values()
                ),
                editor_revision=revision,
                editor_action="/characters/new",
                editor_heading="Character details",
                editor_submit_label="Create character",
                editor_cancel_url="/characters",
                field_errors=field_errors or {},
                error_summary=error_summary or [],
                error=_truncate_panel_error(error) if error is not None else None,
                conflict_error=conflict_error,
                stale_card_deleted=stale_card_deleted,
                latest_form_url=latest_form_url,
            ),
            status_code=status_code,
        )

    def _character_detail_page(
        request: Request,
        card_id: int,
        *,
        editor_values: dict[str, str] | None = None,
        editor_revision: int | None = None,
        field_errors: dict[str, str] | None = None,
        error_summary: list[dict[str, str | None]] | None = None,
        error: str | None = None,
        stale_conflict: bool = False,
        status_code: int = 200,
        missing_status_code: int = 404,
        missing_error: str = "Character card not found.",
    ) -> Response:
        if card_id < 1 or card_id > _SQLITE_INT64_MAX:
            if stale_conflict and editor_values is not None:
                return _character_new_page(
                    request,
                    editor_values=editor_values,
                    editor_revision=editor_revision if editor_revision is not None else 0,
                    conflict_error=_CHARACTER_DELETED_CONFLICT_ERROR,
                    stale_card_deleted=True,
                    latest_form_url="/characters/new",
                    status_code=status_code,
                )
            return _characters_list_page(
                request,
                error=missing_error,
                status_code=missing_status_code,
            )
        try:
            with db_lock:
                revision, card = load_character_card_snapshot(active_conn, card_id)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except (CharacterCardError, sqlite3.Error):
            return PlainTextResponse("Character catalog unavailable.", status_code=503)
        if card is None:
            if stale_conflict and editor_values is not None:
                return _character_new_page(
                    request,
                    editor_values=editor_values,
                    editor_revision=editor_revision if editor_revision is not None else revision,
                    conflict_error=_CHARACTER_DELETED_CONFLICT_ERROR,
                    stale_card_deleted=True,
                    latest_form_url="/characters/new",
                    status_code=status_code,
                )
            return _characters_list_page(
                request,
                error=missing_error,
                status_code=missing_status_code,
            )
        return templates.TemplateResponse(
            request,
            "character_detail.html",
            _template_ctx(
                request,
                card=_build_character_detail_view(card),
                status_code=status_code,
                revision=revision,
                editor_values=(
                    editor_values if editor_values is not None else _card_to_editor_values(card)
                ),
                editor_revision=editor_revision if editor_revision is not None else revision,
                editor_action=f"/characters/{card.id}",
                editor_heading="Character details",
                editor_submit_label="Save changes",
                editor_cancel_url=None,
                field_errors=field_errors or {},
                error_summary=error_summary or [],
                error=_truncate_panel_error(error) if error is not None else None,
                conflict_error=_CHARACTER_CONFLICT_ERROR if stale_conflict else None,
                latest_form_url=f"/characters/{card.id}",
            ),
            status_code=status_code,
        )

    @app.get("/characters")
    async def characters_get(request: Request) -> Response:
        return await run_in_threadpool(_characters_list_page, request)

    @app.get("/characters/new")
    async def character_new_get(request: Request) -> Response:
        return await run_in_threadpool(_character_new_page, request)

    @app.post("/characters/new")
    async def character_new_post(request: Request) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_error = _check_csrf(request, form.get("csrf_token"))
            if csrf_error is not None:
                return csrf_error
            items = list(form.multi_items())
        finally:
            await form.close()

        try:
            revision, draft = _parse_character_editor_form(items)
        except ValueError:
            return await run_in_threadpool(
                _character_new_page,
                request,
                error="Invalid character submission. Reload and try again.",
                status_code=400,
            )

        def _do_create() -> CharacterCardSaveResult:
            with db_lock:
                return create_character_card(
                    active_conn,
                    draft,
                    expected_revision=revision,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )

        try:
            result = await run_in_threadpool(_do_create)
        except CharacterCardFormValidationError as exc:
            field_errors, error_summary = _build_character_error_summary(exc.field_errors)
            return await run_in_threadpool(
                _character_new_page,
                request,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                field_errors=field_errors,
                error_summary=error_summary,
                status_code=422,
            )
        except CharacterCardRevisionConflictError:
            return await run_in_threadpool(
                _character_new_page,
                request,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                conflict_error=_CHARACTER_CONFLICT_ERROR,
                latest_form_url="/characters/new",
                status_code=409,
            )
        except CharacterCardValidationError as exc:
            return await run_in_threadpool(
                _character_new_page,
                request,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                error=_truncate_panel_error(str(exc)),
                status_code=400,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except (CharacterCardError, sqlite3.Error):
            return PlainTextResponse("Character catalog unavailable.", status_code=503)

        return RedirectResponse(f"/characters/{result.card.id}?notice=character-created", status_code=303)

    @app.post("/characters/import")
    async def characters_import_post(request: Request) -> Response:
        content_type = request.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "multipart/form-data":
            try:
                form = await request.form()
            except (HTTPException, MultiPartException, ValueError):
                return await run_in_threadpool(
                    _characters_list_page,
                    request,
                    error="Malformed upload request. Please upload a PNG or JSON character card.",
                    status_code=400,
                )
            try:
                csrf_error = _check_csrf(request, form.get("csrf_token"))
                if csrf_error is not None:
                    return csrf_error
            finally:
                await form.close()
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error="Upload must be submitted as multipart/form-data with a PNG or JSON file.",
                status_code=400,
            )

        try:
            form = await request.form(
                max_files=4,
                max_fields=16,
                max_part_size=MAX_BODY_BYTES,
            )
        except (HTTPException, MultiPartException, ValueError):
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error="Malformed multipart upload. Please upload a valid PNG or JSON character card.",
                status_code=400,
            )

        try:
            csrf_error = _check_csrf(request, form.get("csrf_token"))
            if csrf_error is not None:
                return csrf_error

            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                return await run_in_threadpool(
                    _characters_list_page,
                    request,
                    error="Please choose a PNG or JSON character card file to import.",
                    status_code=400,
                )

            raw_bytes = await upload.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await form.close()

        if not raw_bytes:
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error="Uploaded file is empty. Please choose a PNG or JSON character card.",
                status_code=400,
            )
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error=f"Uploaded file exceeds the {MAX_UPLOAD_BYTES // 1024} KiB limit.",
                status_code=413,
            )

        def _do_import() -> CharacterCardImportResult:
            with db_lock:
                return import_character_card(
                    active_conn,
                    raw_bytes,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )

        try:
            result = await run_in_threadpool(_do_import)
        except CharacterCardValidationError as exc:
            status = 413 if exc.category == "upload_too_large" else 400
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error=_truncate_panel_error(str(exc)),
                status_code=status,
            )
        except (CharacterCardParseError, CharacterCardError) as exc:
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error=_truncate_panel_error(str(exc)),
                status_code=400,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except sqlite3.Error:
            return PlainTextResponse("Character catalog unavailable.", status_code=503)

        if result.duplicate:
            notice_key = "character-duplicate"
        elif result.warnings:
            notice_key = "character-imported-warnings"
        else:
            notice_key = "character-imported"
        return RedirectResponse(
            f"/characters/{result.card_id}?notice={notice_key}",
            status_code=303,
        )

    @app.get("/characters/{card_id}")
    async def character_detail_get(request: Request, card_id: int) -> Response:
        return await run_in_threadpool(_character_detail_page, request, card_id)

    @app.post("/characters/{card_id}")
    async def character_edit_post(request: Request, card_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_error = _check_csrf(request, form.get("csrf_token"))
            if csrf_error is not None:
                return csrf_error
            items = list(form.multi_items())
        finally:
            await form.close()

        try:
            revision, draft = _parse_character_editor_form(items)
        except ValueError:
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                error="Invalid character submission. Reload and try again.",
                status_code=400,
                missing_status_code=400,
                missing_error="Invalid character submission. Reload and try again.",
            )

        def _do_update() -> CharacterCardSaveResult:
            with db_lock:
                return update_character_card(
                    active_conn,
                    card_id,
                    draft,
                    expected_revision=revision,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )

        try:
            result = await run_in_threadpool(_do_update)
        except CharacterCardFormValidationError as exc:
            field_errors, error_summary = _build_character_error_summary(exc.field_errors)
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                field_errors=field_errors,
                error_summary=error_summary,
                status_code=422,
            )
        except CharacterCardRevisionConflictError:
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                stale_conflict=True,
                status_code=409,
            )
        except CharacterCardNotFoundError:
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error="Character card not found.",
                status_code=404,
            )
        except CharacterCardValidationError as exc:
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                editor_values=_draft_to_editor_values(draft),
                editor_revision=revision,
                error=_truncate_panel_error(str(exc)),
                status_code=400,
                missing_status_code=400,
                missing_error=_truncate_panel_error(str(exc)),
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except (CharacterCardError, sqlite3.Error):
            return PlainTextResponse("Character catalog unavailable.", status_code=503)

        notice_key = "character-saved" if result.changed else "character-unchanged"
        return RedirectResponse(f"/characters/{card_id}?notice={notice_key}", status_code=303)

    @app.post("/characters/{card_id}/delete")
    async def character_delete_post(request: Request, card_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_error = _check_csrf(request, form.get("csrf_token"))
            if csrf_error is not None:
                return csrf_error
            items = list(form.multi_items())
        finally:
            await form.close()

        allowed_fields = frozenset({"csrf_token", "revision"})
        seen_fields: set[str] = set()
        raw_revision: Any = None
        for key, value in items:
            if key not in allowed_fields or key in seen_fields or not isinstance(value, str):
                return await run_in_threadpool(
                    _character_detail_page,
                    request,
                    card_id,
                    error="Invalid delete submission. Reload and try again.",
                    status_code=400,
                    missing_status_code=400,
                    missing_error="Invalid delete submission. Reload and try again.",
                )
            seen_fields.add(key)
            if key == "revision":
                raw_revision = value

        try:
            revision = _parse_strict_int(raw_revision)
            if revision < 0:
                raise ValueError("Negative revision")
        except ValueError:
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                error="Invalid delete submission. Reload and try again.",
                status_code=400,
                missing_status_code=400,
                missing_error="Invalid delete submission. Reload and try again.",
            )

        def _do_delete() -> None:
            with db_lock:
                delete_character_card(
                    active_conn,
                    card_id,
                    expected_revision=revision,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )

        try:
            await run_in_threadpool(_do_delete)
        except CharacterCardRevisionConflictError:
            conflict_msg = "Settings changed. Reload and try again."
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                error=conflict_msg,
                status_code=409,
                missing_status_code=409,
                missing_error=conflict_msg,
            )
        except CharacterCardNotFoundError:
            return await run_in_threadpool(
                _characters_list_page,
                request,
                error="Character card not found.",
                status_code=404,
            )
        except CharacterCardConflictError:
            conflict_msg = (
                "Cannot delete this character card because it is currently referenced by "
                "channel assignments. Clear its assignments in Chat first."
            )
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                error=conflict_msg,
                status_code=409,
            )
        except CharacterCardValidationError as exc:
            return await run_in_threadpool(
                _character_detail_page,
                request,
                card_id,
                error=_truncate_panel_error(str(exc)),
                status_code=400,
                missing_status_code=400,
                missing_error=_truncate_panel_error(str(exc)),
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        except (CharacterCardError, sqlite3.Error):
            return PlainTextResponse("Character catalog unavailable.", status_code=503)

        return RedirectResponse("/characters?notice=character-deleted", status_code=303)

    @app.get("/audit")
    async def audit_get(request: Request) -> Response:
        action_filter = request.query_params.get("action", "").strip()
        target_filter = request.query_params.get("target", "").strip()
        requested_page = _parse_page_param(request.query_params.get("page"))
        try:
            with db_lock:
                audit_ctx = _query_audit_page(
                    active_conn,
                    action=action_filter,
                    target=target_filter,
                    requested_page=requested_page,
                )
        except sqlite3.OperationalError:
            retry_page = max(1, min(requested_page, AUDIT_WINDOW_LIMIT))
            retry_url = (
                _audit_page_url(retry_page, action_filter, target_filter)
                if (action_filter or target_filter or retry_page > 1)
                else "/audit"
            )
            return templates.TemplateResponse(
                request,
                "audit.html",
                _template_ctx(
                    request,
                    status_code=503,
                    load_error=True,
                    retry_url=retry_url,
                    rows=[],
                    action_filter=action_filter,
                    target_filter=target_filter,
                    has_filters=bool(action_filter or target_filter),
                    total_recent=0,
                    filtered_count=0,
                    page=1,
                    total_pages=1,
                    show_start=0,
                    show_end=0,
                    window_limit=AUDIT_WINDOW_LIMIT,
                    prev_url=None,
                    next_url=None,
                ),
                status_code=503,
            )
        return templates.TemplateResponse(
            request,
            "audit.html",
            _template_ctx(request, load_error=False, retry_url="/audit", **audit_ctx),
        )

    def _ack_reaction_effective(settings: object) -> bool:
        if not getattr(settings, "ack_reaction_enabled", False):
            return False
        try:
            normalize_ack_emoji(getattr(settings, "ack_emoji", ""))
        except ValueError:
            return False
        return True

    def _chat_page(
        request: Request,
        *,
        error: str | None = None,
        behavior_errors: dict[str, str] | None = None,
        status_code: int = 200,
    ) -> Response:
        try:
            with db_lock:
                settings = load_chat_settings_view(active_conn, key_file=config.chat_key_file)
                profiles = _load_chat_profiles_view(active_conn, settings)
                tools_view = _load_chat_tools_view(active_conn, settings)
        except (ChatSettingsError, sqlite3.Error):
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        return templates.TemplateResponse(
            request,
            "chat.html",
            _template_ctx(
                request,
                chat=settings,
                status_code=status_code,
                field_errors=behavior_errors or {},
                behavior_effective={
                    "ack_reaction_enabled": _ack_reaction_effective(settings),
                },
                profiles=profiles,
                tools=tools_view,
                privacy_phone_unavailable=(
                    settings.enabled and settings.privacy.privacy_phone and not phone_detection_available()
                ),
                privacy_search_ready=(
                    config.searxng_origin is not None
                    and has_valid_tool_timeout_budget(
                        settings.tool_turn_timeout_s, settings.web_search_timeout_s,
                    )
                    and any(
                        toggle["effective"]
                        for channel in tools_view["channels"] for toggle in channel["toggles"]
                    )
                ),
                error=error,
            ),
            status_code=status_code,
        )

    @app.get("/chat")
    async def chat_get(request: Request) -> Response:
        return await run_in_threadpool(_chat_page, request)

    def _save_chat_behavior(revision: int, ack_emoji: str, toggles: dict[str, bool]) -> None:
        with db_lock:
            update_chat_behavior(
                active_conn,
                expected_revision=revision,
                actor=PANEL_ACTOR,
                ack_emoji=ack_emoji,
                **toggles,
            )

    @app.post("/chat/behavior")
    async def chat_behavior_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        errors = {}
        toggles = {}
        for name in CHAT_BEHAVIOR_TOGGLES:
            values = form.getlist(name)
            if values not in (["on"], ["off"]):
                errors[name] = "Choose On or Off."
            else:
                toggles[name] = values == ["on"]
        emoji = form.get("ack_emoji")
        if len(form.getlist("ack_emoji")) != 1 or not isinstance(emoji, str):
            errors["ack_emoji"] = "Enter one acknowledgement emoji."
        if errors:
            return await run_in_threadpool(_chat_page, request, behavior_errors=errors, status_code=400)

        revision = form.get("revision")
        if (
            len(form.getlist("revision")) != 1
            or not isinstance(revision, str)
            or not 1 <= len(revision) <= 19
            or not revision.isascii()
            or not revision.isdecimal()
        ):
            return await run_in_threadpool(
                _chat_page, request, error="Invalid settings revision. Reload and try again.", status_code=400,
            )
        if (
            set(form) != {"csrf_token", "revision", "ack_emoji", *CHAT_BEHAVIOR_TOGGLES}
            or len(form.getlist("csrf_token")) != 1
        ):
            return await run_in_threadpool(
                _chat_page, request, error="Invalid Discord reply behavior form.", status_code=400,
            )

        try:
            await run_in_threadpool(_save_chat_behavior, int(revision), emoji, toggles)
        except ChatSettingsConflictError:
            return await run_in_threadpool(
                _chat_page, request, error="Settings changed. Reload and try again.", status_code=409,
            )
        except ChatSettingsValidationError as exc:
            if exc.category == "invalid_revision":
                return await run_in_threadpool(
                    _chat_page, request, error="Invalid settings revision. Reload and try again.", status_code=400,
                )
            return await run_in_threadpool(
                _chat_page, request, behavior_errors={exc.category: str(exc)}, status_code=400,
            )
        except (ChatSettingsError, sqlite3.Error):
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        return RedirectResponse("/chat?notice=chat-behavior-saved", status_code=303)

    def _save_chat_privacy(revision: int, privacy: PrivacySettings) -> None:
        with db_lock:
            update_chat_privacy(active_conn, privacy, expected_revision=revision, actor=PANEL_ACTOR)

    @app.post("/chat/privacy")
    async def chat_privacy_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error
        try:
            items = form.multi_items()
            fields = dict(items)
            if (
                len(items) != len(fields)
                or fields.keys() != {"csrf_token", "revision", *PRIVACY_FIELDS}
                or any(not isinstance(value, str) for value in fields.values())
                or any(fields[name] not in ("on", "off") for name in PRIVACY_FIELDS)
            ):
                raise ValueError("Invalid privacy form.")
            raw_revision = fields["revision"]
            if not raw_revision.isascii() or not raw_revision.isdecimal():
                raise ValueError("Invalid settings revision.")
            privacy = PrivacySettings(**{name: fields[name] == "on" for name in PRIVACY_FIELDS})
            await run_in_threadpool(_save_chat_privacy, int(raw_revision), privacy)
        except ChatSettingsConflictError:
            return await run_in_threadpool(
                _chat_page, request, error="Settings changed. Reload and try again.", status_code=409,
            )
        except (ChatSettingsValidationError, ValueError):
            return await run_in_threadpool(
                _chat_page, request, error="Choose On or Off for each privacy filter.", status_code=400,
            )
        except (ChatSettingsError, sqlite3.Error):
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        return RedirectResponse("/chat?notice=chat-privacy-saved", status_code=303)

    def _disable_chat(revision: int) -> None:
        with db_lock:
            disable_chat_settings(active_conn, expected_revision=revision, actor=PANEL_ACTOR)

    def _prepare_chat_update(update: ChatSettingsUpdate) -> PreparedChatSettingsUpdate:
        with db_lock:
            current = load_chat_settings_row(active_conn)
        return prepare_chat_settings_update(current, update, key_file=config.chat_key_file)

    def _commit_chat_update(prepared: PreparedChatSettingsUpdate) -> None:
        with db_lock:
            commit_chat_settings_update(active_conn, prepared, actor=PANEL_ACTOR)

    def _save_chat_profiles(
        *,
        revision: int,
        default_character_id: int | None,
        context_tokens: int,
        context_messages: int,
        submitted_guild_id: str,
        raw_overrides: list[tuple[str, str]],
    ) -> None:
        now = clock().astimezone(timezone.utc)
        with db_lock:
            current_guild = _current_guild_id(active_conn)
            if submitted_guild_id and submitted_guild_id != current_guild:
                raise ChatSettingsValidationError(
                    "guild_mismatch",
                    "Server changed; reload and try again.",
                )
            changes: list[ChannelOverrideChange] = []
            if raw_overrides:
                if current_guild is None:
                    raise ChatSettingsValidationError(
                        "guild_missing",
                        "No active server is connected.",
                    )
                for channel_id, raw_val in raw_overrides:
                    val = raw_val.strip()
                    if val == "inherit":
                        changes.append(
                            ChannelOverrideChange(
                                guild_id=current_guild,
                                channel_id=channel_id,
                                inherit=True,
                                character_id=None,
                            )
                        )
                    elif val in ("builtin", ""):
                        changes.append(
                            ChannelOverrideChange(
                                guild_id=current_guild,
                                channel_id=channel_id,
                                inherit=False,
                                character_id=None,
                            )
                        )
                    else:
                        card_id = _parse_strict_int(val)
                        changes.append(
                            ChannelOverrideChange(
                                guild_id=current_guild,
                                channel_id=channel_id,
                                inherit=False,
                                character_id=card_id,
                            )
                        )
            update_chat_profiles(
                active_conn,
                ChatProfilesUpdate(
                    expected_revision=revision,
                    default_character_id=default_character_id,
                    context_tokens=context_tokens,
                    context_messages=context_messages,
                    channel_overrides=tuple(changes),
                ),
                actor=PANEL_ACTOR,
                now=now,
                require_catalog=True,
            )

    @app.post("/chat/profiles")
    async def chat_profiles_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error
        try:
            revision = _parse_strict_int(form.get("revision"))
            raw_default = form.get("default_character_id", "")
            if not isinstance(raw_default, str):
                raise ValueError()
            cleaned_default = raw_default.strip()
            default_character_id = (
                None
                if cleaned_default in ("", "builtin")
                else _parse_strict_int(cleaned_default)
            )
            context_tokens = _parse_strict_int(form.get("context_tokens"))
            context_messages = _parse_strict_int(form.get("context_messages"))
            raw_guild = form.get("guild_id", "")
            if not isinstance(raw_guild, str):
                raise ValueError()
            submitted_guild_id = raw_guild.strip()

            raw_overrides: list[tuple[str, str]] = []
            for key, val in form.multi_items():
                if not key.startswith("channel_override:"):
                    continue
                if not isinstance(val, str):
                    raise ValueError()
                cid = key[len("channel_override:") :].strip()
                if not cid:
                    raise ValueError()
                raw_overrides.append((cid, val))

            await run_in_threadpool(
                _save_chat_profiles,
                revision=revision,
                default_character_id=default_character_id,
                context_tokens=context_tokens,
                context_messages=context_messages,
                submitted_guild_id=submitted_guild_id,
                raw_overrides=raw_overrides,
            )
        except ChatSettingsConflictError:
            return await run_in_threadpool(
                _chat_page,
                request,
                error="Settings changed. Reload and try again.",
                status_code=409,
            )
        except ChatSettingsValidationError as exc:
            msg = (
                _truncate_panel_error(str(exc))
                if exc.category == "insufficient_context_for_tools"
                else "Invalid assistant or context settings. Check the selections and try again."
            )
            return await run_in_threadpool(
                _chat_page,
                request,
                error=msg,
                status_code=400,
            )
        except (ChatSettingsError, ValueError, TypeError):
            return await run_in_threadpool(
                _chat_page,
                request,
                error="Invalid assistant or context settings. Check the selections and try again.",
                status_code=400,
            )
        except sqlite3.Error:
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        return RedirectResponse("/chat?notice=chat-profiles-saved", status_code=303)

    def _save_chat_tools(
        *,
        revision: int,
        tools_enabled: bool,
        tool_turn_timeout_s: int,
        web_search_timeout_s: int,
        tool_output_bytes: int,
        web_search_max_results: int,
        web_search_requests_per_minute: int,
        submitted_guild_id: str,
        raw_toggles: list[tuple[str, str, bool]],
    ) -> None:
        now = clock().astimezone(timezone.utc)
        with db_lock:
            current_guild = _current_guild_id(active_conn)
            if submitted_guild_id and submitted_guild_id != current_guild:
                raise ChatSettingsValidationError(
                    "guild_mismatch",
                    "Server changed; reload and try again.",
                )
            changes: list[ChannelToolChange] = []
            if raw_toggles:
                if current_guild is None:
                    raise ChatSettingsValidationError(
                        "guild_missing",
                        "No active server is connected.",
                    )
                for channel_id, tool_name, enabled in raw_toggles:
                    changes.append(
                        ChannelToolChange(
                            guild_id=current_guild,
                            channel_id=channel_id,
                            tool_name=tool_name,
                            enabled=enabled,
                        )
                    )
            update_chat_tools(
                active_conn,
                ChatToolsUpdate(
                    expected_revision=revision,
                    tools_enabled=tools_enabled,
                    tool_turn_timeout_s=tool_turn_timeout_s,
                    web_search_timeout_s=web_search_timeout_s,
                    tool_output_bytes=tool_output_bytes,
                    web_search_max_results=web_search_max_results,
                    web_search_requests_per_minute=web_search_requests_per_minute,
                    channel_tools=tuple(changes),
                ),
                registered_tools=registered_tool_names(),
                actor=PANEL_ACTOR,
                now=now,
                require_catalog_for_enable=True,
            )

    @app.post("/chat/tools")
    async def chat_tools_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error
        try:
            items = list(form.multi_items())
            single_fields: dict[str, str] = {}
            raw_toggles: list[tuple[str, str, bool]] = []
            seen_toggle_pairs: set[tuple[str, str]] = set()
            valid_single_keys = frozenset(
                {
                    "csrf_token",
                    "revision",
                    "guild_id",
                    "tools_enabled",
                    "tool_turn_timeout_s",
                    "web_search_timeout_s",
                    "tool_output_bytes",
                    "web_search_max_results",
                    "web_search_requests_per_minute",
                }
            )
            for key, val in items:
                if not isinstance(val, str):
                    raise ValueError("Invalid form value")
                if key.startswith("channel_tool:"):
                    parts = key.split(":")
                    if len(parts) != 3:
                        raise ValueError("Invalid channel tool key")
                    cid = parts[1].strip()
                    tname = parts[2].strip()
                    if not cid or not tname:
                        raise ValueError("Empty channel or tool name")
                    pair = (cid, tname)
                    if pair in seen_toggle_pairs:
                        raise ValueError("Duplicate channel tool toggle")
                    seen_toggle_pairs.add(pair)
                    cleaned_val = val.strip().lower()
                    if cleaned_val == "on":
                        raw_toggles.append((cid, tname, True))
                    elif cleaned_val == "off":
                        raw_toggles.append((cid, tname, False))
                    elif cleaned_val == "keep":
                        pass
                    else:
                        raise ValueError("Invalid channel tool toggle value")
                elif key in valid_single_keys:
                    if key in single_fields:
                        raise ValueError("Duplicate form field")
                    single_fields[key] = val
                else:
                    raise ValueError("Unknown form field")

            revision = _parse_strict_int(single_fields.get("revision"))
            if "tools_enabled" not in single_fields:
                tools_enabled = False
            else:
                parsed_master = _parse_bool_form(single_fields["tools_enabled"])
                if parsed_master is None:
                    raise ValueError("Invalid tools_enabled value")
                tools_enabled = parsed_master
            tool_turn_timeout_s = _parse_strict_int(single_fields.get("tool_turn_timeout_s"))
            web_search_timeout_s = _parse_strict_int(single_fields.get("web_search_timeout_s"))
            tool_output_bytes = _parse_strict_int(single_fields.get("tool_output_bytes"))
            web_search_max_results = _parse_strict_int(single_fields.get("web_search_max_results"))
            web_search_rpm = _parse_strict_int(single_fields.get("web_search_requests_per_minute"))
            submitted_guild_id = single_fields.get("guild_id", "").strip()

            await run_in_threadpool(
                _save_chat_tools,
                revision=revision,
                tools_enabled=tools_enabled,
                tool_turn_timeout_s=tool_turn_timeout_s,
                web_search_timeout_s=web_search_timeout_s,
                tool_output_bytes=tool_output_bytes,
                web_search_max_results=web_search_max_results,
                web_search_requests_per_minute=web_search_rpm,
                submitted_guild_id=submitted_guild_id,
                raw_toggles=raw_toggles,
            )
        except ChatSettingsConflictError:
            return await run_in_threadpool(
                _chat_page,
                request,
                error="Settings changed. Reload and try again.",
                status_code=409,
            )
        except ChatSettingsValidationError as exc:
            msg = (
                _truncate_panel_error(str(exc))
                if exc.category
                in (
                    "insufficient_context_for_tools",
                    "invalid_tool_timeout_combination",
                    "invalid_web_search_timeout",
                    "invalid_tool_turn_timeout",
                    "invalid_tool_output_bytes",
                    "invalid_web_search_max_results",
                    "invalid_web_search_rpm",
                )
                else "Invalid tool settings. Check the budgets and channel toggles and try again."
            )
            return await run_in_threadpool(
                _chat_page,
                request,
                error=msg,
                status_code=400,
            )
        except (ChatSettingsError, ValueError, TypeError):
            return await run_in_threadpool(
                _chat_page,
                request,
                error="Invalid tool settings. Check the budgets and channel toggles and try again.",
                status_code=400,
            )
        except sqlite3.Error:
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        return RedirectResponse("/chat?notice=chat-tools-saved", status_code=303)

    @app.post("/chat")
    async def chat_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error
        disable = form.get("action") == "disable"
        try:
            revision = int(str(form.get("revision", "")))
            if disable:
                await run_in_threadpool(_disable_chat, revision)
            else:
                raw_key = form.get("api_key", "")
                if not isinstance(raw_key, str):
                    raise ValueError()
                clear = form.get("clear_key") == "on"
                if clear and raw_key.strip():
                    raise ValueError()
                key_action = KeyAction.CLEAR if clear else (
                    KeyAction.REPLACE if raw_key.strip() else KeyAction.RETAIN
                )
                update = ChatSettingsUpdate(
                    expected_revision=revision, enabled=form.get("enabled") == "on",
                    fallback_reply=form.get("fallback_reply", ""),
                    base_url=form.get("base_url"), model=form.get("model"),
                    key_action=key_action, api_key=raw_key if key_action == KeyAction.REPLACE else None,
                )
                prepared = await run_in_threadpool(_prepare_chat_update, update)
                if prepared.requires_probe:
                    await app.state.chat_provider.probe(
                        prepared.base_url, prepared.model, prepared.probe_api_key,
                    )
                await run_in_threadpool(_commit_chat_update, prepared)
        except ChatSettingsConflictError:
            return await run_in_threadpool(
                _chat_page, request, error="Settings changed. Reload and try again.", status_code=409,
            )
        except ChatProviderError as exc:
            logger.warning("chat verification failed", extra={"category": exc.category})
            return await run_in_threadpool(
                _chat_page, request,
                error="Provider verification failed. Settings were not saved.",
                status_code=400,
            )
        except (ChatSettingsError, ValueError, TypeError):
            return await run_in_threadpool(
                _chat_page, request,
                error="Invalid settings. Check the fields. Replace or clear an unreadable key before enabling or changing provider.",
                status_code=400,
            )
        except sqlite3.Error:
            return PlainTextResponse("Chat settings unavailable.", status_code=503)
        notice = "chat-disabled" if disable else "chat-saved"
        return RedirectResponse(f"/chat?notice={notice}", status_code=303)

    @app.get("/settings")
    async def settings_get(request: Request) -> Response:
        current_token = getattr(request.state, "session_token", None)
        try:
            with db_lock:
                sessions = _load_sessions_view(
                    active_conn, session_secret, current_token, now=clock()
                )
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return templates.TemplateResponse(
            request,
            "settings.html",
            _template_ctx(
                request,
                sessions=sessions,
                password_error=None,
                session_error=None,
                username_error=None,
                login_username=login_username,
            ),
        )

    @app.post("/settings/username")
    async def settings_username_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_username = form.get("username")
        current_token = getattr(request.state, "session_token", None)
        username_error: str | None = None
        normalized_username: str | None = None
        try:
            normalized_username = normalize_login_username(raw_username)
        except LoginUsernameError as exc:
            username_error = str(exc)

        if username_error is None:
            assert normalized_username is not None
            now_iso = clock().astimezone(timezone.utc).isoformat()
            try:
                with db_lock:
                    with transaction(active_conn):
                        previous = set_login_username(active_conn, normalized_username)
                        change = json.dumps(
                            {"previous": previous, "selected": normalized_username},
                            sort_keys=True,
                        )
                        active_conn.execute(
                            "INSERT INTO audit_log (at, actor, action, target, change_json) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (
                                now_iso,
                                PANEL_ACTOR,
                                "panel.login_username.set",
                                LOGIN_USERNAME_CONFIG_KEY,
                                change,
                            ),
                        )
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return RedirectResponse("/settings?notice=login-username-saved", status_code=303)

        try:
            with db_lock:
                sessions = _load_sessions_view(
                    active_conn, session_secret, current_token, now=clock()
                )
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
        return templates.TemplateResponse(
            request,
            "settings.html",
            _template_ctx(
                request,
                sessions=sessions,
                password_error=None,
                session_error=None,
                username_error=username_error,
                login_username=login_username,
            ),
            status_code=400,
        )

    @app.post("/settings/password")
    async def settings_password_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_current = form.get("current_password")
        raw_new = form.get("new_password")
        raw_confirm = form.get("confirm")
        current_password = raw_current if isinstance(raw_current, str) else ""
        new_password = raw_new if isinstance(raw_new, str) else ""
        confirm = raw_confirm if isinstance(raw_confirm, str) else ""

        client_ip = request.client.host if request.client is not None else "unknown"
        current_token = getattr(request.state, "session_token", None)
        errors: dict[str, str] = {}
        initial_hash: str | None = None
        throttled = False

        async with login_lock:
            now = clock()
            try:
                with db_lock:
                    prune_login_failures(active_conn, now=now)
                    prior_failures = count_recent_failures(
                        active_conn, SETTINGS_PASSWORD_ACCOUNT, now=now
                    )
                    initial_hash = get_credential_hash(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

            if prior_failures >= SETTINGS_PASSWORD_MAX_FAILURES:
                throttled = True
            else:
                delay = login_failure_delay(prior_failures)
                if delay > 0:
                    await sleep(delay)

                current_ok = (
                    bool(current_password)
                    and initial_hash is not None
                    and await run_in_threadpool(
                        verify_password, current_password, initial_hash
                    )
                )

                if not current_ok:
                    try:
                        with db_lock:
                            _record_settings_password_failure(
                                active_conn,
                                client_ip=client_ip,
                                now=clock(),
                            )
                    except sqlite3.OperationalError:
                        return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
                    errors["current_password"] = "Current password is incorrect."

        if throttled:
            try:
                with db_lock:
                    sessions = _load_sessions_view(
                        active_conn, session_secret, current_token, now=clock()
                    )
                    login_username = get_login_username(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "settings.html",
                _template_ctx(
                    request,
                    sessions=sessions,
                    password_error="Too many failed password attempts. Try again in 15 minutes.",
                    session_error=None,
                    username_error=None,
                    login_username=login_username,
                ),
                status_code=429,
                headers={"Retry-After": "900"},
            )

        try:
            validate_password_policy(new_password)
        except PasswordPolicyError as exc:
            errors["new_password"] = str(exc)

        if not hmac.compare_digest(new_password.encode("utf-8"), confirm.encode("utf-8")):
            errors["confirm"] = "Passwords do not match."

        if errors:
            try:
                with db_lock:
                    sessions = _load_sessions_view(
                        active_conn, session_secret, current_token, now=clock()
                    )
                    login_username = get_login_username(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "settings.html",
                _template_ctx(
                    request,
                    sessions=sessions,
                    field_errors=errors,
                    password_error=None,
                    session_error=None,
                    username_error=None,
                    login_username=login_username,
                ),
                status_code=400,
            )

        password_hash = await run_in_threadpool(hash_password, new_password)
        rotated = False
        try:
            async with login_lock:
                with db_lock:
                    with transaction(active_conn):
                        latest_hash = get_credential_hash(active_conn)
                        if (
                            initial_hash is not None
                            and latest_hash is not None
                            and hmac.compare_digest(
                                initial_hash.encode("utf-8"),
                                latest_hash.encode("utf-8"),
                            )
                        ):
                            set_credential(
                                active_conn,
                                new_password,
                                actor=PANEL_ACTOR,
                                overwrite=True,
                                now=clock(),
                                _precomputed_hash=password_hash,
                            )
                            clear_login_failures(
                                active_conn, SETTINGS_PASSWORD_ACCOUNT
                            )
                            rotated = True
                        else:
                            _record_settings_password_failure(
                                active_conn,
                                client_ip=client_ip,
                                now=clock(),
                            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if not rotated:
            try:
                with db_lock:
                    sessions = _load_sessions_view(
                        active_conn, session_secret, current_token, now=clock()
                    )
                    login_username = get_login_username(active_conn)
            except sqlite3.OperationalError:
                return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)
            return templates.TemplateResponse(
                request,
                "settings.html",
                _template_ctx(
                    request,
                    sessions=sessions,
                    field_errors={"current_password": "Current password is incorrect."},
                    password_error=None,
                    session_error=None,
                    username_error=None,
                    login_username=login_username,
                ),
                status_code=400,
            )

        response = RedirectResponse("/login?notice=password-changed", status_code=303)
        response.delete_cookie(
            key=cookie_name,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    @app.post("/settings/sessions/revoke")
    async def settings_session_revoke_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        raw_session_id = form.get("session_id")
        session_id = raw_session_id.strip() if isinstance(raw_session_id, str) else ""
        current_token = getattr(request.state, "session_token", None)

        try:
            with db_lock:
                revoked, was_current = revoke_session_by_id(
                    active_conn,
                    session_secret,
                    session_id,
                    current_token=current_token,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )
                sessions = (
                    []
                    if revoked
                    else _load_sessions_view(
                        active_conn, session_secret, current_token, now=clock()
                    )
                )
                login_username = get_login_username(active_conn)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        if not revoked:
            return templates.TemplateResponse(
                request,
                "settings.html",
                _template_ctx(
                    request,
                    sessions=sessions,
                    password_error=None,
                    session_error="Session not found or already expired.",
                    username_error=None,
                    login_username=login_username,
                ),
                status_code=404,
            )

        if was_current:
            response = RedirectResponse("/login?notice=session-revoked", status_code=303)
            response.delete_cookie(
                key=cookie_name,
                path="/",
                httponly=True,
                samesite="lax",
                secure=secure_cookie,
            )
            return response

        return RedirectResponse("/settings?notice=session-revoked-other", status_code=303)

    @app.post("/settings/sessions/revoke-all")
    async def settings_sessions_revoke_all_post(request: Request) -> Response:
        form = await request.form()
        csrf_error = _check_csrf(request, form.get("csrf_token"))
        if csrf_error is not None:
            return csrf_error

        try:
            with db_lock:
                revoke_all_sessions_audited(
                    active_conn,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        response = RedirectResponse("/login?notice=signed-out-everywhere", status_code=303)
        response.delete_cookie(
            key=cookie_name,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return response

    register_reaction_role_routes(
        app,
        conn=active_conn,
        db_lock=db_lock,
        templates=templates,
        template_ctx=_template_ctx,
        check_csrf=_check_csrf,
        clock=clock,
        truncate_error=_truncate_panel_error,
    )

    return app
