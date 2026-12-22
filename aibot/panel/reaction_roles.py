"""FastAPI routes and view builders for reaction-role board management."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import secrets
import sqlite3
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from aibot.core.reaction_roles import (
    MAX_BINDINGS,
    MAX_DESCRIPTION_LENGTH,
    MAX_TITLE_LENGTH,
    BindingInput,
    BoardRecord,
    CatalogStatus,
    GuildEmojiRecord,
    GuildRoleRecord,
    ReactionRoleCatalogUnavailableError,
    ReactionRoleConflictError,
    ReactionRoleNotFoundError,
    ReactionRoleValidationError,
    create_board,
    enable_board,
    get_board,
    get_catalog_status,
    list_bindings,
    list_board_channels,
    list_boards,
    list_guild_emojis,
    list_guild_roles,
    pause_board,
    request_board_delete,
    request_board_retry,
    stage_board_edit,
)
from aibot.panel.auth import PANEL_ACTOR

_DB_BUSY_MESSAGE = "Service temporarily unavailable: database busy"
_BOARD_CONFLICT_ERROR = (
    "This board changed while you were editing or cannot be updated in its current state. "
    "Reload to review the latest state."
)


def _feature_status(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        "SELECT desired, revision, applied_revision, status, reason "
        "FROM features WHERE key = 'reaction_roles'"
    ).fetchone()
    if row is None:
        return {
            "desired": False,
            "revision": 0,
            "applied_revision": 0,
            "status": "disabled",
            "reason": None,
            "enabled": False,
        }
    desired = bool(row["desired"])
    status = str(row["status"])
    return {
        "desired": desired,
        "revision": int(row["revision"]),
        "applied_revision": int(row["applied_revision"]),
        "status": status,
        "reason": str(row["reason"]) if row["reason"] is not None else None,
        "enabled": desired and status in ("applied", "pending"),
    }


def _members_intent_banner(catalog: CatalogStatus) -> dict[str, Any]:
    if catalog.members_intent_status == "enabled":
        return {
            "severity": "info",
            "delayed": False,
            "title": "Immediate rejoin restore active",
            "detail": "Server Members Intent is enabled. Rejoining members have eligible roles restored on join.",
        }
    if catalog.members_intent_status == "dropped":
        return {
            "severity": "warning",
            "delayed": True,
            "title": "Rejoin restore delayed",
            "detail": (
                "Server Members Intent was dropped during startup fallback after Discord rejected 4014. "
                "Normal reaction handling continues; rejoin restores run on the next READY or enable sweep."
            ),
        }
    return {
        "severity": "info",
        "delayed": True,
        "title": "Rejoin restore delayed",
        "detail": (
            "Server Members Intent is off (AIBOT_REACTION_ROLES_MEMBER_INTENT is not enabled). "
            "Normal reaction handling continues; rejoin restores run on the next READY or enable sweep."
        ),
    }


def _sync_summary(board: BoardRecord) -> str:
    if board.delete_requested:
        if board.state == "error":
            return "Deletion failed (retry available)"
        return "Deleting Discord message and retiring sources"
    if board.message_id is None:
        if board.post_attempt_state == "uncertain":
            return "Recovering uncertain post from channel history"
        if board.post_attempt_state == "lookup_empty":
            return "Post not found in history (click Retry to post)"
        if board.state == "error":
            return "Post failed (retry available)"
        return "Posting message to Discord"
    if board.state == "invalid":
        return "Invalidated (tracked Discord message or channel removed)"
    if board.has_pending_edit:
        if board.state == "error":
            return f"Edit rev {board.revision} failed (applied rev {board.applied_revision} still active)"
        return f"Syncing edit rev {board.revision} (applied rev {board.applied_revision})"
    if board.revision != board.applied_revision:
        return f"Applying rev {board.revision} (applied rev {board.applied_revision})"
    if board.needs_seed_repair and board.needs_catchup:
        return "Seed repair and reaction catch-up pending"
    if board.needs_seed_repair:
        return "Reaction seed repair pending"
    if board.needs_catchup:
        return "Reaction catch-up scan pending"
    return f"In sync (rev {board.applied_revision})"


def _jump_url(board: BoardRecord) -> str | None:
    if not board.message_id:
        return None
    return f"https://discord.com/channels/{board.guild_id}/{board.channel_id}/{board.message_id}"


def _format_role_view(role: GuildRoleRecord) -> dict[str, Any]:
    unlocked_names = [f"#{ch['name']}" for ch in role.unlocked_channels]
    return {
        "role_id": role.role_id,
        "name": role.name,
        "color": role.color,
        "position": role.position,
        "eligible": role.eligible,
        "eligibility_reason": role.eligibility_reason,
        "unlocked_channels": list(role.unlocked_channels),
        "unlocked_summary": ", ".join(unlocked_names) if unlocked_names else "None",
    }


def _format_emoji_view(emoji: GuildEmojiRecord) -> dict[str, Any]:
    prefix = "a" if emoji.animated else ""
    return {
        "emoji_id": emoji.emoji_id,
        "name": emoji.name,
        "animated": emoji.animated,
        "available": emoji.available,
        "usable": emoji.usable,
        "token": f"<{prefix}:{emoji.name}:{emoji.emoji_id}>",
        "value": f"{emoji.name}:{emoji.emoji_id}",
    }


def _parse_bindings_form(items: list[tuple[str, Any]]) -> tuple[list[BindingInput], list[dict[str, str]]]:
    emojis: list[str] = []
    role_ids: list[str] = []
    positions: list[str] = []
    for key, val in items:
        text = str(val) if isinstance(val, str) else ""
        if key == "binding_emoji":
            emojis.append(text)
        elif key == "binding_role_id":
            role_ids.append(text)
        elif key == "binding_position":
            positions.append(text)

    row_count = max(len(emojis), len(role_ids), len(positions))
    bindings: list[BindingInput] = []
    retained: list[dict[str, str]] = []
    has_explicit_positions = len(positions) > 0

    for idx in range(row_count):
        raw_emoji = emojis[idx] if idx < len(emojis) else ""
        raw_role = role_ids[idx] if idx < len(role_ids) else ""
        raw_pos = positions[idx] if idx < len(positions) else ""

        if not raw_emoji.strip() and not raw_role.strip() and not raw_pos.strip():
            continue

        if has_explicit_positions:
            try:
                pos = int(raw_pos.strip())
            except ValueError:
                pos = -1
        else:
            pos = len(bindings)

        bindings.append(
            BindingInput(
                position=pos,
                emoji_input=raw_emoji.strip(),
                role_id=raw_role.strip(),
            )
        )
        retained.append(
            {
                "position": str(pos),
                "emoji": raw_emoji.strip(),
                "role_id": raw_role.strip(),
            }
        )

    return (bindings, retained)


def _parse_int_field(raw: Any) -> int | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def _build_error_summary(field_errors: dict[str, str]) -> list[dict[str, str]]:
    summary: list[dict[str, str]] = []
    label_map = {
        "channel_id": ("board-channel_id", "Channel"),
        "title": ("board-title", "Title"),
        "description": ("board-description", "Description"),
        "bindings": ("board-bindings", "Bindings"),
    }
    for key, message in field_errors.items():
        if key in label_map:
            target_id, label = label_map[key]
        else:
            target_id = f"board-{key.replace('.', '-')}"
            label = key.replace(".", " ").capitalize()
        summary.append({"field": key, "target_id": target_id, "label": label, "message": message})
    return summary


def register_reaction_role_routes(
    app: FastAPI,
    *,
    conn: sqlite3.Connection,
    db_lock: threading.Lock,
    templates: Jinja2Templates,
    template_ctx: Callable[..., dict[str, Any]],
    check_csrf: Callable[[Request, Any], Response | None],
    clock: Callable[[], datetime],
    truncate_error: Callable[[str], str],
) -> None:
    """Attach all ``/reaction-roles`` routes to the FastAPI admin panel application."""

    def _load_shared_context(now: datetime) -> dict[str, Any]:
        feature = _feature_status(conn)
        catalog = get_catalog_status(conn, now=now)
        guild_id = catalog.guild_id
        channels = list_board_channels(conn, guild_id) if guild_id else []
        roles = [_format_role_view(r) for r in list_guild_roles(conn, guild_id)] if guild_id else []
        emojis = (
            [_format_emoji_view(e) for e in list_guild_emojis(conn, guild_id)] if guild_id else []
        )
        return {
            "feature": feature,
            "catalog": catalog,
            "guild_id": guild_id,
            "members_banner": _members_intent_banner(catalog),
            "channels": channels,
            "channels_by_id": {c["channel_id"]: c for c in channels},
            "roles": roles,
            "roles_by_id": {r["role_id"]: r for r in roles},
            "emojis": emojis,
            "read_only": not feature["enabled"],
            "max_title_length": MAX_TITLE_LENGTH,
            "max_description_length": MAX_DESCRIPTION_LENGTH,
            "max_bindings": MAX_BINDINGS,
        }

    def _render_list_page(
        request: Request,
        *,
        error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        try:
            with db_lock:
                shared = _load_shared_context(clock())
                guild_id = shared["guild_id"]
                raw_boards = list_boards(conn, guild_id=guild_id) if guild_id else []
                boards_view: list[dict[str, Any]] = []
                for b in raw_boards:
                    ch = shared["channels_by_id"].get(b.channel_id)
                    applied_bindings = list_bindings(conn, b.id)
                    binding_warnings = [
                        bn for bn in applied_bindings if bn.warning_code is not None
                    ]
                    boards_view.append(
                        {
                            "board": b,
                            "channel_name": ch["name"] if ch else b.channel_id,
                            "jump_url": _jump_url(b),
                            "sync_summary": _sync_summary(b),
                            "applied_binding_count": len(applied_bindings),
                            "binding_warning_count": len(binding_warnings),
                            "has_fresh_add_bindings": any(
                                bn.require_fresh_add for bn in applied_bindings
                            ),
                        }
                    )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        return templates.TemplateResponse(
            request,
            "reaction_roles.html",
            template_ctx(
                request,
                status_code=status_code,
                boards=boards_view,
                error=error,
                **shared,
            ),
            status_code=status_code,
        )

    def _render_new_page(
        request: Request,
        *,
        form_values: dict[str, Any] | None = None,
        field_errors: dict[str, str] | None = None,
        error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        try:
            with db_lock:
                shared = _load_shared_context(clock())
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        values = (
            dict(form_values)
            if form_values is not None
            else {
                "create_key": f"rr_{secrets.token_hex(12)}",
                "channel_id": shared["channels"][0]["channel_id"] if shared["channels"] else "",
                "title": "",
                "description": "",
                "bindings": [{"position": "0", "emoji": "", "role_id": ""}],
            }
        )
        if not values.get("bindings"):
            values["bindings"] = [{"position": "0", "emoji": "", "role_id": ""}]

        errs = dict(field_errors or {})
        return templates.TemplateResponse(
            request,
            "reaction_role_new.html",
            template_ctx(
                request,
                status_code=status_code,
                mode="create",
                form_action="/reaction-roles/new",
                form_values=values,
                field_errors=errs,
                error_summary=_build_error_summary(errs),
                error=error,
                can_submit=(not shared["read_only"]) and shared["catalog"].fresh,
                **shared,
            ),
            status_code=status_code,
        )

    def _render_detail_page(
        request: Request,
        board_id: int,
        *,
        form_values: dict[str, Any] | None = None,
        field_errors: dict[str, str] | None = None,
        error: str | None = None,
        conflict_error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        try:
            with db_lock:
                shared = _load_shared_context(clock())
                guild_id = shared["guild_id"]
                board = get_board(conn, board_id, guild_id=guild_id) if guild_id else None
                if board is None:
                    return PlainTextResponse("Not Found", status_code=404)
                applied_bindings = list_bindings(conn, board.id)
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        ch = shared["channels_by_id"].get(board.channel_id)
        roles_by_id = shared["roles_by_id"]

        applied_views: list[dict[str, Any]] = []
        for b in applied_bindings:
            role = roles_by_id.get(b.role_id)
            applied_views.append(
                {
                    "binding": b,
                    "role_name": role["name"] if role else b.role_id,
                    "role_eligible": role["eligible"] if role else False,
                    "role_reason": role["eligibility_reason"] if role else "Role missing from catalog.",
                    "unlocked_summary": role["unlocked_summary"] if role else "None",
                }
            )

        staged_views: list[dict[str, Any]] = []
        if board.staged_edit is not None:
            for sb in board.staged_edit.bindings:
                role = roles_by_id.get(sb.role_id)
                staged_views.append(
                    {
                        "position": sb.position,
                        "emoji_value": sb.emoji_value,
                        "role_id": sb.role_id,
                        "role_name": role["name"] if role else sb.role_id,
                    }
                )

        if form_values is None:
            if board.staged_edit is not None and board.has_pending_edit:
                initial_bindings = [
                    {
                        "position": str(sb.position),
                        "emoji": sb.emoji_value,
                        "role_id": sb.role_id,
                    }
                    for sb in board.staged_edit.bindings
                ]
            elif applied_bindings:
                initial_bindings = [
                    {
                        "position": str(b.position),
                        "emoji": b.emoji_value,
                        "role_id": b.role_id,
                    }
                    for b in applied_bindings
                ]
            elif board.staged_edit is not None:
                initial_bindings = [
                    {
                        "position": str(sb.position),
                        "emoji": sb.emoji_value,
                        "role_id": sb.role_id,
                    }
                    for sb in board.staged_edit.bindings
                ]
            else:
                initial_bindings = [{"position": "0", "emoji": "", "role_id": ""}]

            values: dict[str, Any] = {
                "revision": str(board.revision),
                "channel_id": board.channel_id,
                "title": board.title,
                "description": board.description,
                "bindings": initial_bindings,
            }
        else:
            values = dict(form_values)
            if not values.get("bindings"):
                values["bindings"] = [{"position": "0", "emoji": "", "role_id": ""}]

        errs = dict(field_errors or {})
        can_edit = (
            not shared["read_only"]
            and shared["catalog"].fresh
            and not board.delete_requested
            and board.state != "invalid"
        )
        can_retry = (
            not shared["read_only"]
            and (
                (board.delete_requested and board.state == "error" and not board.has_pending_retry)
                or (
                    not board.delete_requested
                    and (
                        board.state == "error"
                        or board.needs_seed_repair
                        or board.post_attempt_state in ("uncertain", "lookup_empty")
                        or board.warning_code is not None
                    )
                )
            )
        )

        return templates.TemplateResponse(
            request,
            "reaction_role_detail.html",
            template_ctx(
                request,
                status_code=status_code,
                mode="edit",
                form_action=f"/reaction-roles/{board.id}",
                board=board,
                channel_name=ch["name"] if ch else board.channel_id,
                jump_url=_jump_url(board),
                sync_summary=_sync_summary(board),
                applied_bindings=applied_views,
                staged_bindings=staged_views,
                form_values=values,
                field_errors=errs,
                error_summary=_build_error_summary(errs),
                error=error,
                conflict_error=conflict_error,
                can_submit=can_edit,
                can_retry=can_retry,
                **shared,
            ),
            status_code=status_code,
        )

    @app.get("/reaction-roles")
    async def reaction_roles_list_get(request: Request) -> Response:
        return await run_in_threadpool(_render_list_page, request)

    @app.get("/reaction-roles/new")
    async def reaction_roles_new_get(request: Request) -> Response:
        return await run_in_threadpool(_render_new_page, request)

    @app.post("/reaction-roles/new")
    async def reaction_roles_new_post(request: Request) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_err = check_csrf(request, form.get("csrf_token"))
            if csrf_err is not None:
                return csrf_err
            items = list(form.multi_items())
            create_key = str(form.get("create_key") or "").strip()
            channel_id = str(form.get("channel_id") or "").strip()
            title = str(form.get("title") or "")
            description = str(form.get("description") or "")
        finally:
            await form.close()

        bindings, retained_bindings = _parse_bindings_form(items)
        retained_values = {
            "create_key": create_key or f"rr_{secrets.token_hex(12)}",
            "channel_id": channel_id,
            "title": title,
            "description": description,
            "bindings": retained_bindings,
        }

        def _do_create() -> tuple[BoardRecord, bool]:
            with db_lock:
                feature = _feature_status(conn)
                if not feature["enabled"]:
                    raise ReactionRoleConflictError(
                        "Enable the Reaction roles feature before creating a board."
                    )
                catalog = get_catalog_status(conn, now=clock())
                if not catalog.fresh or not catalog.guild_id:
                    raise ReactionRoleCatalogUnavailableError(
                        "Bot catalog is unavailable or stale. Wait for the bot to connect before posting."
                    )
                return create_board(
                    conn,
                    guild_id=catalog.guild_id,
                    channel_id=channel_id,
                    title=title,
                    description=description,
                    bindings=bindings,
                    create_key=create_key,
                    actor=PANEL_ACTOR,
                    require_fresh_catalog=True,
                    now=clock(),
                )

        try:
            board, duplicate = await run_in_threadpool(_do_create)
        except ReactionRoleValidationError as exc:
            return await run_in_threadpool(
                _render_new_page,
                request,
                form_values=retained_values,
                field_errors=exc.field_errors,
                error=truncate_error(str(exc)) if not exc.field_errors else None,
                status_code=422,
            )
        except (ReactionRoleCatalogUnavailableError, ReactionRoleConflictError) as exc:
            return await run_in_threadpool(
                _render_new_page,
                request,
                form_values=retained_values,
                error=truncate_error(str(exc)),
                status_code=409,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        notice = "reaction-role-duplicate" if duplicate else "reaction-role-created"
        return RedirectResponse(f"/reaction-roles/{board.id}?notice={notice}", status_code=303)

    @app.get("/reaction-roles/{board_id}")
    async def reaction_roles_detail_get(request: Request, board_id: int) -> Response:
        return await run_in_threadpool(_render_detail_page, request, board_id)

    @app.post("/reaction-roles/{board_id}")
    async def reaction_roles_edit_post(request: Request, board_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_err = check_csrf(request, form.get("csrf_token"))
            if csrf_err is not None:
                return csrf_err
            items = list(form.multi_items())
            expected_revision = _parse_int_field(form.get("revision"))
            title = str(form.get("title") or "")
            description = str(form.get("description") or "")
        finally:
            await form.close()

        bindings, retained_bindings = _parse_bindings_form(items)
        retained_values = {
            "revision": str(expected_revision) if expected_revision is not None else "",
            "title": title,
            "description": description,
            "bindings": retained_bindings,
        }

        if expected_revision is None:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                form_values=retained_values,
                error="Missing board revision. Reload and try again.",
                status_code=400,
            )

        def _do_edit() -> BoardRecord:
            with db_lock:
                catalog = get_catalog_status(conn, now=clock())
                guild_id = catalog.guild_id
                if guild_id is None or get_board(conn, board_id, guild_id=guild_id) is None:
                    raise ReactionRoleNotFoundError("Board not found.")
                feature = _feature_status(conn)
                if not feature["enabled"]:
                    raise ReactionRoleConflictError(
                        "Reaction roles is disabled. Enable the module to edit boards."
                    )
                return stage_board_edit(
                    conn,
                    board_id=board_id,
                    guild_id=guild_id,
                    expected_revision=expected_revision,
                    title=title,
                    description=description,
                    bindings=bindings,
                    actor=PANEL_ACTOR,
                    require_fresh_catalog=True,
                    now=clock(),
                )

        try:
            board = await run_in_threadpool(_do_edit)
        except ReactionRoleNotFoundError:
            return PlainTextResponse("Not Found", status_code=404)
        except ReactionRoleValidationError as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                form_values=retained_values,
                field_errors=exc.field_errors,
                error=truncate_error(str(exc)) if not exc.field_errors else None,
                status_code=422,
            )
        except (ReactionRoleConflictError, ReactionRoleCatalogUnavailableError) as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                form_values=retained_values,
                conflict_error=truncate_error(str(exc)) or _BOARD_CONFLICT_ERROR,
                status_code=409,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        return RedirectResponse(
            f"/reaction-roles/{board.id}?notice=reaction-role-saved",
            status_code=303,
        )

    @app.post("/reaction-roles/{board_id}/toggle")
    async def reaction_roles_toggle_post(request: Request, board_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_err = check_csrf(request, form.get("csrf_token"))
            if csrf_err is not None:
                return csrf_err
            action = str(form.get("action") or "").strip().lower()
            raw_enabled = str(form.get("enabled") or "").strip()
            expected_revision = _parse_int_field(form.get("revision"))
        finally:
            await form.close()

        if action == "pause" or raw_enabled == "0":
            want_enable = False
        elif action == "enable" or raw_enabled == "1":
            want_enable = True
        else:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                error="Invalid toggle action.",
                status_code=400,
            )

        def _do_toggle() -> BoardRecord:
            with db_lock:
                catalog = get_catalog_status(conn, now=clock())
                guild_id = catalog.guild_id
                if guild_id is None or get_board(conn, board_id, guild_id=guild_id) is None:
                    raise ReactionRoleNotFoundError("Board not found.")
                feature = _feature_status(conn)
                if not feature["enabled"]:
                    raise ReactionRoleConflictError(
                        "Reaction roles is disabled. Enable the module to change board state."
                    )
                if not want_enable:
                    # Pause operates on the current row without revision-conflict 409 or catalog check.
                    return pause_board(
                        conn,
                        board_id=board_id,
                        guild_id=guild_id,
                        actor=PANEL_ACTOR,
                        now=clock(),
                    )
                if expected_revision is None:
                    raise ReactionRoleValidationError("Missing board revision.")
                return enable_board(
                    conn,
                    board_id=board_id,
                    guild_id=guild_id,
                    expected_revision=expected_revision,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )

        try:
            board = await run_in_threadpool(_do_toggle)
        except ReactionRoleNotFoundError:
            return PlainTextResponse("Not Found", status_code=404)
        except ReactionRoleValidationError as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                error=truncate_error(str(exc)),
                status_code=400,
            )
        except ReactionRoleConflictError as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                conflict_error=truncate_error(str(exc)),
                status_code=409,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        notice = "reaction-role-enabled" if want_enable else "reaction-role-paused"
        return RedirectResponse(f"/reaction-roles/{board.id}?notice={notice}", status_code=303)

    @app.post("/reaction-roles/{board_id}/retry")
    async def reaction_roles_retry_post(request: Request, board_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_err = check_csrf(request, form.get("csrf_token"))
            if csrf_err is not None:
                return csrf_err
            expected_revision = _parse_int_field(form.get("revision"))
        finally:
            await form.close()

        if expected_revision is None:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                error="Missing board revision.",
                status_code=400,
            )

        def _do_retry() -> BoardRecord:
            with db_lock:
                catalog = get_catalog_status(conn, now=clock())
                guild_id = catalog.guild_id
                if guild_id is None or get_board(conn, board_id, guild_id=guild_id) is None:
                    raise ReactionRoleNotFoundError("Board not found.")
                feature = _feature_status(conn)
                if not feature["enabled"]:
                    raise ReactionRoleConflictError(
                        "Reaction roles is disabled. Enable the module to retry operations."
                    )
                return request_board_retry(
                    conn,
                    board_id=board_id,
                    guild_id=guild_id,
                    expected_revision=expected_revision,
                    now=clock(),
                )

        try:
            board = await run_in_threadpool(_do_retry)
        except ReactionRoleNotFoundError:
            return PlainTextResponse("Not Found", status_code=404)
        except ReactionRoleConflictError as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                conflict_error=truncate_error(str(exc)),
                status_code=409,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        return RedirectResponse(
            f"/reaction-roles/{board.id}?notice=reaction-role-retried",
            status_code=303,
        )

    @app.post("/reaction-roles/{board_id}/delete")
    async def reaction_roles_delete_post(request: Request, board_id: int) -> Response:
        try:
            form = await request.form()
        except (HTTPException, MultiPartException, ValueError):
            return PlainTextResponse("Malformed form data", status_code=400)
        try:
            csrf_err = check_csrf(request, form.get("csrf_token"))
            if csrf_err is not None:
                return csrf_err
            expected_revision = _parse_int_field(form.get("revision"))
            confirmed = str(form.get("confirm_delete") or "").strip().lower() in {"1", "true", "yes", "on"}
        finally:
            await form.close()

        if expected_revision is None:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                error="Missing board revision.",
                status_code=400,
            )
        if not confirmed:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                error="Confirm message deletion and role retention consequences before deleting.",
                status_code=422,
            )

        def _do_delete() -> BoardRecord:
            with db_lock:
                catalog = get_catalog_status(conn, now=clock())
                guild_id = catalog.guild_id
                if guild_id is None or get_board(conn, board_id, guild_id=guild_id) is None:
                    raise ReactionRoleNotFoundError("Board not found.")
                feature = _feature_status(conn)
                if not feature["enabled"]:
                    raise ReactionRoleConflictError(
                        "Reaction roles is disabled. Enable the module to delete boards."
                    )
                board, _changed = request_board_delete(
                    conn,
                    board_id=board_id,
                    guild_id=guild_id,
                    expected_revision=expected_revision,
                    actor=PANEL_ACTOR,
                    now=clock(),
                )
                return board

        try:
            board = await run_in_threadpool(_do_delete)
        except ReactionRoleNotFoundError:
            return PlainTextResponse("Not Found", status_code=404)
        except ReactionRoleConflictError as exc:
            return await run_in_threadpool(
                _render_detail_page,
                request,
                board_id,
                conflict_error=truncate_error(str(exc)),
                status_code=409,
            )
        except sqlite3.OperationalError:
            return PlainTextResponse(_DB_BUSY_MESSAGE, status_code=503)

        return RedirectResponse(
            f"/reaction-roles/{board.id}?notice=reaction-role-deleting",
            status_code=303,
        )
