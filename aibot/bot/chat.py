"""Permanent chat reply path, independent of feature reconciliation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import hashlib
import re
from secrets import token_hex
import sqlite3
import time
from typing import Any

import aiohttp
import discord

from aibot.core.channels import channel_allowed
from aibot.core.chat_emoji import normalize_ack_emoji
from aibot.core.chat_prompt import (
    ResolvedProfile,
    ToolPromptBudgetError,
    TranscriptRecord,
    assemble_prompt,
    assemble_tool_prompt,
    is_factory_prompt_definition,
    resolve_profile,
    sanitize_char_name,
    sanitize_user_name,
)
from aibot.core.chat_privacy import (
    FAILURE_REPLY,
    PROMPT_LEAKAGE_REPLY,
    PrivacyContext,
    PromptLeakageGuard,
    filter_reply,
    literal_ip_reply,
)
from aibot.core.chat_provider import (
    ChatProviderError,
    DEFAULT_MAX_TOKENS,
    FullReply,
    MAX_TOOL_WIRE_BYTES,
    serialize_tool_request_bytes,
)
from aibot.core.chat_settings import (
    ChatSettingsRow,
    MAX_TOOL_TURN_TIMEOUT_S,
    capture_mention_snapshot,
    check_tool_turn_freshness,
    get_chat_settings_revision,
    load_runtime_chat_settings,
)
from aibot.core.chat_tools import (
    SEARCH_ANSWER_REPLY,
    SEARCH_FAILED_REPLY,
    SEARCH_REFERENCE_OVERHEAD_BYTES,
    SEARCH_STATUS_REPLIES,
    SEARCH_SUBJECT_REPLY,
    TOOL_MAX_CALLS,
    WEB_SEARCH_TOOL_NAME,
    SearchIntent,
    ToolSpec,
    build_runtime_tool_registry,
    classify_search_request,
    decide_search,
    derive_search_query,
    has_valid_tool_timeout_budget,
    is_repeat_search_request,
    is_search_denial,
    is_text_tool_call,
    measure_search_continuation_wire_bytes,
    run_tool_turn,
    sanitize_decision_text,
    strip_search_discord_tokens,
    strip_search_spoilers,
)
from aibot.core.config import Config
from aibot.core.db import read_transaction
from aibot.core.logging import get_logger
from aibot.core.searxng import SearxngClient

logger = get_logger(__name__)
HISTORY_FETCH_TIMEOUT_SECONDS = 5.0
DISCORD_STARTUP_TIMEOUT_SECONDS = 1.0
TYPING_REFRESH_INTERVAL_SECONDS = 5.0
TYPING_CALL_TIMEOUT_SECONDS = 1.0
REQUEST_TEXT_REPLY = "Please include some text in your reply."

_HAS_SNAPSHOT = 1 << 14  # Forwarded-message flag on Discord's wire format.
_CANNOT_REPLY_WITHOUT_READ_HISTORY = 160002
_MENTION_TOKEN_RE = re.compile(r"<(@[!&]?|#)([0-9]+)>")
_ALLOWED_MESSAGE_TYPE_VALUES = frozenset({0, 19, 20, 23})
_ALLOWED_MESSAGE_TYPE_NAMES = frozenset(
    {"default", "reply", "chat_input_command", "context_menu_command"}
)
_ALLOWED_MESSAGE_TYPES = frozenset(
    {
        discord.MessageType.default,
        discord.MessageType.reply,
        discord.MessageType.chat_input_command,
        discord.MessageType.context_menu_command,
    }
)


def _replies_to_bot(
    reference: discord.MessageReference | None,
    channel_id: int | None,
    bot_id: int,
) -> bool:
    if reference is None or channel_id is None or reference.channel_id != channel_id:
        return False
    target = reference.resolved
    if isinstance(target, discord.DeletedReferencedMessage):
        return False
    if target is None:
        target = reference.cached_message
    if target is None:
        logger.debug("reply_reference_unavailable", extra={"category": "reply_reference_unavailable"})
        return False
    return getattr(getattr(target, "author", None), "id", None) == bot_id


async def _add_acknowledgement(message: discord.Message, stored_emoji: str) -> None:
    try:
        emoji = normalize_ack_emoji(stored_emoji)
        await message.add_reaction(emoji)
        return
    except (TypeError, ValueError):
        category = "invalid_emoji"
    except discord.Forbidden:
        category = "ack_reaction_forbidden"
    except discord.HTTPException as exc:
        category = "invalid_emoji" if exc.code == 10014 else "ack_reaction_http"
    except TimeoutError:
        category = "ack_reaction_timeout"
    except (aiohttp.ClientError, OSError):
        category = "ack_reaction_network"
    except Exception:
        category = "ack_reaction_failed"
    logger.debug("chat acknowledgement failed", extra={"category": category})


async def _send_typing(channel: discord.abc.Messageable) -> float | None:
    try:
        await channel.typing()
        return asyncio.get_running_loop().time()
    except discord.Forbidden:
        category = "typing_forbidden"
    except TimeoutError:
        category = "typing_timeout"
    except Exception:
        category = "typing_failed"
    logger.debug("chat typing failed", extra={"category": category})
    return None


async def _start_discord_feedback(message: discord.Message, row: ChatSettingsRow) -> float | None:
    operations: dict[asyncio.Task[Any], str] = {}
    if row.ack_reaction_enabled:
        reaction = asyncio.create_task(_add_acknowledgement(message, row.ack_emoji))
        operations[reaction] = "ack_reaction_timeout"
    typing = None
    if row.typing_indicator_enabled:
        typing = asyncio.create_task(_send_typing(message.channel))
        operations[typing] = "typing_timeout"

    try:
        done, pending = await asyncio.wait(operations, timeout=DISCORD_STARTUP_TIMEOUT_SECONDS)
        for task in pending:
            logger.debug("chat feedback timed out", extra={"category": operations[task]})
    finally:
        for task in operations:
            if not task.done():
                task.cancel()
        await asyncio.gather(*operations, return_exceptions=True)
    if typing in done and not typing.cancelled():
        return typing.result()
    return None


async def _refresh_typing(channel: discord.abc.Messageable, started_at: float) -> None:
    loop = asyncio.get_running_loop()
    refresh_at = started_at + TYPING_REFRESH_INTERVAL_SECONDS
    while True:
        await asyncio.sleep(refresh_at - loop.time())
        refresh_at = loop.time() + TYPING_REFRESH_INTERVAL_SECONDS
        try:
            async with asyncio.timeout(TYPING_CALL_TIMEOUT_SECONDS):
                if await _send_typing(channel) is None:
                    return
        except TimeoutError:
            logger.debug("chat typing failed", extra={"category": "typing_timeout"})
            return


def build_mention_session_id(
    guild_id: int | str,
    channel_id: int | str,
    author_id: int | str,
) -> str:
    """Return a stable, opaque session id hashed from Discord IDs only."""
    payload = f"{int(guild_id)}:{int(channel_id)}:{int(author_id)}".encode("ascii")
    return f"aibot-{hashlib.sha256(payload).hexdigest()}"


def _author_display_name(author: Any) -> str | None:
    return (
        getattr(author, "display_name", None)
        or getattr(author, "global_name", None)
        or getattr(author, "name", None)
    )


def _check_read_message_history(message: Any) -> bool | None:
    """Return True/False if Read Message History permission is known, else None."""
    guild = getattr(message, "guild", None)
    me = getattr(guild, "me", None) if guild is not None else None
    channel = getattr(message, "channel", None)
    perms_fn = getattr(channel, "permissions_for", None) if channel is not None else None
    if me is None or not callable(perms_fn):
        return None
    try:
        perms = perms_fn(me)
    except Exception:
        return None
    raw = getattr(perms, "read_message_history", None)
    if raw is None:
        return None
    return bool(raw)


def _is_allowed_history_message_type(item: Any) -> bool:
    is_system = getattr(item, "is_system", None)
    if callable(is_system):
        try:
            if is_system():
                return False
        except Exception:
            return False

    msg_type = getattr(item, "type", None)
    if msg_type is None:
        return True
    if msg_type in _ALLOWED_MESSAGE_TYPES:
        return True
    if isinstance(msg_type, int) and not isinstance(msg_type, bool):
        return msg_type in _ALLOWED_MESSAGE_TYPE_VALUES
    if isinstance(msg_type, str):
        return msg_type in _ALLOWED_MESSAGE_TYPE_NAMES
    val = getattr(msg_type, "value", None)
    name = getattr(msg_type, "name", None)
    return val in _ALLOWED_MESSAGE_TYPE_VALUES or name in _ALLOWED_MESSAGE_TYPE_NAMES


def _resolve_mentions_locally(item: Any, text: str) -> str:
    """Resolve user, role, and channel mentions from message metadata and guild cache only."""
    guild = getattr(item, "guild", None)
    mentions = getattr(item, "mentions", None) or ()
    role_mentions = getattr(item, "role_mentions", None) or ()
    channel_mentions = getattr(item, "channel_mentions", None) or ()

    def _find_by_id(collection: Any, target_id: int) -> Any:
        for obj in collection:
            if getattr(obj, "id", None) == target_id:
                return obj
        return None

    def _resolve_member(uid: int) -> str | None:
        member = None
        if guild is not None:
            get_member = getattr(guild, "get_member", None)
            if callable(get_member):
                try:
                    member = get_member(uid)
                except Exception:
                    member = None
        if member is None:
            member = _find_by_id(mentions, uid)
        if member is None:
            return None
        name = _author_display_name(member)
        return f"@{name}" if isinstance(name, str) and name else None

    def _resolve_role(rid: int) -> str | None:
        role = None
        if guild is not None:
            get_role = getattr(guild, "get_role", None)
            if callable(get_role):
                try:
                    role = get_role(rid)
                except Exception:
                    role = None
        if role is None:
            role = _find_by_id(role_mentions, rid)
        name = getattr(role, "name", None) if role is not None else None
        return f"@{name}" if isinstance(name, str) and name else None

    def _resolve_channel(cid: int) -> str | None:
        ch = None
        if guild is not None:
            for attr in ("get_channel_or_thread", "get_channel", "_resolve_channel"):
                getter = getattr(guild, attr, None)
                if callable(getter):
                    try:
                        ch = getter(cid)
                    except Exception:
                        ch = None
                    if ch is not None:
                        break
        if ch is None:
            ch = _find_by_id(channel_mentions, cid)
        name = getattr(ch, "name", None) if ch is not None else None
        return f"#{name}" if isinstance(name, str) and name else None

    def _replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        entity_id = int(match.group(2))
        if prefix in ("@", "@!"):
            resolved = _resolve_member(entity_id)
        elif prefix == "@&":
            resolved = _resolve_role(entity_id)
        elif prefix == "#":
            resolved = _resolve_channel(entity_id)
        else:
            resolved = None
        return resolved if resolved is not None else match.group(0)

    return _MENTION_TOKEN_RE.sub(_replace, text)


def _clean_ambient_text(item: Any, bot_mention_re: re.Pattern[str]) -> str:
    raw = getattr(item, "content", None)
    if not isinstance(raw, str) or not raw:
        return ""
    if bot_mention_re.search(raw):
        without_bot = bot_mention_re.sub("", raw)
        cleaned = _resolve_mentions_locally(item, without_bot)
    else:
        clean_content = getattr(item, "clean_content", None)
        if isinstance(clean_content, str):
            cleaned = clean_content
        else:
            cleaned = _resolve_mentions_locally(item, raw)
    return cleaned.strip()


def _history_replies_to_bot(item: Any, channel_id: int | None, bot_id: int) -> bool:
    msg_type = getattr(item, "type", None)
    is_reply = (
        msg_type is discord.MessageType.reply
        or msg_type == 19
        or msg_type == "reply"
        or getattr(msg_type, "value", None) == 19
        or getattr(msg_type, "name", None) == "reply"
    )
    if not is_reply:
        return False
    reference = getattr(item, "reference", None)
    if reference is None:
        return False
    ref_channel_id = getattr(reference, "channel_id", None)
    if channel_id is not None and ref_channel_id is not None and ref_channel_id != channel_id:
        return False
    target = getattr(reference, "resolved", None)
    if isinstance(target, discord.DeletedReferencedMessage):
        return False
    if target is None:
        target = getattr(reference, "cached_message", None)
    if target is None:
        return False
    return getattr(getattr(target, "author", None), "id", None) == bot_id


def filter_history_messages(
    raw_messages: Sequence[Any],
    *,
    bot_id: int,
    fallback_reply: str,
    channel_id: int | None = None,
) -> list[TranscriptRecord]:
    """Filter newest-first Discord history messages into typed transcript records."""
    bot_mention_re = re.compile(rf"<@!?{bot_id}>")
    posted_fallback = fallback_reply[:2000]
    records: list[TranscriptRecord] = []

    for item in raw_messages:
        if getattr(item, "webhook_id", None) is not None:
            continue
        if not _is_allowed_history_message_type(item):
            continue
        author = getattr(item, "author", None)
        author_id = getattr(author, "id", None) if author is not None else None
        if author is None or author_id is None:
            continue

        is_this_bot = author_id == bot_id
        if not is_this_bot and getattr(author, "bot", False):
            continue

        raw_content = getattr(item, "content", None)
        if not isinstance(raw_content, str):
            continue
        if is_this_bot and (
            raw_content in (posted_fallback, FAILURE_REPLY) or raw_content in SEARCH_STATUS_REPLIES
        ):
            continue

        cleaned = _clean_ambient_text(item, bot_mention_re)
        if not cleaned:
            continue

        raw_name = _author_display_name(author)
        if is_this_bot:
            records.append(
                TranscriptRecord(
                    source="bot",
                    speaker=sanitize_char_name(raw_name),
                    text=cleaned,
                    author_id=author_id,
                )
            )
        else:
            item_channel_id = (
                channel_id if channel_id is not None else getattr(getattr(item, "channel", None), "id", None)
            )
            addressed_to_bot = (
                bot_mention_re.search(raw_content) is not None
                or _history_replies_to_bot(item, item_channel_id, bot_id)
            )
            records.append(
                TranscriptRecord(
                    source="member",
                    speaker=sanitize_user_name(raw_name),
                    text=cleaned,
                    author_id=author_id,
                    addressed_to_bot=addressed_to_bot,
                )
            )
    return records


class MentionCooldowns:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic, capacity: int = 4096):
        self.clock = clock
        self.capacity = capacity
        self.expires: dict[tuple[str, int], float] = {}

    def accept(self, user_id: int, channel_id: int) -> bool:
        now = self.clock()
        self.expires = {key: end for key, end in self.expires.items() if end > now}
        user = ("user", user_id)
        channel = ("channel", channel_id)
        if user in self.expires or channel in self.expires:
            return False
        if len(self.expires) + 2 > self.capacity:
            return False
        self.expires[user] = now + 10
        self.expires[channel] = now + 3
        return True


class MentionChat:
    def __init__(
        self,
        config: Config,
        conn: sqlite3.Connection,
        provider: Any,
        *,
        cooldowns: MentionCooldowns | None = None,
        message_content_enabled: bool = True,
        history_timeout: float = HISTORY_FETCH_TIMEOUT_SECONDS,
        search_client: SearxngClient | None = None,
        tool_registry: Mapping[str, ToolSpec] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.conn = conn
        self.provider = provider
        self.cooldowns = cooldowns if cooldowns is not None else MentionCooldowns()
        self.message_content_enabled = bool(message_content_enabled)
        self.history_timeout = history_timeout
        self.search_client = search_client
        self._explicit_tool_registry = tool_registry
        self.clock = clock
        self._inflight_keys: set[tuple[int, int]] = set()

    def _active_tool_registry(self) -> Mapping[str, ToolSpec]:
        if self._explicit_tool_registry is not None:
            return self._explicit_tool_registry
        return build_runtime_tool_registry(self.search_client)

    def eligible(self, message: Any) -> bool:
        guild_id = getattr(getattr(message, "guild", None), "id", None)
        channel = getattr(message, "channel", None)
        return guild_id == self.config.guild_id and channel_allowed(
            self.conn,
            guild_id=guild_id,
            channel_id=getattr(channel, "id", None),
            parent_id=getattr(channel, "parent_id", None),
        )

    def _current_and_eligible(self, message: Any, expected_revision: int) -> bool:
        with read_transaction(self.conn):
            if not self.eligible(message):
                return False
            return get_chat_settings_revision(self.conn) == expected_revision

    async def _fetch_history(
        self,
        message: Any,
        *,
        bot_id: int,
        limit: int,
        fallback_reply: str,
    ) -> tuple[list[TranscriptRecord], bool, bool]:
        """Fetch and filter recent channel messages once, bounded to ``self.history_timeout``.

        Returns ``(records_newest_first, fetch_succeeded, read_history_denied)``.
        """
        if not self.message_content_enabled:
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "message_content_denied",
                },
            )
            read_perm = _check_read_message_history(message)
            return [], False, (read_perm is False)

        read_perm = _check_read_message_history(message)
        if read_perm is not True:
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "history_permission_denied",
                },
            )
            return [], False, (read_perm is False)

        channel = getattr(message, "channel", None)
        history_fn = getattr(channel, "history", None)
        if not callable(history_fn):
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "history_fetch_failed",
                },
            )
            return [], False, False

        async def _collect() -> list[Any]:
            collected: list[Any] = []
            async for item in history_fn(limit=limit, before=message, oldest_first=False):
                collected.append(item)
            return collected

        try:
            raw_messages = await asyncio.wait_for(_collect(), timeout=self.history_timeout)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "history_timeout",
                },
            )
            return [], False, False
        except discord.Forbidden:
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "history_permission_denied",
                },
            )
            return [], False, True
        except Exception:
            logger.warning(
                "channel_context_unavailable",
                extra={
                    "category": "channel_context_unavailable",
                    "reason": "history_fetch_failed",
                },
            )
            return [], False, False

        records = filter_history_messages(
            raw_messages,
            bot_id=bot_id,
            fallback_reply=fallback_reply,
            channel_id=getattr(channel, "id", None),
        )
        return records, True, False

    async def handle(self, message: Any, bot_id: int) -> None:
        author = getattr(message, "author", None)
        if (
            author is None
            or getattr(author, "bot", True)
            or getattr(message, "webhook_id", None) is not None
        ):
            return
        guild_id = getattr(getattr(message, "guild", None), "id", None)
        if guild_id is None or guild_id != self.config.guild_id:
            return
        is_system = getattr(message, "is_system", None)
        if (is_system is not None and is_system()) or (
            getattr(getattr(message, "flags", None), "value", 0) & _HAS_SNAPSHOT
        ):
            return
        channel = getattr(message, "channel", None)
        channel_id = getattr(channel, "id", None)
        reference = None
        if getattr(message, "type", None) is discord.MessageType.reply and is_system is not None:
            reference = message.reference

        content = getattr(message, "content", "")
        if not isinstance(content, str):
            content = ""
        mention = re.compile(rf"<@!?{bot_id}>")
        has_mention = mention.search(content) is not None
        replies_to_bot = _replies_to_bot(reference, channel_id, bot_id)
        if not has_mention and not replies_to_bot:
            return

        parent_id = getattr(channel, "parent_id", None)
        try:
            snapshot = capture_mention_snapshot(
                self.conn,
                guild_id=guild_id,
                channel_id=channel_id,
                parent_id=parent_id,
            )
        except Exception:
            logger.warning("chat settings unavailable", extra={"category": "settings_failed"})
            return
        if snapshot is None:
            return
        row = snapshot.settings
        reply_triggered = row.reply_trigger_enabled and replies_to_bot
        if not has_mention and not reply_triggered:
            return
        text = mention.sub("", content).strip()
        if not text:
            if row.enabled and not reply_triggered:
                return
            if not has_mention and not (self.message_content_enabled and getattr(message, "attachments", ())):
                return

        use_inflight_guard = row.enabled and row.context_messages > 0
        inflight_key = (message.channel.id, author.id)
        if use_inflight_guard and inflight_key in self._inflight_keys:
            return
        if not self.cooldowns.accept(author.id, message.channel.id):
            return
        if use_inflight_guard:
            self._inflight_keys.add(inflight_key)

        turn_started = self.clock()
        typing_task = None
        try:
            if not self._current_and_eligible(message, row.revision):
                return
            if row.ack_reaction_enabled or row.typing_indicator_enabled:
                typing_started_at = await _start_discord_feedback(message, row)
                if not self._current_and_eligible(message, row.revision):
                    return
                if typing_started_at is not None:
                    typing_task = asyncio.create_task(
                        _refresh_typing(message.channel, typing_started_at), name="chat-typing",
                    )

            reply = row.fallback_reply
            trusted_reply = True
            read_history_denied = False
            search_enabled = False
            search_requested = False
            search_ran = False
            search_succeeded = False
            search_status_reply: str | None = None
            tool_turn_freshness: Callable[[], bool] | None = None
            mentioned_users = frozenset(
                member.id for member in (getattr(message, "mentions", ()) or ())
            ) if row.privacy.privacy_discord_identity else frozenset()
            known_ids = mentioned_users
            if row.privacy.privacy_discord_identity:
                known_ids = known_ids.union(
                    item for item in (
                        bot_id, guild_id, channel_id, parent_id, author.id,
                        getattr(message, "id", None),
                        getattr(reference, "message_id", None),
                        getattr(reference, "channel_id", None),
                        *(role.id for role in (getattr(message, "role_mentions", ()) or ())),
                        *(target.id for target in (getattr(message, "channel_mentions", ()) or ())),
                    ) if type(item) is int
                )
            privacy = PrivacyContext(row.privacy, self.config.privacy_host_ips, known_ids, mentioned_users)
            local_reply = None
            search_query = None
            available_specs: tuple[ToolSpec, ...] = ()
            if row.enabled:
                if (
                    row.tools_enabled
                    and snapshot.enabled_tools
                    and hasattr(self.provider, "complete_turn")
                    and has_valid_tool_timeout_budget(
                        row.tool_turn_timeout_s,
                        row.web_search_timeout_s,
                    )
                ):
                    runtime_registry = self._active_tool_registry()
                    available_specs = tuple(
                        runtime_registry[name]
                        for name in snapshot.enabled_tools
                        if name in runtime_registry and runtime_registry[name].handler is not None
                    )
                profile = resolve_profile(
                    row, snapshot.override, snapshot.card, is_thread=snapshot.is_thread,
                )
                character_name = profile.card.name if profile.card is not None else None
                search_request = mention.sub("", content, count=1).strip()
                search_enabled = any(spec.name == WEB_SEARCH_TOOL_NAME for spec in available_specs)
                repeat_search = is_repeat_search_request(search_request)
                intent = classify_search_request(
                    search_request, character_name=character_name, tools_enabled=search_enabled,
                )
                if intent is SearchIntent.EXPLICIT:
                    search_query = derive_search_query(text, intent) or None
                if (
                    intent is SearchIntent.EXPLICIT and search_query is None
                    and search_enabled
                    and not repeat_search
                ):
                    local_reply = SEARCH_SUBJECT_REPLY
                else:
                    local_reply = literal_ip_reply(text, privacy) if text else REQUEST_TEXT_REPLY
            if local_reply is not None:
                reply = local_reply
            elif row.enabled:
                if profile.unavailable:
                    logger.warning(
                        "chat profile unavailable",
                        extra={"category": "profile_unavailable", "card_id": profile.card_id},
                    )
                if (
                    not profile.is_builtin
                    and profile.card is not None
                    and is_factory_prompt_definition(
                        profile.card.name, profile.card.definition
                    )
                ):
                    prompt_profile = ResolvedProfile(
                        is_builtin=True,
                        card=None,
                        card_id=profile.card_id,
                        source=profile.source,
                        unavailable=False,
                    )
                else:
                    prompt_profile = profile
                author_name = _author_display_name(author)

                history_records: list[TranscriptRecord] = []
                history_fetch_ok = False
                if row.context_messages > 0:
                    if profile.unavailable:
                        read_history_denied = _check_read_message_history(message) is False
                    else:
                        if not self._current_and_eligible(message, row.revision):
                            return
                        history_records, history_fetch_ok, read_history_denied = (
                            await self._fetch_history(
                                message,
                                bot_id=bot_id,
                                limit=row.context_messages,
                                fallback_reply=row.fallback_reply,
                            )
                        )
                        if not self._current_and_eligible(message, row.revision):
                            return

                speaker_names = {record.speaker for record in history_records if record.source == "member"}
                if author_name:
                    speaker_names.add(author_name)
                previous_request: str | None = None
                if repeat_search and search_query is None and history_records:
                    for record in history_records:
                        if (
                            record.source == "member"
                            and record.author_id == author.id
                            and record.addressed_to_bot
                        ):
                            if is_repeat_search_request(record.text) and not derive_search_query(
                                record.text, SearchIntent.EXPLICIT,
                            ):
                                continue
                            previous_request = record.text
                            break
                    if previous_request is not None:
                        search_query = derive_search_query(
                            text,
                            SearchIntent.EXPLICIT,
                            character_name=character_name,
                            speaker_names=speaker_names,
                            previous_request=previous_request,
                        ) or None
                elif intent is SearchIntent.CURRENT:
                    intent = classify_search_request(
                        search_request, character_name=character_name, tools_enabled=search_enabled,
                        speaker_names=speaker_names,
                    )
                if intent is SearchIntent.CURRENT and row.privacy.core_filters_enabled:
                    search_query = derive_search_query(text, intent) or None

                if repeat_search and search_query is None:
                    intent = SearchIntent.NONE
                search_requested = repeat_search or intent in (SearchIntent.EXPLICIT, SearchIntent.CURRENT)

                if intent is SearchIntent.EXPLICIT and search_query is None and search_enabled:
                    reply = SEARCH_SUBJECT_REPLY
                else:
                    try:
                        settings = load_runtime_chat_settings(
                            self.conn, key_file=self.config.chat_key_file
                        )
                        if (
                            not settings.enabled
                            or settings.revision != row.revision
                            or not self._current_and_eligible(message, row.revision)
                        ):
                            return

                        turn_deadline = turn_started + (
                            row.tool_turn_timeout_s if available_specs else MAX_TOOL_TURN_TIMEOUT_S
                        )
                        advertised_names = tuple(spec.name for spec in available_specs)

                        def _is_tool_fresh() -> bool:
                            return check_tool_turn_freshness(
                                self.conn,
                                expected_revision=row.revision,
                                guild_id=guild_id,
                                channel_id=channel_id,
                                parent_id=parent_id,
                                required_tools=advertised_names,
                            )

                        search_text = strip_search_spoilers(text)
                        decision_text = sanitize_decision_text(text)
                        if (
                            search_enabled
                            and row.privacy.core_filters_enabled
                            and search_query is None
                            and decision_text
                        ):
                            tool_turn_freshness = _is_tool_fresh
                            # Accept wasted calls on prompt size failures. The turn deadline bounds them.
                            if await decide_search(
                                provider=self.provider,
                                base_url=settings.base_url,
                                model=settings.model,
                                api_key=settings.api_key,
                                text=decision_text,
                                turn_deadline=turn_deadline,
                                web_search_timeout_s=row.web_search_timeout_s,
                                is_fresh=_is_tool_fresh,
                                clock=self.clock,
                            ):
                                search_requested = True
                                search_query = derive_search_query(
                                    text,
                                    SearchIntent.NONE,
                                    character_name=character_name,
                                    speaker_names=speaker_names,
                                    previous_request=previous_request,
                                ) or None
                            if not _is_tool_fresh():
                                return

                        canary = token_hex(16) if row.privacy.privacy_prompt_leakage else None
                        assembled_tool = None
                        preselected_query = search_query if search_enabled else None
                        if available_specs and search_text.strip():
                            try:
                                assembled_tool = assemble_tool_prompt(
                                    profile=prompt_profile,
                                    user_text=text,
                                    author_name=author_name,
                                    context_tokens=row.context_tokens,
                                    context_messages=row.context_messages,
                                    history_records=history_records,
                                    prompt_canary=canary,
                                    reference_bytes=(
                                        row.tool_output_bytes + SEARCH_REFERENCE_OVERHEAD_BYTES
                                        if preselected_query is not None else 0
                                    ),
                                )
                            except ToolPromptBudgetError:
                                assembled_tool = None

                        if assembled_tool is not None:
                            try:
                                if preselected_query is not None:
                                    wire_bytes = measure_search_continuation_wire_bytes(
                                        settings.model, assembled_tool.messages,
                                    )
                                else:
                                    wire_bytes = len(serialize_tool_request_bytes(
                                        settings.model,
                                        assembled_tool.messages,
                                        max_tokens=DEFAULT_MAX_TOKENS,
                                        max_tool_calls=TOOL_MAX_CALLS,
                                    ))
                                if wire_bytes > MAX_TOOL_WIRE_BYTES:
                                    assembled_tool = None
                            except ChatProviderError:
                                assembled_tool = None

                        session_id = build_mention_session_id(guild_id, channel_id, author.id)

                        use_plain_answer = assembled_tool is None
                        if assembled_tool is not None:
                            if canary is not None:
                                privacy = replace(privacy, prompt_leakage=PromptLeakageGuard.from_sections(
                                    canary, assembled_tool.protected_sections,
                                ))
                            if row.context_messages > 0 and history_fetch_ok:
                                if not history_records:
                                    logger.debug(
                                        "channel_context_unavailable",
                                        extra={
                                            "category": "channel_context_unavailable",
                                            "reason": "empty_window",
                                        },
                                    )
                                elif assembled_tool.admitted_history == 0:
                                    logger.debug(
                                        "channel_context_unavailable",
                                        extra={
                                            "category": "channel_context_unavailable",
                                            "reason": "history_budget",
                                        },
                                    )
                            tool_turn_freshness = _is_tool_fresh
                            outcome = await run_tool_turn(
                                provider=self.provider,
                                base_url=settings.base_url,
                                model=settings.model,
                                api_key=settings.api_key,
                                session_id=session_id,
                                messages=assembled_tool.messages,
                                advertised_specs=available_specs,
                                context_tokens=row.context_tokens,
                                tool_turn_timeout_s=row.tool_turn_timeout_s,
                                web_search_timeout_s=row.web_search_timeout_s,
                                tool_output_bytes=row.tool_output_bytes,
                                web_search_max_results=row.web_search_max_results,
                                web_search_requests_per_minute=row.web_search_requests_per_minute,
                                is_fresh=_is_tool_fresh,
                                clock=self.clock,
                                request_text=strip_search_discord_tokens(search_text),
                                privacy=privacy,
                                search_query=preselected_query,
                                turn_deadline=turn_deadline,
                            )
                            if outcome.suppressed:
                                return
                            search_ran = outcome.search_ran
                            search_succeeded = outcome.search_succeeded
                            if outcome.is_search_status:
                                search_status_reply = outcome.reply
                            if outcome.is_search_status and intent is not SearchIntent.EXPLICIT:
                                if not _is_tool_fresh():
                                    return
                                # The fallback may answer from memory after the evidence answer fails.
                                use_plain_answer = True
                            elif outcome.failed or outcome.reply is None:
                                logger.warning(
                                    "chat request failed",
                                    extra={"category": outcome.failure_category or "request_failed"},
                                )
                                reply = FAILURE_REPLY
                            else:
                                reply = outcome.reply
                                trusted_reply = outcome.trusted_reply
                        if use_plain_answer:
                            assembled = assemble_prompt(
                                profile=prompt_profile,
                                user_text=text,
                                author_name=author_name,
                                context_tokens=row.context_tokens,
                                context_messages=row.context_messages,
                                history_records=history_records,
                                prompt_canary=canary,
                            )
                            if canary is not None:
                                privacy = replace(privacy, prompt_leakage=PromptLeakageGuard.from_sections(
                                    canary, assembled.protected_sections,
                                ))
                            if row.context_messages > 0 and history_fetch_ok:
                                if not history_records:
                                    logger.debug(
                                        "channel_context_unavailable",
                                        extra={
                                            "category": "channel_context_unavailable",
                                            "reason": "empty_window",
                                        },
                                    )
                                elif assembled.admitted_history == 0:
                                    logger.debug(
                                        "channel_context_unavailable",
                                        extra={
                                            "category": "channel_context_unavailable",
                                            "reason": "history_budget",
                                        },
                                    )
                            if not self._current_and_eligible(message, row.revision):
                                return
                            logger.debug(
                                "chat prompt assembled",
                                extra={
                                    "is_legacy": assembled.is_legacy,
                                    "context_state": assembled.context_state,
                                    "admitted_history": assembled.admitted_history,
                                    "skipped_history": assembled.skipped_history,
                                    "system_bytes": assembled.system_bytes,
                                    "user_bytes": assembled.user_bytes,
                                    "total_bytes": assembled.total_bytes,
                                    "estimated_tokens": assembled.estimated_tokens,
                                    "trimmed_fields": list(assembled.trimmed_fields),
                                    "omitted_fields": list(assembled.omitted_fields),
                                    "admitted_examples": assembled.admitted_examples,
                                    "skipped_examples": assembled.skipped_examples,
                                    "admitted_lore": assembled.admitted_lore,
                                    "skipped_lore": assembled.skipped_lore,
                                    "lore_bytes": assembled.lore_bytes,
                                    "user_truncated": assembled.user_truncated,
                                },
                            )
                            projection = {"full_text": True} if canary is not None else {}
                            remaining = turn_deadline - self.clock()
                            if remaining <= 0:
                                raise ChatProviderError("deadline")
                            async with asyncio.timeout(remaining):
                                response = await self.provider.complete(
                                    settings.base_url,
                                    settings.model,
                                    settings.api_key,
                                    list(assembled.messages),
                                    session_id=session_id,
                                    **projection,
                                )
                            reply = response.text if isinstance(response, FullReply) else response
                            trusted_reply = False
                    except asyncio.CancelledError:
                        raise
                    except ChatProviderError as exc:
                        logger.warning("chat request failed", extra={"category": exc.category})
                        reply = FAILURE_REPLY
                    except TimeoutError:
                        logger.warning("chat request failed", extra={"category": "deadline"})
                        reply = FAILURE_REPLY
                    except Exception:
                        logger.warning("chat request failed", extra={"category": "request_failed"})
                        reply = FAILURE_REPLY

            try:
                reply = filter_reply(reply, ctx=privacy, trusted=trusted_reply)
                if is_text_tool_call(reply):
                    reply = FAILURE_REPLY
                if (
                    search_enabled
                    and row.privacy.core_filters_enabled
                    and not trusted_reply
                    and is_search_denial(reply)
                    and (search_requested or search_ran)
                ):
                    if search_succeeded:
                        reply = SEARCH_ANSWER_REPLY
                    elif not search_ran:
                        reply = SEARCH_FAILED_REPLY
                    elif search_status_reply is not None:
                        reply = search_status_reply
                if search_succeeded and (
                    reply == FAILURE_REPLY or (use_plain_answer and reply == PROMPT_LEAKAGE_REPLY)
                ):
                    reply = SEARCH_ANSWER_REPLY
                if typing_task is not None:
                    typing_task.cancel()
                    await asyncio.gather(typing_task, return_exceptions=True)
                    typing_task = None
                if not self._current_and_eligible(message, row.revision):
                    return
                if tool_turn_freshness is not None and not tool_turn_freshness():
                    return
                if not read_history_denied and _check_read_message_history(message) is not False:
                    try:
                        await message.reply(
                            reply,
                            allowed_mentions=discord.AllowedMentions.none(),
                            mention_author=False,
                            suppress_embeds=True,
                        )
                    except discord.HTTPException as exc:
                        if not isinstance(exc, discord.Forbidden) and exc.code != _CANNOT_REPLY_WITHOUT_READ_HISTORY:
                            raise
                        if not self._current_and_eligible(message, row.revision):
                            return
                        if tool_turn_freshness is not None and not tool_turn_freshness():
                            return
                    else:
                        return
                await message.channel.send(
                    reply,
                    allowed_mentions=discord.AllowedMentions.none(),
                    suppress_embeds=True,
                )
            except Exception:
                logger.warning("chat reply failed", extra={"category": "reply_failed"})
        finally:
            try:
                if typing_task is not None:
                    typing_task.cancel()
                    await asyncio.gather(typing_task, return_exceptions=True)
            finally:
                if use_inflight_guard:
                    self._inflight_keys.discard(inflight_key)
