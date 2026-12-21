"""Discord API helpers, role eligibility evaluation, and post recovery for reaction roles."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
import secrets
from typing import Any

import discord
from discord.enums import ReactionType

from aibot.core.reaction_roles import (
    ALLOWED_ROLE_PERMISSION_NAMES,
    GuildEmojiRecord,
    GuildRoleRecord,
    StagedBinding,
    emoji_key_from_discord,
    parse_custom_emoji_value,
)

FOOTER_PREFIX = "Reaction Roles · "
POST_TIMEOUT_SECONDS = 15.0
HISTORY_CLOCK_SKEW_SECONDS = 30.0
NONCE_HEX_BYTES = 12  # 24 hex chars (Discord limit is 25)

_NOT_FOUND_CODES: dict[int, str] = {
    10003: "channel",
    10004: "guild",
    10007: "member",
    10008: "message",
    10011: "role",
    10013: "member",
    10014: "emoji",
}

_PUBLISHABLE_CHANNEL_TYPES = frozenset(
    {"text", "news", "announcement", "voice", "stage_voice", "stage", "forum", "media"}
)


def _compute_allowed_permission_bitmask() -> int:
    mask = 0
    for name in ALLOWED_ROLE_PERMISSION_NAMES:
        flag = getattr(discord.Permissions, name, None)
        if flag is not None and hasattr(flag, "flag"):
            mask |= int(flag.flag)
    return mask


ALLOWED_ROLE_PERMISSION_BITMASK: int = _compute_allowed_permission_bitmask()


class ChannelAccessError(RuntimeError):
    """Raised when the bot lacks required Discord permissions for a channel operation."""


def footer_marker(create_key: str) -> str:
    return f"{FOOTER_PREFIX}{create_key}"


def generate_nonce() -> str:
    """Return a fresh <=25-char string nonce for Discord Create Message."""
    return secrets.token_hex(NONCE_HEX_BYTES)


def compute_history_after_snowflake(
    now: datetime | None = None,
    *,
    skew_seconds: float = HISTORY_CLOCK_SKEW_SECONDS,
) -> str:
    """Compute a snowflake lower bound slightly before ``now`` for post recovery."""
    dt = datetime.now(timezone.utc) if now is None else now
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return str(discord.utils.time_snowflake(dt - timedelta(seconds=skew_seconds)))


def classify_not_found(exc: BaseException) -> str:
    """Return the confirmed resource kind for a Discord 404 exception."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return _NOT_FOUND_CODES.get(code, "unknown")
    return "unknown"


def _describe_disallowed_bits(bitmask: int) -> str:
    names: list[str] = []
    remaining = bitmask
    for perm_name, value in discord.Permissions.VALID_FLAGS.items():
        if bitmask & value:
            names.append(perm_name)
            remaining &= ~value
    if remaining:
        names.append(f"unknown_bits(0x{remaining:x})")
    names.sort()
    return ", ".join(names)


def _overwrite_pair_values(overwrite: Any) -> tuple[int, int]:
    if overwrite is None:
        return (0, 0)
    pair_fn = getattr(overwrite, "pair", None)
    if callable(pair_fn):
        allow, deny = pair_fn()
        return (int(allow.value), int(deny.value))
    allow_obj = getattr(overwrite, "_values", None)
    _ = allow_obj
    return (0, 0)


def _find_direct_overwrite(overwrites: Any, target: Any) -> Any | None:
    if not overwrites:
        return None
    if target in overwrites:
        return overwrites[target]
    target_id = getattr(target, "id", None)
    if target_id is not None:
        for key, val in overwrites.items():
            if getattr(key, "id", None) == target_id:
                return val
    return None


def _all_guild_channels_and_categories(guild: Any) -> list[Any]:
    seen_ids: set[int] = set()
    items: list[Any] = []
    for attr in ("channels", "categories"):
        for ch in getattr(guild, attr, ()) or ():
            cid = getattr(ch, "id", None)
            if cid is not None:
                if int(cid) in seen_ids:
                    continue
                seen_ids.add(int(cid))
            items.append(ch)
    return items


def _effective_overwrites_for_channel(channel: Any) -> Any:
    overwrites = getattr(channel, "overwrites", None) or {}
    if not overwrites and getattr(channel, "permissions_synced", False):
        category = getattr(channel, "category", None)
        if category is not None:
            return getattr(category, "overwrites", None) or {}
    return overwrites


def evaluate_role_eligibility(guild: Any, role: Any) -> tuple[bool, str | None]:
    """Check whether ``role`` is eligible for reaction-role self-assignment in ``guild``."""
    if guild is None or getattr(guild, "unavailable", False):
        return (False, "Server is currently unavailable.")

    me = getattr(guild, "me", None)
    if me is None:
        return (False, "Bot member is unavailable in this server.")

    guild_perms = getattr(me, "guild_permissions", None)
    if guild_perms is None or not bool(getattr(guild_perms, "manage_roles", False)):
        return (False, "Bot is missing the Manage Roles permission.")

    default_role = getattr(guild, "default_role", None)
    is_default = (
        (callable(getattr(role, "is_default", None)) and role.is_default())
        or (default_role is not None and getattr(role, "id", None) == getattr(default_role, "id", None))
    )
    if is_default:
        return (False, "The @everyone role cannot be self-assigned.")

    if bool(getattr(role, "managed", False)):
        return (False, "Managed or integration roles cannot be self-assigned.")

    top_role = getattr(me, "top_role", None)
    bot_pos = int(getattr(top_role, "position", -1)) if top_role is not None else -1
    role_pos = int(getattr(role, "position", 0))
    if bot_pos <= role_pos:
        return (False, "Role is at or above the bot's highest role.")

    default_perms_val = (
        int(getattr(getattr(default_role, "permissions", None), "value", 0))
        if default_role is not None
        else 0
    )
    role_perms_val = int(getattr(getattr(role, "permissions", None), "value", 0))

    # Guild permission allowlist applies to bits the target role adds beyond @everyone.
    added_guild_bits = role_perms_val & ~default_perms_val
    disallowed_guild_bits = added_guild_bits & ~ALLOWED_ROLE_PERMISSION_BITMASK
    if disallowed_guild_bits:
        detail = _describe_disallowed_bits(disallowed_guild_bits)
        return (False, f"Role grants disallowed guild permission(s): {detail}.")

    # Channel and category overwrite allowlist applies to the full direct allow mask.
    for channel in _all_guild_channels_and_categories(guild):
        overwrites = _effective_overwrites_for_channel(channel)
        ow = _find_direct_overwrite(overwrites, role)
        if ow is None:
            continue
        allow_val, _deny_val = _overwrite_pair_values(ow)
        disallowed_ow = allow_val & ~ALLOWED_ROLE_PERMISSION_BITMASK
        if disallowed_ow:
            detail = _describe_disallowed_bits(disallowed_ow)
            ch_name = getattr(channel, "name", str(getattr(channel, "id", "unknown")))
            return (
                False,
                f"Role has disallowed channel overwrite permission(s) in #{ch_name}: {detail}.",
            )

    return (True, None)


def _channel_type_name(channel: Any) -> str:
    raw = getattr(channel, "type", None)
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.lower()
    if hasattr(raw, "name"):
        return str(raw.name).lower()
    return str(raw).lower()


def _effective_view_channel(guild: Any, channel: Any, roles: Sequence[Any]) -> bool:
    """Compute Discord View Channel visibility for a hypothetical member holding ``roles``."""
    base_perms = 0
    for r in roles:
        base_perms |= int(getattr(getattr(r, "permissions", None), "value", 0))

    admin_flag = int(discord.Permissions.administrator.flag)
    if base_perms & admin_flag:
        return True

    overwrites = _effective_overwrites_for_channel(channel)
    default_role = getattr(guild, "default_role", None)
    perms = base_perms

    if default_role is not None:
        ow_everyone = _find_direct_overwrite(overwrites, default_role)
        if ow_everyone is not None:
            allow_e, deny_e = _overwrite_pair_values(ow_everyone)
            perms = (perms & ~deny_e) | allow_e

    role_allow = 0
    role_deny = 0
    default_id = getattr(default_role, "id", None) if default_role is not None else None
    for r in roles:
        if default_id is not None and getattr(r, "id", None) == default_id:
            continue
        ow = _find_direct_overwrite(overwrites, r)
        if ow is not None:
            a, d = _overwrite_pair_values(ow)
            role_allow |= a
            role_deny |= d

    perms = (perms & ~role_deny) | role_allow
    view_flag = int(discord.Permissions.view_channel.flag)
    return bool(perms & view_flag)


def compute_unlocked_channels(guild: Any, role: Any) -> tuple[dict[str, str], ...]:
    """Return channels that gain View Channel when ``role`` is added to ``@everyone``."""
    default_role = getattr(guild, "default_role", None)
    if default_role is None:
        return ()
    if getattr(role, "id", None) == getattr(default_role, "id", None):
        return ()

    unlocked: list[dict[str, str]] = []
    for channel in getattr(guild, "channels", ()) or ():
        ctype = _channel_type_name(channel)
        if ctype not in _PUBLISHABLE_CHANNEL_TYPES:
            continue
        cid = getattr(channel, "id", None)
        name = getattr(channel, "name", None)
        if cid is None or name is None:
            continue
        visible_everyone = _effective_view_channel(guild, channel, (default_role,))
        if visible_everyone:
            continue
        visible_with_role = _effective_view_channel(guild, channel, (default_role, role))
        if visible_with_role:
            unlocked.append({"id": str(cid), "name": str(name)})

    unlocked.sort(key=lambda item: (item["name"].lower(), item["id"]))
    return tuple(unlocked)


def collect_guild_role_records(guild: Any) -> list[GuildRoleRecord] | None:
    """Build catalog snapshots for all non-default roles in ``guild``."""
    if guild is None or getattr(guild, "unavailable", False):
        return None
    if getattr(guild, "me", None) is None:
        return None

    default_role = getattr(guild, "default_role", None)
    default_id = getattr(default_role, "id", None) if default_role is not None else None
    records: list[GuildRoleRecord] = []

    for role in getattr(guild, "roles", ()) or ():
        rid = getattr(role, "id", None)
        if rid is None:
            continue
        if default_id is not None and rid == default_id:
            continue
        eligible, reason = evaluate_role_eligibility(guild, role)
        unlocked = compute_unlocked_channels(guild, role)
        color_obj = getattr(role, "color", None)
        color_val = int(getattr(color_obj, "value", color_obj or 0))
        records.append(
            GuildRoleRecord(
                role_id=str(rid),
                name=str(getattr(role, "name", rid)),
                color=color_val,
                position=int(getattr(role, "position", 0)),
                eligible=eligible,
                eligibility_reason=reason,
                unlocked_channels=unlocked,
            )
        )
    return records


def collect_guild_emoji_records(guild: Any) -> list[GuildEmojiRecord] | None:
    """Build catalog snapshots for custom emoji in ``guild``."""
    if guild is None or getattr(guild, "unavailable", False):
        return None

    records: list[GuildEmojiRecord] = []
    for emoji in getattr(guild, "emojis", ()) or ():
        eid = getattr(emoji, "id", None)
        name = getattr(emoji, "name", None)
        if eid is None or not name:
            continue
        available = bool(getattr(emoji, "available", True))
        is_usable_fn = getattr(emoji, "is_usable", None)
        usable = bool(is_usable_fn()) if callable(is_usable_fn) else available
        records.append(
            GuildEmojiRecord(
                emoji_id=str(eid),
                name=str(name),
                animated=bool(getattr(emoji, "animated", False)),
                available=available,
                usable=usable,
            )
        )
    return records


def check_channel_permissions(
    channel: Any,
    member: Any,
    required: Iterable[str],
) -> list[str]:
    """Return missing permission names for ``member`` in ``channel``."""
    perms_fn = getattr(channel, "permissions_for", None)
    if not callable(perms_fn) or member is None:
        return list(required)
    perms = perms_fn(member)
    return [name for name in required if not bool(getattr(perms, name, False))]


def resolve_emoji_for_discord(emoji_value: str, guild: Any) -> Any:
    """Resolve an emoji value to the guild's current custom emoji or Unicode string."""
    parsed = parse_custom_emoji_value(emoji_value)
    if parsed is None:
        return emoji_value
    _stored_name, eid_str = parsed
    eid = int(eid_str)
    if guild is not None:
        for emoji in getattr(guild, "emojis", ()) or ():
            if getattr(emoji, "id", None) == eid:
                return emoji
    return emoji_value


def format_emoji_display(emoji_value: str, guild: Any) -> str:
    """Format an emoji for display inside an embed body."""
    parsed = parse_custom_emoji_value(emoji_value)
    if parsed is None:
        return emoji_value
    stored_name, eid_str = parsed
    eid = int(eid_str)
    if guild is not None:
        for emoji in getattr(guild, "emojis", ()) or ():
            if getattr(emoji, "id", None) == eid:
                prefix = "a" if getattr(emoji, "animated", False) else ""
                return f"<{prefix}:{emoji.name}:{emoji.id}>"
    return f"<:{stored_name}:{eid_str}>"


def build_board_embed_dict(
    *,
    title: str,
    description: str,
    bindings: Sequence[StagedBinding],
    guild: Any,
    create_key: str,
) -> dict[str, Any]:
    """Build a Discord embed payload dict with the stable footer marker."""
    lines: list[str] = []
    for item in sorted(bindings, key=lambda b: b.position):
        display = format_emoji_display(item.emoji_value, guild)
        lines.append(f"{display} — <@&{item.role_id}>")

    fields: list[dict[str, Any]] = []
    chunk: list[str] = []
    chunk_len = 0
    for line in lines:
        add_len = len(line) + (1 if chunk else 0)
        if chunk and chunk_len + add_len > 1000:
            fields.append(
                {
                    "name": "Roles" if not fields else "\u200b",
                    "value": "\n".join(chunk),
                    "inline": False,
                }
            )
            chunk = [line]
            chunk_len = len(line)
        else:
            chunk.append(line)
            chunk_len += add_len
    if chunk:
        fields.append(
            {
                "name": "Roles" if not fields else "\u200b",
                "value": "\n".join(chunk),
                "inline": False,
            }
        )

    return {
        "title": title,
        "description": description,
        "fields": fields,
        "footer": {"text": footer_marker(create_key)},
    }


def build_board_embed(
    *,
    title: str,
    description: str,
    bindings: Sequence[StagedBinding],
    guild: Any,
    create_key: str,
) -> discord.Embed:
    """Build a ``discord.Embed`` instance matching ``build_board_embed_dict``."""
    return discord.Embed.from_dict(
        build_board_embed_dict(
            title=title,
            description=description,
            bindings=bindings,
            guild=guild,
            create_key=create_key,
        )
    )


def message_matches_board_marker(message: Any, bot_user_id: int, create_key: str) -> bool:
    """Return True only when ``message`` is authored by the bot and carries ``create_key``."""
    author = getattr(message, "author", None)
    if author is None or getattr(author, "id", None) != bot_user_id:
        return False
    expected = footer_marker(create_key)
    for embed in getattr(message, "embeds", ()) or ():
        footer = getattr(embed, "footer", None)
        text = getattr(footer, "text", None) if footer is not None else None
        if text == expected:
            return True
    return False


async def create_board_message_with_nonce(
    bot: Any,
    channel_id: int | str,
    *,
    embed_dict: dict[str, Any],
    nonce: str,
    timeout: float = POST_TIMEOUT_SECONDS,
) -> str:
    """Send a board embed through Discord's Create Message endpoint with ``enforce_nonce=True``."""
    if not nonce or len(nonce) > 25:
        raise ValueError("nonce must be 1-25 characters")
    route = discord.http.Route(
        "POST",
        "/channels/{channel_id}/messages",
        channel_id=int(channel_id),
    )
    payload = {
        "embeds": [embed_dict],
        "allowed_mentions": {"parse": []},
        "nonce": str(nonce),
        "enforce_nonce": True,
    }
    data = await asyncio.wait_for(bot.http.request(route, json=payload), timeout=timeout)
    return str(data["id"])


async def find_board_message_in_history(
    channel: Any,
    *,
    bot_member: Any,
    bot_user_id: int,
    create_key: str,
    history_after: str,
) -> Any | None:
    """Page channel history down to ``history_after`` looking for the bot's board embed.

    Raises ``ChannelAccessError`` when View Channel or Read Message History is missing.
    Returns the matched message, or ``None`` only after an authorized complete lookup.
    """
    missing = check_channel_permissions(
        channel, bot_member, ("view_channel", "read_message_history")
    )
    if missing:
        raise ChannelAccessError(
            f"Missing channel permission(s) for history recovery: {', '.join(missing)}"
        )

    after_obj = discord.Object(id=int(history_after))
    async for message in channel.history(limit=None, after=after_obj, oldest_first=False):
        if message_matches_board_marker(message, bot_user_id, create_key):
            return message
    return None


async def _reaction_has_nonbot_user(
    reaction: Any,
    *,
    bot_user_id: int,
) -> bool:
    """Inspect both normal and burst reaction users, stopping at the first non-bot user."""
    normal_count = getattr(reaction, "normal_count", None)
    burst_count = getattr(reaction, "burst_count", None)

    checks: list[Any] = []
    if normal_count is None or int(normal_count) > 0:
        checks.append(ReactionType.normal)
    if burst_count is None or int(burst_count) > 0:
        checks.append(ReactionType.burst)

    for reaction_type in checks:
        async for user in reaction.users(limit=None, type=reaction_type):
            if getattr(user, "id", None) == bot_user_id:
                continue
            if getattr(user, "bot", False):
                continue
            return True
    return False


async def check_added_bindings_nonbot_reactions(
    message: Any,
    *,
    bot_user_id: int,
    added_emoji_keys: Iterable[str],
) -> set[str]:
    """Return subset of ``added_emoji_keys`` whose reaction groups already have non-bot users.

    Raises on any Discord read error so callers keep the current applied bindings active.
    """
    targets = set(added_emoji_keys)
    if not targets:
        return set()

    found: set[str] = set()
    for reaction in getattr(message, "reactions", ()) or ():
        emoji = getattr(reaction, "emoji", None)
        if isinstance(emoji, str):
            key = emoji_key_from_discord(emoji, None)
        else:
            key = emoji_key_from_discord(
                getattr(emoji, "name", None),
                getattr(emoji, "id", None),
            )
        if key is None or key not in targets:
            continue
        if await _reaction_has_nonbot_user(reaction, bot_user_id=bot_user_id):
            found.add(key)
    return found
