"""Validate acknowledgement emoji at the settings and Discord boundaries."""

import re
import unicodedata

from aibot.core._unicode_emoji_17 import VALID_UNICODE_EMOJI

DEFAULT_ACK_EMOJI = "👀"
_CUSTOM_EMOJI = re.compile(r"([A-Za-z0-9_]{2,32}):([1-9][0-9]{0,19})")
_PASTED_EMOJI = re.compile(r"<a?:([^<>]+)>")
_EMOJI_ERROR = "Enter one Unicode emoji or a custom Discord emoji such as wave:123."


def normalize_ack_emoji(value: str) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 64
        or any(unicodedata.category(char) in {"Cc", "Cs"} for char in value)
    ):
        raise ValueError(_EMOJI_ERROR)

    emoji = value.strip(" ")
    if emoji in VALID_UNICODE_EMOJI:
        return emoji

    pasted = _PASTED_EMOJI.fullmatch(emoji)
    if pasted is not None:
        emoji = pasted[1]
    custom = _CUSTOM_EMOJI.fullmatch(emoji)
    if custom is not None and int(custom[2]) <= 2**64 - 1:
        return emoji
    raise ValueError(_EMOJI_ERROR)
