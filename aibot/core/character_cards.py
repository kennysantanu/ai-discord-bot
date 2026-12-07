"""Character card PNG/JSON import, normalization, canonical hashing, and SQLite catalog."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import re
import sqlite3
import struct
from typing import Any
import unicodedata
import zlib

from aibot.core.db import transaction

NORMALIZER_VERSION = 1

SOURCE_SPEC_V1 = "chara_card_v1"
SOURCE_SPEC_V2 = "chara_card_v2"
SOURCE_SPEC_V3 = "chara_card_v3"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_UPLOAD_BYTES = 480 * 1024
MAX_DECODED_JSON_BYTES = 128 * 1024
MAX_NORMALIZED_JSON_BYTES = 64 * 1024
MAX_JSON_NESTING_DEPTH = 16
MAX_PNG_CHUNKS = 4096
MAX_PNG_CHUNK_LENGTH = 0x7FFFFFFF

MAX_NAME_CODE_POINTS = 64
MAX_TEXT_FIELD_BYTES = 16 * 1024
MAX_EXAMPLE_BLOCKS = 16
MAX_LORE_ENTRIES_INSPECTED = 64
MAX_LORE_KEYS_PER_LIST = 16
MAX_LORE_KEY_BYTES = 128
MAX_LORE_CONTENT_BYTES = 8 * 1024
MAX_LORE_SCAN_DEPTH = 8
DEFAULT_LORE_SCAN_DEPTH = 2
LORE_RUNTIME_BUDGET_BYTES = 960
LORE_ENTRY_FRAMING_BYTES = 32

MAX_WARNINGS = 64
MAX_WARNING_LENGTH = 256
MAX_ACTOR_LENGTH = 128

_V1_REQUIRED_FIELDS = (
    "name",
    "description",
    "personality",
    "scenario",
    "first_mes",
    "mes_example",
)

_V3_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")
_REGEX_KEY_RE = re.compile(r"^/.+/[gimsuy]*$", re.DOTALL)
_MACRO_RE = re.compile(r"\{\{[^{}]*\}\}")
_SUPPORTED_MACROS = frozenset({"{{char}}", "{{user}}"})

_SELECTIVE_LOGIC_MAP: dict[int, str] = {
    0: "AND_ANY",
    1: "NOT_ALL",
    2: "NOT_ANY",
    3: "AND_ALL",
}

_EXT_POSITION_MAP: dict[int, str] = {
    0: "before_char",
    1: "after_char",
}

_SPEC_POSITIONS = frozenset({"before_char", "after_char"})

_TIMED_EFFECT_FIELDS = ("sticky", "cooldown", "delay")
_SCAN_SOURCE_FLAG_FIELDS = (
    "match_persona_description",
    "match_character_description",
    "match_character_personality",
    "match_character_depth_prompt",
    "match_scenario",
    "match_creator_notes",
)
_LINE_BREAK_CHARS = frozenset({"\r", "\n", "\x0b", "\x0c", "\x85", "\u2028", "\u2029"})


class CharacterCardError(Exception):
    """Base error for character card parsing, validation, and catalog operations."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


class CharacterCardParseError(CharacterCardError, ValueError):
    """Raised when PNG framing, base64, UTF-8, or strict JSON parsing fails."""


class CharacterCardValidationError(CharacterCardError, ValueError):
    """Raised when a parsed card violates schema, version, or size rules."""


class CharacterCardNotFoundError(CharacterCardError):
    """Raised when a requested character card row does not exist."""

    def __init__(self, card_id: int) -> None:
        super().__init__("card_not_found", f"Character card {card_id} does not exist.")
        self.card_id = card_id


class CharacterCardConflictError(CharacterCardError):
    """Raised when attempting to delete a character card that is still referenced."""

    def __init__(self, *, card_id: int, assignment_count: int) -> None:
        super().__init__(
            "card_in_use",
            f"Character card {card_id} is currently assigned and cannot be deleted.",
        )
        self.card_id = card_id
        self.assignment_count = assignment_count


@dataclass(frozen=True)
class NormalizedLoreEntry:
    """Normalized lorebook entry pinned under ``normalizer_version = 1``."""

    keys: tuple[str, ...]
    secondary_keys: tuple[str, ...]
    content: str
    enabled: bool
    constant: bool
    selective: bool
    selective_logic: str
    case_sensitive: bool
    match_whole_words: bool
    scan_depth: int
    use_probability: bool
    probability: int | float
    position: str
    insertion_order: int | float

    def to_dict(self) -> dict[str, Any]:
        return {
            "keys": list(self.keys),
            "secondary_keys": list(self.secondary_keys),
            "content": self.content,
            "enabled": self.enabled,
            "constant": self.constant,
            "selective": self.selective,
            "selective_logic": self.selective_logic,
            "case_sensitive": self.case_sensitive,
            "match_whole_words": self.match_whole_words,
            "scan_depth": self.scan_depth,
            "use_probability": self.use_probability,
            "probability": self.probability,
            "position": self.position,
            "insertion_order": self.insertion_order,
        }


@dataclass(frozen=True)
class NormalizedCard:
    """Validated, normalized character card ready for storage."""

    name: str
    source_spec: str
    normalizer_version: int
    definition: dict[str, Any]
    definition_json: str
    import_hash: str
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class CharacterCardSummary:
    """Catalog summary row for listing imported character cards."""

    id: int
    name: str
    source_spec: str
    normalizer_version: int
    import_hash: str
    created_at: str
    assignment_count: int


@dataclass(frozen=True)
class CharacterCardRecord:
    """Full stored character card record with parsed normalized definition."""

    id: int
    name: str
    source_spec: str
    normalizer_version: int
    definition: dict[str, Any]
    definition_json: str
    import_hash: str
    created_at: str
    assignment_count: int


@dataclass(frozen=True)
class CharacterCardImportResult:
    """Structured result returned by ``import_character_card``."""

    card_id: int
    duplicate: bool
    name: str
    source_spec: str
    normalizer_version: int
    import_hash: str
    warnings: tuple[str, ...]


class _WarningCollector:
    """Bounded collector that caps warning count and message length."""

    def __init__(self) -> None:
        self._items: list[str] = []
        self._total: int = 0

    def add(self, message: str) -> None:
        self._total += 1
        if len(self._items) >= MAX_WARNINGS:
            return
        cleaned = _clean_warning_text(message)
        if len(cleaned) > MAX_WARNING_LENGTH:
            cleaned = cleaned[: MAX_WARNING_LENGTH - 3] + "..."
        self._items.append(cleaned)

    def finalize(self) -> tuple[str, ...]:
        if self._total <= MAX_WARNINGS:
            return tuple(self._items)
        kept = self._items[: MAX_WARNINGS - 1]
        omitted = self._total - len(kept)
        summary = f"Additional import warnings omitted ({omitted} omitted, {self._total} total)."
        kept.append(summary[:MAX_WARNING_LENGTH])
        return tuple(kept)


def _clean_warning_text(message: str) -> str:
    normalized = _normalize_line_endings(message).replace("\n", " ")
    chars: list[str] = []
    for ch in normalized:
        if unicodedata.category(ch) == "Cc" and ch != " ":
            continue
        chars.append(ch)
    return " ".join("".join(chars).split())


def _normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _utc_iso(now: datetime | None = None) -> str:
    if now is None:
        return datetime.now(timezone.utc).isoformat()
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc).isoformat()
    return now.astimezone(timezone.utc).isoformat()


def _normalize_actor(actor: str) -> str:
    if not isinstance(actor, str):
        raise CharacterCardValidationError("invalid_actor", "actor must be a string.")
    cleaned = actor.strip()
    if not cleaned:
        raise CharacterCardValidationError("invalid_actor", "actor must not be blank.")
    if len(cleaned) > MAX_ACTOR_LENGTH:
        raise CharacterCardValidationError(
            "invalid_actor",
            f"actor exceeds {MAX_ACTOR_LENGTH} characters.",
        )
    return cleaned


def _validate_unicode_scalars(text: str) -> None:
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise CharacterCardParseError(
                "invalid_unicode_scalar",
                "Input contains an invalid Unicode surrogate code point.",
            )


def _validate_tree_unicode_scalars(value: Any) -> None:
    if isinstance(value, str):
        _validate_unicode_scalars(value)
    elif isinstance(value, list):
        for item in value:
            _validate_tree_unicode_scalars(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_unicode_scalars(key)
            _validate_tree_unicode_scalars(item)


def _check_json_nesting_depth(text: str, max_depth: int = MAX_JSON_NESTING_DEPTH) -> None:
    in_string = False
    escape = False
    depth = 0
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > max_depth:
                raise CharacterCardParseError(
                    "json_nesting_exceeded",
                    f"JSON nesting exceeds the maximum depth of {max_depth}.",
                )
        elif ch == "}" or ch == "]":
            depth -= 1
            if depth < 0:
                raise CharacterCardParseError("invalid_json", "Unmatched JSON closing delimiter.")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise CharacterCardParseError(
            "non_json_number",
            "JSON numeric value is outside finite floating-point range.",
        )
    return value


def _reject_json_constant(raw: str) -> Any:
    raise CharacterCardParseError(
        "non_json_number",
        f"Non-JSON numeric constant is not allowed: {raw}.",
    )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        _validate_unicode_scalars(key)
        if key in obj:
            raise CharacterCardParseError(
                "duplicate_json_key",
                f"Duplicate JSON object key: {key!r}.",
            )
        obj[key] = value
    return obj


def extract_png_card_payload(raw_bytes: bytes) -> bytes:
    """Walk PNG chunks up to ``IEND``, verify lengths and CRCs, and decode card metadata.

    Prefers case-insensitive ``ccv3`` over ``chara`` ``tEXt`` chunks, rejects duplicate
    recognized chunks of the same kind, and reports malformed preferred ``ccv3`` payloads
    even when a valid ``chara`` chunk is present. Never decodes pixels or performs I/O.
    """
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise CharacterCardParseError("invalid_input", "Upload payload must be bytes.")
    data = bytes(raw_bytes)
    if not data:
        raise CharacterCardParseError("empty_upload", "Upload payload is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise CharacterCardValidationError(
            "upload_too_large",
            f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES} bytes.",
        )
    if not data.startswith(PNG_SIGNATURE):
        raise CharacterCardParseError("invalid_png_signature", "Input is not a valid PNG file.")

    offset = len(PNG_SIGNATURE)
    total_len = len(data)
    chunk_count = 0
    saw_iend = False
    ccv3_payload: bytes | None = None
    chara_payload: bytes | None = None

    while offset < total_len:
        chunk_count += 1
        if chunk_count > MAX_PNG_CHUNKS:
            raise CharacterCardParseError(
                "png_chunk_limit_exceeded",
                f"PNG exceeds maximum chunk count of {MAX_PNG_CHUNKS}.",
            )
        if offset + 12 > total_len:
            raise CharacterCardParseError(
                "png_truncated",
                "PNG file ended mid-chunk header.",
            )

        (length,) = struct.unpack(">I", data[offset : offset + 4])
        if length > MAX_PNG_CHUNK_LENGTH:
            raise CharacterCardParseError(
                "png_invalid_chunk_length",
                "PNG chunk length exceeds 31-bit specification maximum.",
            )
        chunk_type = data[offset + 4 : offset + 8]
        if not all((65 <= b <= 90) or (97 <= b <= 122) for b in chunk_type):
            raise CharacterCardParseError(
                "png_invalid_chunk_type",
                "PNG chunk type must contain four ASCII letters.",
            )

        data_start = offset + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > total_len:
            raise CharacterCardParseError(
                "png_truncated",
                "PNG chunk length extends past end of file.",
            )

        chunk_data = data[data_start:data_end]
        (expected_crc,) = struct.unpack(">I", data[data_end:crc_end])
        actual_crc = zlib.crc32(chunk_type)
        actual_crc = zlib.crc32(chunk_data, actual_crc) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise CharacterCardParseError(
                "png_crc_mismatch",
                f"PNG chunk {chunk_type.decode('ascii')} failed CRC verification.",
            )

        offset = crc_end

        if chunk_type == b"IEND":
            if length != 0:
                raise CharacterCardParseError(
                    "png_invalid_iend",
                    "PNG IEND chunk must have zero length.",
                )
            saw_iend = True
            break

        if chunk_type == b"tEXt":
            nul_idx = chunk_data.find(b"\x00")
            if nul_idx == -1:
                raise CharacterCardParseError(
                    "png_malformed_text_chunk",
                    "PNG tEXt chunk is missing its NUL keyword separator.",
                )
            keyword = chunk_data[:nul_idx].decode("latin-1").lower()
            payload = chunk_data[nul_idx + 1 :]
            if keyword == "ccv3":
                if ccv3_payload is not None:
                    raise CharacterCardParseError(
                        "duplicate_png_chunk",
                        "PNG contains duplicate ccv3 tEXt chunks.",
                    )
                ccv3_payload = payload
            elif keyword == "chara":
                if chara_payload is not None:
                    raise CharacterCardParseError(
                        "duplicate_png_chunk",
                        "PNG contains duplicate chara tEXt chunks.",
                    )
                chara_payload = payload

    if not saw_iend:
        raise CharacterCardParseError(
            "png_truncated",
            "PNG file ended before an IEND chunk was reached.",
        )

    if ccv3_payload is not None:
        chosen_kind = "ccv3"
        chosen_payload = ccv3_payload
    elif chara_payload is not None:
        chosen_kind = "chara"
        chosen_payload = chara_payload
    else:
        raise CharacterCardParseError(
            "missing_png_metadata",
            "PNG does not contain a ccv3 or chara tEXt metadata chunk.",
        )

    if not chosen_payload:
        raise CharacterCardParseError(
            "invalid_base64",
            f"PNG {chosen_kind} metadata chunk is empty.",
        )

    try:
        chosen_payload.decode("ascii")
        decoded = base64.b64decode(chosen_payload, validate=True)
    except (UnicodeDecodeError, binascii.Error, ValueError) as exc:
        raise CharacterCardParseError(
            "invalid_base64",
            f"PNG {chosen_kind} metadata chunk is not valid base64.",
        ) from exc

    if len(decoded) > MAX_DECODED_JSON_BYTES:
        raise CharacterCardValidationError(
            "decoded_json_too_large",
            f"Decoded {chosen_kind} metadata exceeds {MAX_DECODED_JSON_BYTES} bytes.",
        )

    return decoded


def parse_strict_json(raw_bytes: bytes) -> dict[str, Any]:
    """Decode strict UTF-8 JSON with size, nesting, duplicate-key, number, and scalar checks."""
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise CharacterCardParseError("invalid_input", "JSON payload must be bytes.")
    data = bytes(raw_bytes)
    if not data:
        raise CharacterCardParseError("empty_json", "JSON payload is empty.")
    if len(data) > MAX_DECODED_JSON_BYTES:
        raise CharacterCardValidationError(
            "decoded_json_too_large",
            f"Decoded JSON exceeds maximum size of {MAX_DECODED_JSON_BYTES} bytes.",
        )

    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CharacterCardParseError(
            "invalid_utf8",
            "JSON payload is not valid UTF-8.",
        ) from exc

    _check_json_nesting_depth(text, MAX_JSON_NESTING_DEPTH)

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_float=_parse_finite_float,
            parse_constant=_reject_json_constant,
        )
    except CharacterCardError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise CharacterCardParseError("invalid_json", f"Invalid JSON payload: {exc.args[0]}") from exc

    if not isinstance(parsed, dict):
        raise CharacterCardValidationError(
            "invalid_card_root",
            "Character card JSON root must be an object.",
        )

    _validate_tree_unicode_scalars(parsed)
    return parsed


def _normalize_canonical_numbers(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CharacterCardValidationError(
                "non_json_number",
                "Non-finite floating-point number is not allowed.",
            )
        if value.is_integer():
            return int(value)
        return value
    if isinstance(value, list):
        return [_normalize_canonical_numbers(item) for item in value]
    if isinstance(value, dict):
        return {k: _normalize_canonical_numbers(v) for k, v in value.items()}
    return value


def compute_import_hash(
    *,
    normalizer_version: int,
    name: str,
    definition: dict[str, Any],
) -> str:
    """Compute canonical SHA-256 hash over ``normalizer_version``, ``name``, and ``definition``.

    Excludes ``warnings``, ``source_spec``, wrapper version, filename, and raw upload bytes.
    """
    if isinstance(normalizer_version, bool) or not isinstance(normalizer_version, int) or normalizer_version < 1:
        raise CharacterCardValidationError(
            "invalid_normalizer_version",
            "normalizer_version must be an integer >= 1.",
        )

    definition_for_hash = {k: v for k, v in definition.items() if k != "warnings"}
    payload = _normalize_canonical_numbers(
        {
            "normalizer_version": normalizer_version,
            "name": name,
            "definition": definition_for_hash,
        }
    )
    canonical_json = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _validate_card_name(raw_value: Any) -> str:
    if not isinstance(raw_value, str):
        raise CharacterCardValidationError("invalid_name", "Card name must be a string.")
    for ch in raw_value:
        if ch in _LINE_BREAK_CHARS or unicodedata.category(ch) == "Cc":
            raise CharacterCardValidationError(
                "invalid_name",
                "Card name must be single-line and must not contain control characters.",
            )
    cleaned = raw_value.strip()
    if not cleaned:
        raise CharacterCardValidationError("invalid_name", "Card name must not be blank.")
    if len(cleaned) > MAX_NAME_CODE_POINTS:
        raise CharacterCardValidationError(
            "invalid_name",
            f"Card name exceeds {MAX_NAME_CODE_POINTS} Unicode code points.",
        )
    return cleaned


def _validate_text_field(value: Any, *, field_name: str, required: bool) -> str:
    if value is None:
        if required:
            raise CharacterCardValidationError(
                "missing_required_field",
                f"Required field {field_name!r} is missing.",
            )
        return ""
    if not isinstance(value, str):
        raise CharacterCardValidationError(
            "invalid_field_type",
            f"Field {field_name!r} must be a string.",
        )
    normalized = _normalize_line_endings(value)
    if len(normalized.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
        raise CharacterCardValidationError(
            "text_field_too_large",
            f"Field {field_name!r} exceeds {MAX_TEXT_FIELD_BYTES} UTF-8 bytes.",
        )
    return normalized


def _validate_string_list(
    value: Any,
    *,
    field_name: str,
    strip_items: bool = False,
    drop_blank: bool = False,
) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise CharacterCardValidationError(
            "invalid_field_type",
            f"Field {field_name!r} must be an array of strings.",
        )
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise CharacterCardValidationError(
                "invalid_field_type",
                f"Element {idx} of {field_name!r} must be a string.",
            )
        normalized = _normalize_line_endings(item)
        if strip_items:
            normalized = normalized.strip()
        if drop_blank and not normalized:
            continue
        if len(normalized.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
            raise CharacterCardValidationError(
                "text_field_too_large",
                f"Element {idx} of {field_name!r} exceeds {MAX_TEXT_FIELD_BYTES} UTF-8 bytes.",
            )
        result.append(normalized)
    return result


def _parse_example_blocks(
    mes_example: str,
    warnings: _WarningCollector,
) -> tuple[list[list[dict[str, str]]], list[str]]:
    if not mes_example.strip():
        return ([], [])

    raw_segments: list[list[str]] = [[]]
    for line in mes_example.split("\n"):
        if line.strip() == "<START>":
            raw_segments.append([])
        else:
            raw_segments[-1].append(line)

    nonblank_blocks: list[list[str]] = []
    for seg in raw_segments:
        start = 0
        end = len(seg)
        while start < end and not seg[start].strip():
            start += 1
        while end > start and not seg[end - 1].strip():
            end -= 1
        if start < end:
            nonblank_blocks.append(seg[start:end])

    if len(nonblank_blocks) > MAX_EXAMPLE_BLOCKS:
        warnings.add(
            f"Example dialogue has {len(nonblank_blocks)} blocks; "
            f"only the first {MAX_EXAMPLE_BLOCKS} were imported."
        )
        nonblank_blocks = nonblank_blocks[:MAX_EXAMPLE_BLOCKS]

    recognized: list[list[dict[str, str]]] = []
    unrecognized: list[str] = []

    for block_idx, lines in enumerate(nonblank_blocks):
        turns: list[tuple[str, list[str]]] = []
        valid_block = True

        for line in lines:
            if line.startswith("{{user}}:"):
                turns.append(("user", [line[len("{{user}}:") :].lstrip(" \t")]))
            elif line.startswith("{{char}}:"):
                turns.append(("char", [line[len("{{char}}:") :].lstrip(" \t")]))
            elif turns:
                turns[-1][1].append(line)
            else:
                valid_block = False
                break

        normalized_turns: list[dict[str, str]] = []
        if valid_block and turns:
            for speaker, content_lines in turns:
                text = "\n".join(content_lines).rstrip()
                if not text.strip():
                    valid_block = False
                    break
                normalized_turns.append({"speaker": speaker, "content": text})
        else:
            valid_block = False

        if valid_block:
            recognized.append(normalized_turns)
        else:
            unrecognized.append("\n".join(lines))
            warnings.add(
                f"Example block {block_idx} was not recognized and will not be assembled."
            )

    return (recognized, unrecognized)


def _as_exact_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _as_finite_number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value) if value.is_integer() else value
    return None


def _validate_lore_key_list(
    raw_list: Any,
    *,
    field_name: str,
    required: bool,
) -> tuple[tuple[str, ...] | None, str | None]:
    if raw_list is None:
        if required:
            return (None, f"missing required {field_name}")
        return ((), None)
    if not isinstance(raw_list, list):
        return (None, f"{field_name} must be an array")
    if len(raw_list) > MAX_LORE_KEYS_PER_LIST:
        return (None, f"{field_name} exceeds {MAX_LORE_KEYS_PER_LIST} keys")

    cleaned_keys: list[str] = []
    for raw_key in raw_list:
        if not isinstance(raw_key, str):
            return (None, f"{field_name} contains a non-string key")
        key = _normalize_line_endings(raw_key).strip()
        if not key:
            return (None, f"{field_name} contains a blank key")
        if len(key.encode("utf-8")) > MAX_LORE_KEY_BYTES:
            return (None, f"{field_name} contains a key exceeding {MAX_LORE_KEY_BYTES} UTF-8 bytes")
        if _REGEX_KEY_RE.fullmatch(key):
            return (None, f"{field_name} contains a regex-pattern key")
        if _MACRO_RE.search(key):
            return (None, f"{field_name} contains a macro placeholder key")
        cleaned_keys.append(key)

    return (tuple(cleaned_keys), None)


def _check_inactive_timed_effect(value: Any, field_name: str) -> str | None:
    if value is None or value is False:
        return None
    if isinstance(value, bool):
        return f"unsupported active {field_name}"
    num = _as_finite_number(value)
    if num is None:
        return f"malformed {field_name}"
    if num == 0:
        return None
    return f"unsupported {field_name} value"


def _check_inactive_bool_flag(value: Any, field_name: str) -> str | None:
    if value is None or value is False:
        return None
    if value is True:
        return f"unsupported {field_name}"
    return f"malformed {field_name}"


def _check_inactive_recursion_only(value: Any) -> str | None:
    if value is None or value is False:
        return None
    if value is True:
        return "unsupported delay_until_recursion"
    num = _as_finite_number(value)
    if num is None:
        return "malformed delay_until_recursion"
    if num == 0:
        return None
    return "unsupported delay_until_recursion"


def _normalize_lore_entry(
    raw_entry: Any,
    *,
    source_index: int,
    warnings: _WarningCollector,
) -> NormalizedLoreEntry | None:
    def _skip(reason: str) -> None:
        warnings.add(f"Lore entry {source_index} skipped: {reason}.")
        return None

    if not isinstance(raw_entry, dict):
        return _skip("entry is not an object")

    extensions_raw = raw_entry.get("extensions")
    if extensions_raw is None:
        extensions: dict[str, Any] = {}
    elif isinstance(extensions_raw, dict):
        extensions = extensions_raw
    else:
        return _skip("extensions must be an object")

    # Optional V3 use_regex must be boolean when present; ordinary keys stay literal.
    if "use_regex" in raw_entry and raw_entry["use_regex"] is not None:
        if not isinstance(raw_entry["use_regex"], bool):
            return _skip("use_regex must be a boolean")

    # Required keys and optional secondary_keys.
    if "keys" not in raw_entry:
        return _skip("missing required keys")
    keys, key_err = _validate_lore_key_list(raw_entry.get("keys"), field_name="keys", required=True)
    if key_err is not None or keys is None:
        return _skip(key_err or "invalid keys")

    secondary_keys, sec_err = _validate_lore_key_list(
        raw_entry.get("secondary_keys"),
        field_name="secondary_keys",
        required=False,
    )
    if sec_err is not None or secondary_keys is None:
        return _skip(sec_err or "invalid secondary_keys")

    # Required nonblank content, size cap, and leading V3 decorator rejection.
    raw_content = raw_entry.get("content")
    if not isinstance(raw_content, str):
        return _skip("content must be a string")
    content = _normalize_line_endings(raw_content)
    if not content.strip():
        return _skip("content is blank")
    if len(content.encode("utf-8")) > MAX_LORE_CONTENT_BYTES:
        return _skip(f"content exceeds {MAX_LORE_CONTENT_BYTES} UTF-8 bytes")
    if content.lstrip().startswith("@@"):
        return _skip("leading @@/@@@ decorators are not supported")

    # Required enabled; optional constant and selective.
    raw_enabled = raw_entry.get("enabled")
    if not isinstance(raw_enabled, bool):
        return _skip("enabled must be a boolean")
    enabled = raw_enabled

    raw_constant = raw_entry.get("constant")
    if raw_constant is None:
        constant = False
    elif isinstance(raw_constant, bool):
        constant = raw_constant
    else:
        return _skip("constant must be a boolean")

    raw_selective = raw_entry.get("selective")
    if raw_selective is None:
        selective = False
    elif isinstance(raw_selective, bool):
        selective = raw_selective
    else:
        return _skip("selective must be a boolean")

    # Required finite numeric insertion_order.
    if "insertion_order" not in raw_entry:
        return _skip("missing required insertion_order")
    insertion_order = _as_finite_number(raw_entry.get("insertion_order"))
    if insertion_order is None:
        return _skip("insertion_order must be a finite number")

    # extensions.selectiveLogic -> enum name.
    raw_logic = extensions.get("selectiveLogic")
    if raw_logic is None:
        selective_logic = "AND_ANY"
    else:
        logic_int = _as_exact_int(raw_logic)
        if logic_int is None or logic_int not in _SELECTIVE_LOGIC_MAP:
            return _skip("unsupported or malformed selectiveLogic")
        selective_logic = _SELECTIVE_LOGIC_MAP[logic_int]

    # case_sensitive and match_whole_words.
    if "case_sensitive" in extensions and extensions["case_sensitive"] is not None:
        raw_case = extensions["case_sensitive"]
    else:
        raw_case = raw_entry.get("case_sensitive")
    if raw_case is None:
        case_sensitive = False
    elif isinstance(raw_case, bool):
        case_sensitive = raw_case
    else:
        return _skip("case_sensitive must be a boolean")

    raw_whole = extensions.get("match_whole_words")
    if raw_whole is None:
        match_whole_words = False
    elif isinstance(raw_whole, bool):
        match_whole_words = raw_whole
    else:
        return _skip("match_whole_words must be a boolean")

    # extensions.scan_depth: 0..8, default 2.
    raw_depth = extensions.get("scan_depth")
    if raw_depth is None:
        scan_depth = DEFAULT_LORE_SCAN_DEPTH
    else:
        depth_int = _as_exact_int(raw_depth)
        if depth_int is None or depth_int < 0 or depth_int > MAX_LORE_SCAN_DEPTH:
            return _skip(f"scan_depth must be an integer between 0 and {MAX_LORE_SCAN_DEPTH}")
        scan_depth = depth_int

    # extensions.useProbability and extensions.probability.
    raw_use_prob = extensions.get("useProbability")
    if raw_use_prob is None:
        use_probability = True
    elif isinstance(raw_use_prob, bool):
        use_probability = raw_use_prob
    else:
        return _skip("useProbability must be a boolean")

    raw_prob = extensions.get("probability")
    if raw_prob is None:
        probability: int | float = 100
    else:
        prob_num = _as_finite_number(raw_prob)
        if prob_num is None or prob_num < 0 or prob_num > 100:
            return _skip("probability must be a finite number between 0 and 100")
        probability = prob_num

    if use_probability and probability < 100:
        return _skip("probabilistic activation roll is not supported")

    # Position: non-null extensions.position overrides spec position (including numeric 0).
    if "position" in extensions and extensions["position"] is not None:
        ext_pos_int = _as_exact_int(extensions["position"])
        if ext_pos_int is None or ext_pos_int not in _EXT_POSITION_MAP:
            return _skip("unsupported or malformed extensions.position")
        position = _EXT_POSITION_MAP[ext_pos_int]
    else:
        raw_spec_pos = raw_entry.get("position")
        if raw_spec_pos is None:
            position = "after_char"
        elif isinstance(raw_spec_pos, str) and raw_spec_pos in _SPEC_POSITIONS:
            position = raw_spec_pos
        else:
            return _skip("unsupported or malformed position")

    # Unsupported timed effects: sticky, cooldown, delay.
    for timed_field in _TIMED_EFFECT_FIELDS:
        for container in (extensions, raw_entry):
            if timed_field in container:
                err = _check_inactive_timed_effect(container[timed_field], timed_field)
                if err is not None:
                    return _skip(err)

    # Unsupported recursion-only rule (delay_until_recursion).
    for container in (extensions, raw_entry):
        if "delay_until_recursion" in container:
            err = _check_inactive_recursion_only(container["delay_until_recursion"])
            if err is not None:
                return _skip(err)

    # Unsupported ignore_budget / ignoreBudget.
    for budget_key in ("ignoreBudget", "ignore_budget"):
        for container in (extensions, raw_entry):
            if budget_key in container:
                err = _check_inactive_bool_flag(container[budget_key], "ignore_budget")
                if err is not None:
                    return _skip(err)

    # Unsupported extra restrictions: vector matching, group/trigger restrictions, scan-source flags.
    err = _check_inactive_bool_flag(extensions.get("vectorized"), "vectorized")
    if err is not None:
        return _skip(err)

    raw_group = extensions.get("group")
    if raw_group is not None:
        if isinstance(raw_group, str):
            if raw_group.strip():
                return _skip("nonempty group restriction is not supported")
        elif isinstance(raw_group, list):
            if len(raw_group) > 0:
                return _skip("nonempty group restriction is not supported")
        else:
            return _skip("malformed group restriction")

    for group_flag in ("group_override", "use_group_scoring"):
        err = _check_inactive_bool_flag(extensions.get(group_flag), group_flag)
        if err is not None:
            return _skip(err)

    raw_triggers = extensions.get("triggers")
    if raw_triggers is not None:
        if not isinstance(raw_triggers, list):
            return _skip("malformed triggers list")
        if len(raw_triggers) > 0:
            return _skip("nonempty triggers list is not supported")

    for filter_key in ("characterFilter", "character_filter"):
        raw_filter = extensions.get(filter_key)
        if raw_filter is not None:
            if not isinstance(raw_filter, dict):
                return _skip(f"malformed {filter_key}")
            for sub_key in ("names", "tags"):
                sub_val = raw_filter.get(sub_key)
                if sub_val is None:
                    continue
                if not isinstance(sub_val, list):
                    return _skip(f"malformed {filter_key}.{sub_key}")
                if len(sub_val) > 0:
                    return _skip(f"nonempty {filter_key} is not supported")

    for scan_flag in _SCAN_SOURCE_FLAG_FIELDS:
        err = _check_inactive_bool_flag(extensions.get(scan_flag), scan_flag)
        if err is not None:
            return _skip(err)

    # Warn when accepted entry's rendered size with framing exceeds 960 bytes.
    if len(content.encode("utf-8")) + LORE_ENTRY_FRAMING_BYTES > LORE_RUNTIME_BUDGET_BYTES:
        warnings.add(
            f"Lore entry {source_index} exceeds {LORE_RUNTIME_BUDGET_BYTES} bytes with framing "
            f"and may be skipped during runtime activation."
        )

    return NormalizedLoreEntry(
        keys=keys,
        secondary_keys=secondary_keys,
        content=content,
        enabled=enabled,
        constant=constant,
        selective=selective,
        selective_logic=selective_logic,
        case_sensitive=case_sensitive,
        match_whole_words=match_whole_words,
        scan_depth=scan_depth,
        use_probability=use_probability,
        probability=probability,
        position=position,
        insertion_order=insertion_order,
    )


def _normalize_character_book(
    book: Any,
    warnings: _WarningCollector,
) -> list[dict[str, Any]]:
    if book is None:
        return []
    if not isinstance(book, dict):
        raise CharacterCardValidationError(
            "invalid_character_book",
            "character_book must be a JSON object.",
        )

    if book.get("scan_depth") is not None:
        warnings.add("Character book scan_depth is ignored; per-entry and bot policy apply.")
    if book.get("token_budget") is not None:
        warnings.add("Character book token_budget is ignored; bot budget policy applies.")
    recursive = book.get("recursive_scanning")
    if recursive is True:
        warnings.add("Character book recursive_scanning is not supported and is ignored.")
    elif recursive is not None and not isinstance(recursive, bool):
        warnings.add("Character book recursive_scanning has an unexpected value and is ignored.")

    entries = book.get("entries")
    if not isinstance(entries, list):
        raise CharacterCardValidationError(
            "invalid_character_book",
            "character_book.entries must be an array.",
        )

    if len(entries) > MAX_LORE_ENTRIES_INSPECTED:
        warnings.add(
            f"Character book has {len(entries)} entries; "
            f"only the first {MAX_LORE_ENTRIES_INSPECTED} were inspected."
        )
        inspected = entries[:MAX_LORE_ENTRIES_INSPECTED]
    else:
        inspected = entries

    accepted: list[dict[str, Any]] = []
    for idx, raw_entry in enumerate(inspected):
        normalized = _normalize_lore_entry(raw_entry, source_index=idx, warnings=warnings)
        if normalized is not None:
            accepted.append(normalized.to_dict())
    return accepted


def _warn_unsupported_macros(
    *,
    field_texts: list[tuple[str, str]],
    warnings: _WarningCollector,
) -> None:
    seen: set[tuple[str, str]] = set()
    for field_label, text in field_texts:
        if "{{" not in text:
            continue
        for match in _MACRO_RE.finditer(text):
            placeholder = match.group(0)
            if placeholder in _SUPPORTED_MACROS:
                continue
            key = (field_label, placeholder)
            if key in seen:
                continue
            seen.add(key)
            warnings.add(
                f"Unsupported placeholder {placeholder} in {field_label}; preserved literally."
            )


def _extract_spec_and_data(
    parsed: dict[str, Any],
    warnings: _WarningCollector,
) -> tuple[str, dict[str, Any]]:
    if "spec" in parsed:
        spec = parsed["spec"]
        if not isinstance(spec, str):
            raise CharacterCardValidationError(
                "unsupported_spec",
                "Card spec must be a string.",
            )
        if spec == SOURCE_SPEC_V2:
            version = parsed.get("spec_version")
            if version != "2.0":
                raise CharacterCardValidationError(
                    "unsupported_spec_version",
                    f"Unsupported chara_card_v2 spec_version: {version!r}. Expected '2.0'.",
                )
            data = parsed.get("data")
            if not isinstance(data, dict):
                raise CharacterCardValidationError(
                    "invalid_card_data",
                    "chara_card_v2 requires an object 'data' field.",
                )
            return (SOURCE_SPEC_V2, data)

        if spec == SOURCE_SPEC_V3:
            version = parsed.get("spec_version")
            if not isinstance(version, str):
                raise CharacterCardValidationError(
                    "unsupported_spec_version",
                    "chara_card_v3 requires a string spec_version.",
                )
            match = _V3_VERSION_RE.fullmatch(version)
            if match is None:
                raise CharacterCardValidationError(
                    "unsupported_spec_version",
                    f"Unparseable chara_card_v3 spec_version: {version!r}.",
                )
            major = int(match.group(1))
            minor = int(match.group(2))
            patch = int(match.group(3)) if match.group(3) is not None else 0
            if major != 3:
                raise CharacterCardValidationError(
                    "unsupported_spec_version",
                    f"Unsupported chara_card_v3 spec_version: {version!r}.",
                )
            if (minor, patch) > (0, 0):
                warnings.add(
                    f"Card uses chara_card_v3 spec_version {version}; "
                    f"imported using the supported 3.0 subset."
                )
            data = parsed.get("data")
            if not isinstance(data, dict):
                raise CharacterCardValidationError(
                    "invalid_card_data",
                    "chara_card_v3 requires an object 'data' field.",
                )
            return (SOURCE_SPEC_V3, data)

        raise CharacterCardValidationError(
            "unsupported_spec",
            f"Unsupported character card spec family: {spec!r}.",
        )

    # No "spec" key: must be an unversioned flat V1 card, not a malformed wrapper.
    if "spec_version" in parsed or "data" in parsed:
        raise CharacterCardValidationError(
            "unsupported_wrapper",
            "Unversioned cards must not include 'spec_version' or 'data' wrapper fields.",
        )

    for required_key in _V1_REQUIRED_FIELDS:
        if required_key not in parsed:
            raise CharacterCardValidationError(
                "missing_required_field",
                f"Unversioned V1 card is missing required field {required_key!r}.",
            )
    return (SOURCE_SPEC_V1, parsed)


def normalize_character_card(
    raw_bytes: bytes,
    *,
    normalizer_version: int = NORMALIZER_VERSION,
) -> NormalizedCard:
    """Parse, validate, and normalize a PNG or JSON character card upload."""
    if isinstance(normalizer_version, bool) or not isinstance(normalizer_version, int) or normalizer_version < 1:
        raise CharacterCardValidationError(
            "invalid_normalizer_version",
            "normalizer_version must be an integer >= 1.",
        )
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise CharacterCardParseError("invalid_input", "Upload payload must be bytes.")
    data = bytes(raw_bytes)
    if not data:
        raise CharacterCardParseError("empty_upload", "Upload payload is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise CharacterCardValidationError(
            "upload_too_large",
            f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES} bytes.",
        )

    if data.startswith(PNG_SIGNATURE):
        json_bytes = extract_png_card_payload(data)
    else:
        json_bytes = data

    parsed = parse_strict_json(json_bytes)
    warnings = _WarningCollector()
    source_spec, card_data = _extract_spec_and_data(parsed, warnings)

    # Core required fields in V1, V2, and V3.
    if "name" not in card_data:
        raise CharacterCardValidationError(
            "missing_required_field",
            "Required field 'name' is missing.",
        )
    name = _validate_card_name(card_data["name"])

    for req_field in ("description", "personality", "scenario", "first_mes", "mes_example"):
        if req_field not in card_data:
            raise CharacterCardValidationError(
                "missing_required_field",
                f"Required field {req_field!r} is missing.",
            )

    description = _validate_text_field(card_data["description"], field_name="description", required=True)
    personality = _validate_text_field(card_data["personality"], field_name="personality", required=True)
    scenario = _validate_text_field(card_data["scenario"], field_name="scenario", required=True)
    first_mes = _validate_text_field(card_data["first_mes"], field_name="first_mes", required=True)
    mes_example = _validate_text_field(card_data["mes_example"], field_name="mes_example", required=True)

    # V2 / V3 optional fields.
    if source_spec in (SOURCE_SPEC_V2, SOURCE_SPEC_V3):
        system_prompt = _validate_text_field(
            card_data.get("system_prompt"),
            field_name="system_prompt",
            required=False,
        )
        post_history_instructions = _validate_text_field(
            card_data.get("post_history_instructions"),
            field_name="post_history_instructions",
            required=False,
        )
        alternate_greetings = _validate_string_list(
            card_data.get("alternate_greetings"),
            field_name="alternate_greetings",
        )
        creator = _validate_text_field(
            card_data.get("creator"),
            field_name="creator",
            required=False,
        )
        character_version = _validate_text_field(
            card_data.get("character_version"),
            field_name="character_version",
            required=False,
        )
        creator_notes = _validate_text_field(
            card_data.get("creator_notes"),
            field_name="creator_notes",
            required=False,
        )
        tags = _validate_string_list(
            card_data.get("tags"),
            field_name="tags",
            strip_items=True,
            drop_blank=True,
        )
        nickname = (
            _validate_text_field(
                card_data.get("nickname"),
                field_name="nickname",
                required=False,
            )
            if source_spec == SOURCE_SPEC_V3
            else ""
        )
        lore_entries = _normalize_character_book(card_data.get("character_book"), warnings)
    else:
        system_prompt = ""
        post_history_instructions = ""
        alternate_greetings = []
        creator = ""
        character_version = ""
        creator_notes = ""
        tags = []
        nickname = ""
        lore_entries = []

    examples, unrecognized_examples = _parse_example_blocks(mes_example, warnings)

    macro_scan_fields: list[tuple[str, str]] = [
        ("description", description),
        ("personality", personality),
        ("scenario", scenario),
        ("system_prompt", system_prompt),
        ("post_history_instructions", post_history_instructions),
        ("first_mes", first_mes),
    ]
    for idx, greeting in enumerate(alternate_greetings):
        macro_scan_fields.append((f"alternate_greetings[{idx}]", greeting))
    for block_idx, block in enumerate(examples):
        for turn in block:
            macro_scan_fields.append((f"examples[{block_idx}]", turn["content"]))
    for entry_idx, entry in enumerate(lore_entries):
        macro_scan_fields.append((f"lore_entries[{entry_idx}]", entry["content"]))
    _warn_unsupported_macros(field_texts=macro_scan_fields, warnings=warnings)

    final_warnings = warnings.finalize()

    definition_core: dict[str, Any] = _normalize_canonical_numbers(
        {
            "description": description,
            "personality": personality,
            "scenario": scenario,
            "system_prompt": system_prompt,
            "post_history_instructions": post_history_instructions,
            "examples": examples,
            "unrecognized_examples": unrecognized_examples,
            "greetings": {
                "first_mes": first_mes,
                "alternate_greetings": alternate_greetings,
            },
            "creator_metadata": {
                "creator": creator,
                "character_version": character_version,
                "creator_notes": creator_notes,
                "tags": tags,
                "nickname": nickname,
            },
            "lore_entries": lore_entries,
        }
    )

    import_hash = compute_import_hash(
        normalizer_version=normalizer_version,
        name=name,
        definition=definition_core,
    )

    definition_stored: dict[str, Any] = dict(definition_core)
    definition_stored["warnings"] = list(final_warnings)

    definition_json = json.dumps(
        definition_stored,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(definition_json.encode("utf-8")) > MAX_NORMALIZED_JSON_BYTES:
        raise CharacterCardValidationError(
            "normalized_json_too_large",
            f"Normalized card definition exceeds {MAX_NORMALIZED_JSON_BYTES} UTF-8 bytes.",
        )

    return NormalizedCard(
        name=name,
        source_spec=source_spec,
        normalizer_version=normalizer_version,
        definition=definition_stored,
        definition_json=definition_json,
        import_hash=import_hash,
        warnings=final_warnings,
    )


def _has_default_character_column(conn: sqlite3.Connection) -> bool:
    rows = conn.execute("PRAGMA table_info(chat_settings)").fetchall()
    return any(str(row["name"]) == "default_character_id" for row in rows)


def _has_channel_overrides_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'channel_chat_overrides'"
    ).fetchone()
    return row is not None


def count_card_assignments(conn: sqlite3.Connection, card_id: int) -> int:
    """Count active global default and channel override assignments for ``card_id``."""
    total = 0
    if _has_default_character_column(conn):
        row = conn.execute(
            "SELECT COUNT(*) FROM chat_settings WHERE default_character_id = ?",
            (card_id,),
        ).fetchone()
        if row is not None:
            total += int(row[0])
    if _has_channel_overrides_table(conn):
        row = conn.execute(
            "SELECT COUNT(*) FROM channel_chat_overrides WHERE character_id = ?",
            (card_id,),
        ).fetchone()
        if row is not None:
            total += int(row[0])
    return total


def _assignment_counts_map(conn: sqlite3.Connection) -> dict[int, int]:
    counts: dict[int, int] = {}
    if _has_default_character_column(conn):
        for row in conn.execute(
            "SELECT default_character_id, COUNT(*) AS cnt "
            "FROM chat_settings "
            "WHERE default_character_id IS NOT NULL "
            "GROUP BY default_character_id"
        ).fetchall():
            cid = int(row["default_character_id"])
            counts[cid] = counts.get(cid, 0) + int(row["cnt"])
    if _has_channel_overrides_table(conn):
        for row in conn.execute(
            "SELECT character_id, COUNT(*) AS cnt "
            "FROM channel_chat_overrides "
            "WHERE character_id IS NOT NULL "
            "GROUP BY character_id"
        ).fetchall():
            cid = int(row["character_id"])
            counts[cid] = counts.get(cid, 0) + int(row["cnt"])
    return counts


def import_character_card(
    conn: sqlite3.Connection,
    raw_bytes: bytes,
    *,
    actor: str | None = None,
    now: datetime | None = None,
    normalizer_version: int = NORMALIZER_VERSION,
) -> CharacterCardImportResult:
    """Parse, normalize, and store an immutable character card row.

    Resolves concurrent duplicate imports atomically via ``import_hash UNIQUE``.
    Leaves ``chat_settings.revision`` unchanged.
    """
    clean_actor = _normalize_actor(actor) if actor is not None else None
    normalized = normalize_character_card(raw_bytes, normalizer_version=normalizer_version)
    created_at = _utc_iso(now)

    with transaction(conn):
        try:
            cursor = conn.execute(
                "INSERT INTO character_cards "
                "(name, source_spec, normalizer_version, definition_json, import_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    normalized.name,
                    normalized.source_spec,
                    normalized.normalizer_version,
                    normalized.definition_json,
                    normalized.import_hash,
                    created_at,
                ),
            )
            card_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError:
            existing = conn.execute(
                "SELECT id, name, source_spec, normalizer_version, import_hash "
                "FROM character_cards WHERE import_hash = ?",
                (normalized.import_hash,),
            ).fetchone()
            if existing is None:
                raise
            return CharacterCardImportResult(
                card_id=int(existing["id"]),
                duplicate=True,
                name=str(existing["name"]),
                source_spec=str(existing["source_spec"]),
                normalizer_version=int(existing["normalizer_version"]),
                import_hash=str(existing["import_hash"]),
                warnings=normalized.warnings,
            )

        if clean_actor is not None:
            audit_change = {
                "card_id": card_id,
                "source_spec": normalized.source_spec,
                "normalizer_version": normalized.normalizer_version,
                "lore_count": len(normalized.definition["lore_entries"]),
                "warning_count": len(normalized.warnings),
            }
            conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    created_at,
                    clean_actor,
                    "character.card.import",
                    f"character_card:{card_id}",
                    json.dumps(audit_change, sort_keys=True),
                ),
            )

        return CharacterCardImportResult(
            card_id=card_id,
            duplicate=False,
            name=normalized.name,
            source_spec=normalized.source_spec,
            normalizer_version=normalized.normalizer_version,
            import_hash=normalized.import_hash,
            warnings=normalized.warnings,
        )


def list_character_cards(conn: sqlite3.Connection) -> list[CharacterCardSummary]:
    """Return all imported character cards ordered newest first with assignment counts."""
    counts = _assignment_counts_map(conn)
    rows = conn.execute(
        "SELECT id, name, source_spec, normalizer_version, import_hash, created_at "
        "FROM character_cards "
        "ORDER BY created_at DESC, id DESC"
    ).fetchall()
    return [
        CharacterCardSummary(
            id=int(row["id"]),
            name=str(row["name"]),
            source_spec=str(row["source_spec"]),
            normalizer_version=int(row["normalizer_version"]),
            import_hash=str(row["import_hash"]),
            created_at=str(row["created_at"]),
            assignment_count=counts.get(int(row["id"]), 0),
        )
        for row in rows
    ]


def get_character_card(conn: sqlite3.Connection, card_id: int) -> CharacterCardRecord | None:
    """Fetch a single character card record by ID, or ``None`` if absent."""
    row = conn.execute(
        "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
        "FROM character_cards WHERE id = ?",
        (card_id,),
    ).fetchone()
    if row is None:
        return None
    definition_json = str(row["definition_json"])
    definition = json.loads(definition_json)
    return CharacterCardRecord(
        id=int(row["id"]),
        name=str(row["name"]),
        source_spec=str(row["source_spec"]),
        normalizer_version=int(row["normalizer_version"]),
        definition=definition,
        definition_json=definition_json,
        import_hash=str(row["import_hash"]),
        created_at=str(row["created_at"]),
        assignment_count=count_card_assignments(conn, int(row["id"])),
    )


def delete_character_card(
    conn: sqlite3.Connection,
    card_id: int,
    *,
    actor: str | None = None,
    now: datetime | None = None,
) -> None:
    """Delete an unassigned character card atomically.

    Raises ``CharacterCardNotFoundError`` if the row does not exist and
    ``CharacterCardConflictError`` if the card is referenced by settings,
    channel overrides, or any foreign key constraint.
    """
    clean_actor = _normalize_actor(actor) if actor is not None else None
    deleted_at = _utc_iso(now)

    with transaction(conn):
        row = conn.execute(
            "SELECT id, source_spec, normalizer_version FROM character_cards WHERE id = ?",
            (card_id,),
        ).fetchone()
        if row is None:
            raise CharacterCardNotFoundError(card_id)

        assignments = count_card_assignments(conn, card_id)
        if assignments > 0:
            raise CharacterCardConflictError(card_id=card_id, assignment_count=assignments)

        try:
            conn.execute("DELETE FROM character_cards WHERE id = ?", (card_id,))
        except sqlite3.IntegrityError as exc:
            raise CharacterCardConflictError(
                card_id=card_id,
                assignment_count=max(1, count_card_assignments(conn, card_id)),
            ) from exc

        if clean_actor is not None:
            audit_change = {
                "card_id": card_id,
                "source_spec": str(row["source_spec"]),
                "normalizer_version": int(row["normalizer_version"]),
            }
            conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    deleted_at,
                    clean_actor,
                    "character.card.delete",
                    f"character_card:{card_id}",
                    json.dumps(audit_change, sort_keys=True),
                ),
            )


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def render_escaped_card_summary(summary: CharacterCardSummary) -> dict[str, Any]:
    """Return an HTML-escaped view dictionary for a character card summary."""
    return {
        "id": summary.id,
        "name": _esc(summary.name),
        "source_spec": _esc(summary.source_spec),
        "normalizer_version": summary.normalizer_version,
        "import_hash": _esc(summary.import_hash),
        "created_at": _esc(summary.created_at),
        "assignment_count": summary.assignment_count,
    }


def render_escaped_card_detail(card: CharacterCardRecord) -> dict[str, Any]:
    """Return an HTML-escaped view dictionary for safe rendering at the API boundary."""
    defn = card.definition
    greetings = defn.get("greetings", {})
    creator_meta = defn.get("creator_metadata", {})

    return {
        "id": card.id,
        "name": _esc(card.name),
        "source_spec": _esc(card.source_spec),
        "normalizer_version": card.normalizer_version,
        "import_hash": _esc(card.import_hash),
        "created_at": _esc(card.created_at),
        "assignment_count": card.assignment_count,
        "description": _esc(str(defn.get("description", ""))),
        "personality": _esc(str(defn.get("personality", ""))),
        "scenario": _esc(str(defn.get("scenario", ""))),
        "system_prompt": _esc(str(defn.get("system_prompt", ""))),
        "post_history_instructions": _esc(str(defn.get("post_history_instructions", ""))),
        "examples": [
            [
                {
                    "speaker": _esc(str(turn.get("speaker", ""))),
                    "content": _esc(str(turn.get("content", ""))),
                }
                for turn in block
            ]
            for block in defn.get("examples", [])
        ],
        "unrecognized_examples": [
            _esc(str(block)) for block in defn.get("unrecognized_examples", [])
        ],
        "greetings": {
            "first_mes": _esc(str(greetings.get("first_mes", ""))),
            "alternate_greetings": [
                _esc(str(item)) for item in greetings.get("alternate_greetings", [])
            ],
        },
        "creator_metadata": {
            "creator": _esc(str(creator_meta.get("creator", ""))),
            "character_version": _esc(str(creator_meta.get("character_version", ""))),
            "creator_notes": _esc(str(creator_meta.get("creator_notes", ""))),
            "tags": [_esc(str(tag)) for tag in creator_meta.get("tags", [])],
            "nickname": _esc(str(creator_meta.get("nickname", ""))),
        },
        "lore_entries": [
            {
                "keys": [_esc(str(k)) for k in entry.get("keys", [])],
                "secondary_keys": [_esc(str(k)) for k in entry.get("secondary_keys", [])],
                "content": _esc(str(entry.get("content", ""))),
                "enabled": bool(entry.get("enabled", False)),
                "constant": bool(entry.get("constant", False)),
                "selective": bool(entry.get("selective", False)),
                "selective_logic": _esc(str(entry.get("selective_logic", ""))),
                "case_sensitive": bool(entry.get("case_sensitive", False)),
                "match_whole_words": bool(entry.get("match_whole_words", False)),
                "scan_depth": int(entry.get("scan_depth", DEFAULT_LORE_SCAN_DEPTH)),
                "use_probability": bool(entry.get("use_probability", True)),
                "probability": entry.get("probability", 100),
                "position": _esc(str(entry.get("position", ""))),
                "insertion_order": entry.get("insertion_order", 0),
            }
            for entry in defn.get("lore_entries", [])
        ],
        "warnings": [_esc(str(w)) for w in defn.get("warnings", [])],
    }
