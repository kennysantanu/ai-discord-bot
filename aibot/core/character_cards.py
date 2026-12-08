"""Character card PNG/JSON import, normalization, canonical hashing, and SQLite catalog."""

from __future__ import annotations

import base64
import binascii
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import sqlite3
import struct
from typing import Any, Literal
import unicodedata
import uuid
import zlib

from aibot.core.db import read_transaction, transaction

NORMALIZER_VERSION = 1

SOURCE_SPEC_V1 = "chara_card_v1"
SOURCE_SPEC_V2 = "chara_card_v2"
SOURCE_SPEC_V3 = "chara_card_v3"
SOURCE_SPEC_BUILTIN = "builtin"
SOURCE_SPEC_CUSTOM = "custom"

BUILTIN_DEFAULT_CATALOG_KEY = "builtin:default"
CUSTOM_CATALOG_KEY_PREFIX = "custom:"
FACTORY_CHARACTER_NAME = "Assistant"

_UPLOAD_IMPORT_HASH_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_SQLITE_INT64_MAX = (1 << 63) - 1
_EDITABLE_TEXT_FIELDS: tuple[str, ...] = (
    "description",
    "personality",
    "scenario",
    "system_prompt",
    "post_history_instructions",
)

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

_V3_VERSION_RE = re.compile(r"^(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?$", re.ASCII)
_REGEX_KEY_RE = re.compile(r"^/.+/[gimsuy]*$", re.DOTALL)
_REGEX_META_CHARS = frozenset(r"\.^$?*+[]{}|()")
_MACRO_RE = re.compile(r"\{\{[^{}]*\}\}")
# Matches supported name macros in ASCII case variants only; spaced or non-ASCII forms stay literal.
SUPPORTED_NAME_MACRO_RE: re.Pattern[str] = re.compile(
    r"\{\{(char|user)\}\}",
    re.ASCII | re.IGNORECASE,
)
_FIELD_REF_MACRO_MAP: Mapping[str, str] = {
    "description": "description",
    "personality": "personality",
    "scenario": "scenario",
    "charprompt": "system_prompt",
    "charjailbreak": "post_history_instructions",
    "char_version": "character_version",
    "charversion": "character_version",
}
_CARD_NON_NAME_MACRO_PATTERN = (
    r"\{\{(?:" + "|".join((*_FIELD_REF_MACRO_MAP, "original")) + r")\}\}"
)
# Matches all recognized card template tokens (names, six field references, and scoped original)
# by composing SUPPORTED_NAME_MACRO_RE.pattern with the non-name token alternatives.
SUPPORTED_CARD_MACRO_RE: re.Pattern[str] = re.compile(
    f"(?:{SUPPORTED_NAME_MACRO_RE.pattern}|{_CARD_NON_NAME_MACRO_PATTERN})",
    re.ASCII | re.IGNORECASE,
)
# Legacy angle-bracket speaker aliases recognized at column 0 in examples; literal elsewhere.
_EXAMPLE_START_RE = re.compile(r"<START>", re.ASCII | re.IGNORECASE)
_EXAMPLE_ALIAS_SPEAKER_RE = re.compile(r"<(user|bot)>:", re.ASCII | re.IGNORECASE)
_DIAGNOSTIC_TOKEN_RE: re.Pattern[str] = re.compile(
    r"\{\{[^{}]*\}\}|<(?:user|bot)>",
    re.ASCII | re.IGNORECASE,
)

_VALID_EXAMPLE_SPEAKERS = frozenset({"user", "char"})

MacroKind = Literal["name", "field_ref", "original", "unsupported"]


@dataclass(frozen=True, slots=True)
class ClassifiedMacro:
    """Classification of a single ``{{...}}`` placeholder token."""

    kind: MacroKind
    raw: str
    canonical: str | None = None


def classify_macro_token(token: str) -> ClassifiedMacro:
    """Classify one ``{{...}}`` token using ASCII case-insensitive exact rules."""
    name_match = SUPPORTED_NAME_MACRO_RE.fullmatch(token)
    if name_match is not None:
        return ClassifiedMacro(kind="name", raw=token, canonical=name_match.group(1).lower())
    card_match = SUPPORTED_CARD_MACRO_RE.fullmatch(token)
    if card_match is not None:
        lowered = token[2:-2].lower()
        if lowered == "original":
            return ClassifiedMacro(kind="original", raw=token, canonical="original")
        target = _FIELD_REF_MACRO_MAP.get(lowered)
        if target is not None:
            return ClassifiedMacro(kind="field_ref", raw=token, canonical=target)
    return ClassifiedMacro(kind="unsupported", raw=token, canonical=None)


@dataclass(frozen=True, slots=True)
class RecoveredExampleBlock:
    """Legacy raw example block recovered in memory into normalized turns."""

    raw_text: str
    turns: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class EffectiveExamplesView:
    """Read-only effective example view combining stored recognized and recovered blocks."""

    stored_recognized: tuple[list[dict[str, str]], ...]
    recovered: tuple[RecoveredExampleBlock, ...]
    still_unrecognized: tuple[str, ...]

    @property
    def active_blocks(self) -> tuple[list[dict[str, str]], ...]:
        return self.stored_recognized + tuple(list(block.turns) for block in self.recovered)


def is_valid_example_block(block: object) -> bool:
    """Return True when ``block`` is a non-empty list of valid speaker/content turns."""
    if not isinstance(block, list) or not block:
        return False
    for turn in block:
        if not isinstance(turn, dict):
            return False
        if turn.get("speaker") not in _VALID_EXAMPLE_SPEAKERS:
            return False
        if not isinstance(turn.get("content"), str):
            return False
    return True


_DROPPED_V3_FIELDS = (
    "group_only_greetings",
    "creator_notes_multilingual",
    "assets",
    "source",
)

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

    def __init__(self, *, card_id: int, assignment_count: int = 0) -> None:
        super().__init__(
            "card_in_use",
            f"Character card {card_id} is currently referenced by channel assignments and cannot be deleted.",
        )
        self.card_id = card_id
        self.assignment_count = assignment_count


class CharacterCardRevisionConflictError(CharacterCardError):
    """Raised when a character card mutation submits a stale settings revision."""

    def __init__(self, *, expected_revision: int, actual_revision: int) -> None:
        super().__init__(
            "revision_conflict",
            f"Settings revision changed (expected {expected_revision}, actual {actual_revision}).",
        )
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision


class CharacterCardFormValidationError(CharacterCardValidationError):
    """Raised when editable character card fields fail validation."""

    def __init__(
        self,
        field_errors: Mapping[str, str],
        *,
        category: str = "invalid_card_fields",
        message: str | None = None,
    ) -> None:
        self.field_errors: dict[str, str] = dict(field_errors)
        first_msg = message or next(
            iter(self.field_errors.values()),
            "Character card fields are invalid.",
        )
        super().__init__(category, first_msg)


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
    """Catalog summary row for listing character cards."""

    id: int
    name: str
    source_spec: str
    normalizer_version: int
    import_hash: str
    created_at: str
    assignment_count: int

    @property
    def catalog_key(self) -> str:
        return self.import_hash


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

    @property
    def catalog_key(self) -> str:
        return self.import_hash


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


@dataclass(frozen=True)
class CharacterCardDraft:
    """Editable fields submitted for creating or updating a character card."""

    name: str
    description: str = ""
    personality: str = ""
    scenario: str = ""
    system_prompt: str = ""
    post_history_instructions: str = ""
    examples_text: str = ""


@dataclass(frozen=True)
class CharacterCardSaveResult:
    """Structured result returned by ``create_character_card`` and ``update_character_card``."""

    card: CharacterCardRecord
    changed: bool
    revision: int
    changed_fields: tuple[str, ...] = ()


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
        if unicodedata.category(ch) in ("Cc", "Cf") and ch != " ":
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
        if ch in _LINE_BREAK_CHARS or unicodedata.category(ch) in ("Cc", "Cf"):
            raise CharacterCardValidationError(
                "invalid_name",
                "Card name must be single-line and must not contain control or format characters.",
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


def _split_example_blocks(text: str) -> list[list[str]]:
    """Split example text on standalone ASCII-case-insensitive ``<START>`` lines."""
    if not text.strip():
        return []
    raw_segments: list[list[str]] = [[]]
    for line in text.split("\n"):
        if _EXAMPLE_START_RE.fullmatch(line.strip()) is not None:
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
    return nonblank_blocks


def _match_example_speaker_line(
    line: str,
    *,
    card_name: str | None = None,
) -> tuple[str, str] | None:
    """Match a column-zero example speaker prefix and return ``(speaker, first_line_content)``.

    Explicit speaker tokens and ``<USER>:`` / ``<BOT>:`` take precedence over a
    conflicting exact card-name prefix.
    """
    speaker_match = SUPPORTED_NAME_MACRO_RE.match(line)
    if (
        speaker_match is not None
        and line[speaker_match.end() : speaker_match.end() + 1] == ":"
    ):
        return (
            speaker_match.group(1).lower(),
            line[speaker_match.end() + 1 :].lstrip(" \t"),
        )

    alias_match = _EXAMPLE_ALIAS_SPEAKER_RE.match(line)
    if alias_match is not None:
        speaker = "user" if alias_match.group(1).lower() == "user" else "char"
        return (speaker, line[alias_match.end() :].lstrip(" \t"))

    if card_name:
        prefix = f"{card_name}:"
        if line.startswith(prefix):
            return ("char", line[len(prefix) :].lstrip(" \t"))

    return None


def _parse_example_block_lines(
    lines: Sequence[str],
    *,
    card_name: str | None = None,
) -> list[dict[str, str]] | None:
    """Parse one nonblank example block into normalized turns, or return None if malformed."""
    turns: list[tuple[str, list[str]]] = []
    for line in lines:
        matched = _match_example_speaker_line(line, card_name=card_name)
        if matched is not None:
            turns.append((matched[0], [matched[1]]))
        elif turns:
            turns[-1][1].append(line)
        else:
            return None

    if not turns:
        return None

    normalized_turns: list[dict[str, str]] = []
    for speaker, content_lines in turns:
        text = "\n".join(content_lines).rstrip()
        if not text.strip():
            return None
        normalized_turns.append({"speaker": speaker, "content": text})
    return normalized_turns


def _parse_example_blocks(
    mes_example: str,
    warnings: _WarningCollector,
    *,
    card_name: str | None = None,
) -> tuple[list[list[dict[str, str]]], list[str]]:
    nonblank_blocks = _split_example_blocks(mes_example)
    if not nonblank_blocks:
        return ([], [])

    if len(nonblank_blocks) > MAX_EXAMPLE_BLOCKS:
        warnings.add(
            f"Example dialogue has {len(nonblank_blocks)} blocks; "
            f"only the first {MAX_EXAMPLE_BLOCKS} were imported."
        )
        nonblank_blocks = nonblank_blocks[:MAX_EXAMPLE_BLOCKS]

    recognized: list[list[dict[str, str]]] = []
    unrecognized: list[str] = []

    for block_idx, lines in enumerate(nonblank_blocks):
        normalized_turns = _parse_example_block_lines(lines, card_name=card_name)
        if normalized_turns is not None:
            recognized.append(normalized_turns)
        else:
            unrecognized.append("\n".join(lines))
            warnings.add(
                f"Example block {block_idx} was not recognized and will not be assembled."
            )

    return (recognized, unrecognized)


def resolve_effective_examples(
    card_name: str,
    definition: Mapping[str, Any],
) -> EffectiveExamplesView:
    """Build the read-only effective example view without mutating ``definition``.

    Keeps stored recognized blocks first, then parses retained ``unrecognized_examples``
    in stored order within the remaining ``MAX_EXAMPLE_BLOCKS`` cap.
    """
    raw_examples = definition.get("examples")
    stored_recognized: list[list[dict[str, str]]] = []
    if isinstance(raw_examples, list):
        for block in raw_examples:
            if is_valid_example_block(block):
                stored_recognized.append(block)

    remaining_cap = max(0, MAX_EXAMPLE_BLOCKS - len(stored_recognized))
    recovered: list[RecoveredExampleBlock] = []
    still_unrecognized: list[str] = []

    raw_unrecognized = definition.get("unrecognized_examples")
    effective_name = card_name if isinstance(card_name, str) and card_name else None
    if isinstance(raw_unrecognized, list):
        for raw_entry in raw_unrecognized:
            if not isinstance(raw_entry, str):
                continue
            normalized_entry = _normalize_line_endings(raw_entry)
            sub_blocks = _split_example_blocks(normalized_entry)
            if not sub_blocks:
                still_unrecognized.append(raw_entry)
                continue
            for lines in sub_blocks:
                block_text = "\n".join(lines)
                parsed = _parse_example_block_lines(lines, card_name=effective_name)
                if parsed is not None and len(recovered) < remaining_cap:
                    recovered.append(
                        RecoveredExampleBlock(
                            raw_text=block_text,
                            turns=tuple(parsed),
                        )
                    )
                else:
                    still_unrecognized.append(block_text)

    return EffectiveExamplesView(
        stored_recognized=tuple(stored_recognized),
        recovered=tuple(recovered),
        still_unrecognized=tuple(still_unrecognized),
    )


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


def is_valid_lore_key_template(key: str) -> bool:
    """Return True when a lore key template is non-blank, non-regex, and uses only name macros."""
    if not isinstance(key, str) or not key.strip():
        return False
    if _REGEX_KEY_RE.fullmatch(key) is not None:
        return False
    for match in _MACRO_RE.finditer(key):
        if classify_macro_token(match.group(0)).kind != "name":
            return False
    return True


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
        for match in _MACRO_RE.finditer(key):
            if classify_macro_token(match.group(0)).kind != "name":
                return (None, f"{field_name} contains an unsupported macro placeholder key")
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
    raw_use_regex = raw_entry.get("use_regex")
    if raw_use_regex is None:
        use_regex = False
    elif isinstance(raw_use_regex, bool):
        use_regex = raw_use_regex
    else:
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

    # Make literal compatibility visible when use_regex is true with regex metacharacters
    # outside supported name-macro delimiters.
    if use_regex and any(
        ch in _REGEX_META_CHARS
        for key in (*keys, *secondary_keys)
        for ch in SUPPORTED_NAME_MACRO_RE.sub("", key)
    ):
        warnings.add(f"Lore entry {source_index}: use_regex key treated as literal.")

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


MacroDiagnosticStatus = Literal[
    "active",
    "unsupported_literal",
    "stored_only_greeting",
    "skipped_example",
]


@dataclass(frozen=True, slots=True)
class MacroTokenDiagnostic:
    """One bounded diagnostic finding for a placeholder or legacy alias token."""

    token: str
    field: str
    status: MacroDiagnosticStatus
    detail: str
    import_warning: str | None = None


@dataclass(frozen=True, slots=True)
class LoreKeyMacroDiagnostic:
    """Request-dependent lore key diagnostic for one normalized lore entry."""

    entry_index: int
    keys: tuple[str, ...]
    secondary_keys: tuple[str, ...]
    detail: str
    import_warning: str


@dataclass(frozen=True, slots=True)
class CardMacroDiagnostics:
    """Pure, bounded macro and example compatibility summary for a stored card."""

    supported_active: tuple[MacroTokenDiagnostic, ...]
    unsupported_literal: tuple[MacroTokenDiagnostic, ...]
    stored_only_greetings: tuple[MacroTokenDiagnostic, ...]
    skipped_example_tokens: tuple[MacroTokenDiagnostic, ...]
    lore_key_templates: tuple[LoreKeyMacroDiagnostic, ...]
    recovered_examples: tuple[RecoveredExampleBlock, ...]
    still_unrecognized_examples: tuple[str, ...]
    truncated: bool = False

    @property
    def has_findings(self) -> bool:
        return bool(
            self.supported_active
            or self.unsupported_literal
            or self.stored_only_greetings
            or self.skipped_example_tokens
            or self.lore_key_templates
            or self.recovered_examples
            or self.still_unrecognized_examples
        )

    def import_warnings(self) -> tuple[str, ...]:
        """Return warning messages to record during card import normalization."""
        editable_fields = frozenset(_EDITABLE_TEXT_FIELDS)
        out: list[str] = []
        for item in self.unsupported_literal:
            if item.import_warning and item.field in editable_fields:
                out.append(item.import_warning)
        for item in self.stored_only_greetings:
            if item.import_warning:
                out.append(item.import_warning)
        for item in self.unsupported_literal:
            if item.import_warning and item.field not in editable_fields:
                out.append(item.import_warning)
        for lore_item in self.lore_key_templates:
            out.append(lore_item.import_warning)
        return tuple(out)


def _bound_diagnostic_text(message: str) -> str:
    if len(message) <= MAX_WARNING_LENGTH:
        return message
    return f"{message[: MAX_WARNING_LENGTH - 3]}..."


def analyze_card_macro_compatibility(
    card_name: str,
    definition: Mapping[str, Any],
) -> CardMacroDiagnostics:
    """Run a pure, bounded macro and example compatibility pass on ``definition``.

    Uses the shared token classifier and effective example view without mutating
    ``definition``. Scans parsed turn content rather than speaker labels.
    """
    effective_examples = resolve_effective_examples(card_name, definition)

    supported_active: list[MacroTokenDiagnostic] = []
    unsupported_literal: list[MacroTokenDiagnostic] = []
    stored_only_greetings: list[MacroTokenDiagnostic] = []
    skipped_example_tokens: list[MacroTokenDiagnostic] = []
    lore_key_templates: list[LoreKeyMacroDiagnostic] = []
    truncated = False

    def _append_bounded(bucket: list[Any], item: Any) -> None:
        nonlocal truncated
        if len(bucket) < MAX_WARNINGS:
            bucket.append(item)
        else:
            truncated = True

    active_sources: list[tuple[str, str, str]] = []
    for field_name in _EDITABLE_TEXT_FIELDS:
        raw_val = definition.get(field_name)
        if isinstance(raw_val, str) and raw_val:
            active_sources.append((field_name, field_name, raw_val))

    for block_idx, block in enumerate(effective_examples.stored_recognized):
        for turn in block:
            active_sources.append((f"examples[{block_idx}]", "example", turn["content"]))

    for rec_idx, rec in enumerate(effective_examples.recovered):
        for turn in rec.turns:
            active_sources.append((f"recovered_examples[{rec_idx}]", "example", turn["content"]))

    raw_lore = definition.get("lore_entries")
    lore_list = raw_lore if isinstance(raw_lore, list) else []
    for entry_idx, entry in enumerate(lore_list):
        if isinstance(entry, Mapping):
            content = entry.get("content")
            if isinstance(content, str) and content:
                active_sources.append((f"lore_entries[{entry_idx}]", "lore", content))

    seen_active: set[tuple[str, str]] = set()
    seen_unsupported: set[tuple[str, str]] = set()
    for field_label, field_scope, text in active_sources:
        if "{{" not in text and "<" not in text:
            continue
        for match in _DIAGNOSTIC_TOKEN_RE.finditer(text):
            token = match.group(0)
            dedupe_key = (field_label, token)
            if token.startswith("<"):
                if dedupe_key in seen_unsupported:
                    continue
                seen_unsupported.add(dedupe_key)
                _append_bounded(
                    unsupported_literal,
                    MacroTokenDiagnostic(
                        token=token,
                        field=field_label,
                        status="unsupported_literal",
                        detail=_bound_diagnostic_text(
                            f"Legacy alias {token} in {field_label} body text stays literal at runtime."
                        ),
                        import_warning=_bound_diagnostic_text(
                            f"Unsupported placeholder {token} in {field_label}; preserved literally."
                        ),
                    ),
                )
                continue

            classified = classify_macro_token(token)
            if classified.kind == "name":
                if dedupe_key in seen_active:
                    continue
                seen_active.add(dedupe_key)
                _append_bounded(
                    supported_active,
                    MacroTokenDiagnostic(
                        token=token,
                        field=field_label,
                        status="active",
                        detail=_bound_diagnostic_text(
                            f"{token} in {field_label} expands to the sanitized {classified.canonical} name at runtime."
                        ),
                    ),
                )
            elif classified.kind == "field_ref" and classified.canonical is not None:
                if classified.canonical == field_scope:
                    if dedupe_key in seen_unsupported:
                        continue
                    seen_unsupported.add(dedupe_key)
                    _append_bounded(
                        unsupported_literal,
                        MacroTokenDiagnostic(
                            token=token,
                            field=field_label,
                            status="unsupported_literal",
                            detail=_bound_diagnostic_text(
                                f"Direct self-reference {token} in {field_label} stays literal at runtime."
                            ),
                            import_warning=_bound_diagnostic_text(
                                f"Unsupported placeholder {token} in {field_label}; preserved literally."
                            ),
                        ),
                    )
                else:
                    if dedupe_key in seen_active:
                        continue
                    seen_active.add(dedupe_key)
                    _append_bounded(
                        supported_active,
                        MacroTokenDiagnostic(
                            token=token,
                            field=field_label,
                            status="active",
                            detail=_bound_diagnostic_text(
                                f"{token} in {field_label} inserts the pre-fit {classified.canonical} base (name-only expanded) at runtime."
                            ),
                        ),
                    )
            elif classified.kind == "original":
                if field_scope in ("system_prompt", "post_history_instructions"):
                    if dedupe_key in seen_active:
                        continue
                    seen_active.add(dedupe_key)
                    _append_bounded(
                        supported_active,
                        MacroTokenDiagnostic(
                            token=token,
                            field=field_label,
                            status="active",
                            detail=_bound_diagnostic_text(
                                f"{token} in {field_label} resolves to empty text (mandatory application instructions stay independent)."
                            ),
                        ),
                    )
                else:
                    if dedupe_key in seen_unsupported:
                        continue
                    seen_unsupported.add(dedupe_key)
                    _append_bounded(
                        unsupported_literal,
                        MacroTokenDiagnostic(
                            token=token,
                            field=field_label,
                            status="unsupported_literal",
                            detail=_bound_diagnostic_text(
                                f"Out-of-scope {token} in {field_label} stays literal at runtime."
                            ),
                            import_warning=_bound_diagnostic_text(
                                f"Unsupported placeholder {token} in {field_label}; preserved literally."
                            ),
                        ),
                    )
            else:
                if dedupe_key in seen_unsupported:
                    continue
                seen_unsupported.add(dedupe_key)
                _append_bounded(
                    unsupported_literal,
                    MacroTokenDiagnostic(
                        token=token,
                        field=field_label,
                        status="unsupported_literal",
                        detail=_bound_diagnostic_text(
                            f"Unsupported placeholder {token} in {field_label} stays literal at runtime."
                        ),
                        import_warning=_bound_diagnostic_text(
                            f"Unsupported placeholder {token} in {field_label}; preserved literally."
                        ),
                    ),
                )

    raw_greetings = definition.get("greetings")
    greetings_map = raw_greetings if isinstance(raw_greetings, Mapping) else {}
    greeting_sources: list[tuple[str, str]] = []
    first_mes_val = greetings_map.get("first_mes")
    if isinstance(first_mes_val, str) and first_mes_val:
        greeting_sources.append(("first_mes", first_mes_val))
    alt_greetings_raw = greetings_map.get("alternate_greetings")
    if isinstance(alt_greetings_raw, list):
        for idx, greeting in enumerate(alt_greetings_raw):
            if isinstance(greeting, str) and greeting:
                greeting_sources.append((f"alternate_greetings[{idx}]", greeting))

    seen_greetings: set[tuple[str, str]] = set()
    for field_label, text in greeting_sources:
        if "{{" not in text and "<" not in text:
            continue
        for match in _DIAGNOSTIC_TOKEN_RE.finditer(text):
            token = match.group(0)
            dedupe_key = (field_label, token)
            if dedupe_key in seen_greetings:
                continue
            seen_greetings.add(dedupe_key)
            is_supported_syntax = (
                not token.startswith("<")
                and classify_macro_token(token).kind in ("name", "field_ref", "original")
            )
            _append_bounded(
                stored_only_greetings,
                MacroTokenDiagnostic(
                    token=token,
                    field=field_label,
                    status="stored_only_greeting",
                    detail=_bound_diagnostic_text(
                        f"{token} in {field_label} is stored read-only; greetings are not assembled into prompts."
                    ),
                    import_warning=(
                        None
                        if is_supported_syntax
                        else _bound_diagnostic_text(
                            f"Unsupported placeholder {token} in {field_label}; preserved literally."
                        )
                    ),
                ),
            )

    seen_skipped: set[tuple[str, str]] = set()
    for idx, raw_block in enumerate(effective_examples.still_unrecognized):
        if "{{" not in raw_block and "<" not in raw_block:
            continue
        field_label = f"unrecognized_examples[{idx}]"
        for match in _DIAGNOSTIC_TOKEN_RE.finditer(raw_block):
            token = match.group(0)
            dedupe_key = (field_label, token)
            if dedupe_key in seen_skipped:
                continue
            seen_skipped.add(dedupe_key)
            _append_bounded(
                skipped_example_tokens,
                MacroTokenDiagnostic(
                    token=token,
                    field=field_label,
                    status="skipped_example",
                    detail=_bound_diagnostic_text(
                        f"{token} in {field_label} is in a still-skipped example block and is not assembled."
                    ),
                ),
            )

    for entry_idx, entry in enumerate(lore_list):
        if not isinstance(entry, Mapping):
            continue
        raw_keys = entry.get("keys")
        raw_sec_keys = entry.get("secondary_keys")
        templated_primary = [
            key
            for key in (raw_keys if isinstance(raw_keys, list) else ())
            if isinstance(key, str) and SUPPORTED_NAME_MACRO_RE.search(key) is not None
        ]
        templated_secondary = [
            key
            for key in (raw_sec_keys if isinstance(raw_sec_keys, list) else ())
            if isinstance(key, str) and SUPPORTED_NAME_MACRO_RE.search(key) is not None
        ]
        if templated_primary or templated_secondary:
            msg = _bound_diagnostic_text(
                f"Lore entry {entry_idx} uses request-dependent name-template keys "
                f"({MAX_LORE_KEY_BYTES}-byte rendered limit; entries can switch on and off "
                f"with the author's display-name length)."
            )
            _append_bounded(
                lore_key_templates,
                LoreKeyMacroDiagnostic(
                    entry_index=entry_idx,
                    keys=tuple(templated_primary),
                    secondary_keys=tuple(templated_secondary),
                    detail=msg,
                    import_warning=msg,
                ),
            )

    return CardMacroDiagnostics(
        supported_active=tuple(supported_active),
        unsupported_literal=tuple(unsupported_literal),
        stored_only_greetings=tuple(stored_only_greetings),
        skipped_example_tokens=tuple(skipped_example_tokens),
        lore_key_templates=tuple(lore_key_templates),
        recovered_examples=effective_examples.recovered,
        still_unrecognized_examples=effective_examples.still_unrecognized,
        truncated=truncated,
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
                preview = version if len(version) <= 64 else f"{version[:61]}..."
                raise CharacterCardValidationError(
                    "unsupported_spec_version",
                    f"Unparseable chara_card_v3 spec_version: {preview!r}.",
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


def _has_dropped_v3_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def normalize_character_card(raw_bytes: bytes) -> NormalizedCard:
    """Parse, validate, and normalize a PNG or JSON character card upload."""
    normalizer_version = NORMALIZER_VERSION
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
        if source_spec == SOURCE_SPEC_V3:
            dropped_v3 = [
                field
                for field in _DROPPED_V3_FIELDS
                if _has_dropped_v3_value(card_data.get(field))
            ]
            if len(dropped_v3) == 1:
                warnings.add(f"Unsupported V3 field dropped: {dropped_v3[0]}.")
            elif dropped_v3:
                warnings.add(f"Unsupported V3 fields dropped: {', '.join(dropped_v3)}.")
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

    examples, unrecognized_examples = _parse_example_blocks(
        mes_example,
        warnings,
        card_name=name,
    )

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

    macro_diagnostics = analyze_card_macro_compatibility(name, definition_core)
    for diag_warning in macro_diagnostics.import_warnings():
        warnings.add(diag_warning)

    final_warnings = warnings.finalize()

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


def count_card_assignments(conn: sqlite3.Connection, card_id: int) -> int:
    """Return the active assignment count for ``card_id``.

    Counts global default references in ``chat_settings.default_character_id`` and
    per-channel override references in ``channel_chat_overrides.character_id``.
    """
    default_row = conn.execute(
        "SELECT COUNT(*) FROM chat_settings WHERE default_character_id = ?",
        (card_id,),
    ).fetchone()
    override_row = conn.execute(
        "SELECT COUNT(*) FROM channel_chat_overrides WHERE character_id = ?",
        (card_id,),
    ).fetchone()
    default_count = int(default_row[0]) if default_row is not None else 0
    override_count = int(override_row[0]) if override_row is not None else 0
    return default_count + override_count


def import_character_card(
    conn: sqlite3.Connection,
    raw_bytes: bytes,
    *,
    actor: str | None = None,
    now: datetime | None = None,
) -> CharacterCardImportResult:
    """Parse, normalize, and store an immutable character card row.

    Resolves concurrent duplicate imports atomically via ``import_hash UNIQUE``.
    Leaves ``chat_settings.revision`` unchanged.
    """
    clean_actor = _normalize_actor(actor) if actor is not None else None
    normalized = normalize_character_card(raw_bytes)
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


def factory_character_definition() -> dict[str, Any]:
    """Return a fresh copy of the normalized factory character definition."""
    return {
        "description": "",
        "personality": "",
        "scenario": "",
        "system_prompt": "",
        "post_history_instructions": "",
        "examples": [],
        "unrecognized_examples": [],
        "greetings": {
            "first_mes": "",
            "alternate_greetings": [],
        },
        "creator_metadata": {
            "creator": "",
            "character_version": "",
            "creator_notes": "",
            "tags": [],
            "nickname": "",
        },
        "lore_entries": [],
        "warnings": [],
    }


def canonical_definition_json(definition: Mapping[str, Any]) -> str:
    """Serialize a stored card definition as canonical compact UTF-8 JSON."""
    return json.dumps(
        definition,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def is_upload_import_hash(catalog_key: str) -> bool:
    """Return True when ``catalog_key`` is a SHA-256 upload digest."""
    return isinstance(catalog_key, str) and bool(_UPLOAD_IMPORT_HASH_RE.fullmatch(catalog_key))


def card_kind(catalog_key: str, source_spec: str) -> str:
    """Return the coarse audit kind for a stored card row."""
    if source_spec == SOURCE_SPEC_BUILTIN or catalog_key == BUILTIN_DEFAULT_CATALOG_KEY:
        return SOURCE_SPEC_BUILTIN
    if source_spec == SOURCE_SPEC_CUSTOM or catalog_key.startswith(CUSTOM_CATALOG_KEY_PREFIX):
        return SOURCE_SPEC_CUSTOM
    return "imported"


def _serialize_example_block_for_editor(block: Any) -> str | None:
    """Serialize one valid recognized example block into editor textarea lines."""
    if not isinstance(block, (list, tuple)) or not block:
        return None
    turn_lines: list[str] = []
    for turn in block:
        if not isinstance(turn, Mapping):
            return None
        speaker = turn.get("speaker")
        content = turn.get("content")
        if speaker not in ("user", "char") or not isinstance(content, str):
            return None
        turn_lines.append(f"{{{{{speaker}}}}}: {content}")
    return "\n".join(turn_lines) if turn_lines else None


def serialize_examples_for_editor(examples: Sequence[Any]) -> str:
    """Render normalized recognized example blocks into the editor textarea format."""
    rendered_blocks: list[str] = []
    for block in examples:
        serialized = _serialize_example_block_for_editor(block)
        if serialized is not None:
            rendered_blocks.append(serialized)
    return "\n<START>\n".join(rendered_blocks)


def expected_form_text(stored_text: str) -> str:
    """Return the LF-normalized text submitted by a browser for an untouched textarea."""
    return _normalize_line_endings(stored_text).replace("\x00", "\ufffd")


def render_textarea_value(stored_text: str) -> str:
    """Render a stored multiline field for HTML ``<textarea>`` prefill.

    Replaces legacy NUL bytes with U+FFFD to match HTML parsing and emits an extra
    leading newline when the value begins with LF so the HTML parser preserves it.
    """
    expected = expected_form_text(stored_text)
    if expected.startswith("\n"):
        return "\n" + expected
    return expected


def _parse_editor_example_segment(
    segment_text: str,
    *,
    card_name: str | None = None,
) -> list[list[dict[str, str]]]:
    """Parse one editor example segment using the shared portable syntax rules."""
    nonblank_blocks = _split_example_blocks(segment_text)
    parsed_blocks: list[list[dict[str, str]]] = []
    for lines in nonblank_blocks:
        parsed = _parse_example_block_lines(lines, card_name=card_name)
        if parsed is None:
            raise CharacterCardValidationError(
                "malformed_example_block",
                "Each example block must start with {{user}}:, {{char}}:, <USER>:, <BOT>:, "
                "or the exact card name followed by ':' and have non-blank turn text.",
            )
        parsed_blocks.append(parsed)
    return parsed_blocks


def parse_editor_examples(
    raw_text: str,
    *,
    card_name: str | None = None,
) -> list[list[dict[str, str]]]:
    """Validate and parse editor example dialogue text into normalized blocks."""
    if not isinstance(raw_text, str):
        raise CharacterCardValidationError(
            "invalid_field_type",
            "Field 'examples' must be a string.",
        )
    normalized = _normalize_line_endings(raw_text)
    _validate_unicode_scalars(normalized)
    if len(normalized.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
        raise CharacterCardValidationError(
            "text_field_too_large",
            f"Example dialogue exceeds {MAX_TEXT_FIELD_BYTES} UTF-8 bytes.",
        )
    if not normalized.strip():
        return []

    nonblank_blocks = _split_example_blocks(normalized)
    if len(nonblank_blocks) > MAX_EXAMPLE_BLOCKS:
        raise CharacterCardValidationError(
            "too_many_example_blocks",
            f"Example dialogue has {len(nonblank_blocks)} blocks; at most {MAX_EXAMPLE_BLOCKS} blocks are allowed.",
        )

    return _parse_editor_example_segment(normalized, card_name=card_name)


def _merge_editor_examples(
    submitted_lf: str,
    stored_examples: Sequence[Any],
    *,
    card_name: str | None = None,
) -> list[list[dict[str, str]]]:
    """Merge changed editor examples while reusing untouched stored blocks verbatim.

    Splits on exact ``<START>`` lines (matching ``serialize_examples_for_editor``) so
    continuation lines like ``<start>``, ``<BOT>:``, or the card name inside an
    untouched stored block are not re-split or reparsed.
    """
    _validate_unicode_scalars(submitted_lf)
    if len(submitted_lf.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
        raise CharacterCardValidationError(
            "text_field_too_large",
            f"Example dialogue exceeds {MAX_TEXT_FIELD_BYTES} UTF-8 bytes.",
        )
    if not submitted_lf.strip():
        return []

    stored_queues: dict[str, deque[list[dict[str, str]]]] = {}
    stored_templates: dict[str, list[dict[str, str]]] = {}
    for block in stored_examples:
        serialized = _serialize_example_block_for_editor(block)
        if serialized is None or not isinstance(block, list):
            continue
        expected_key = expected_form_text(serialized)
        copied = [{"speaker": str(turn["speaker"]), "content": str(turn["content"])} for turn in block]
        stored_queues.setdefault(expected_key, deque()).append(copied)
        stored_templates.setdefault(expected_key, copied)

    raw_segments: list[list[str]] = [[]]
    for line in submitted_lf.split("\n"):
        if line.strip() == "<START>":
            raw_segments.append([])
        else:
            raw_segments[-1].append(line)

    merged: list[list[dict[str, str]]] = []
    for seg in raw_segments:
        raw_seg_text = "\n".join(seg)
        match_key: str | None = None
        if raw_seg_text in stored_templates:
            match_key = raw_seg_text
        else:
            start = 0
            end = len(seg)
            while start < end and not seg[start].strip():
                start += 1
            while end > start and not seg[end - 1].strip():
                end -= 1
            if start == end:
                continue
            trimmed_text = "\n".join(seg[start:end])
            if trimmed_text in stored_templates:
                match_key = trimmed_text

        if match_key is not None:
            queue = stored_queues.get(match_key)
            if queue:
                reused = queue.popleft()
            else:
                reused = [dict(turn) for turn in stored_templates[match_key]]
            merged.append(reused)
        else:
            merged.extend(_parse_editor_example_segment(raw_seg_text, card_name=card_name))

    if len(merged) > MAX_EXAMPLE_BLOCKS:
        raise CharacterCardValidationError(
            "too_many_example_blocks",
            f"Example dialogue has {len(merged)} blocks; at most {MAX_EXAMPLE_BLOCKS} blocks are allowed.",
        )
    return merged


def _validate_expected_revision(expected_revision: Any) -> int:
    if (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 0
    ):
        raise CharacterCardValidationError(
            "invalid_revision",
            "Expected revision must be a non-negative integer.",
        )
    return expected_revision


def _validate_draft_types(draft: CharacterCardDraft) -> None:
    if not isinstance(draft, CharacterCardDraft):
        raise CharacterCardValidationError(
            "invalid_draft",
            "Character card draft must be a CharacterCardDraft.",
        )
    for attr in ("name", *_EDITABLE_TEXT_FIELDS, "examples_text"):
        if not isinstance(getattr(draft, attr), str):
            raise CharacterCardValidationError(
                "invalid_field_type",
                f"Field {attr!r} must be a string.",
            )


def _load_chat_revision(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()
    if row is None:
        raise CharacterCardError("settings_missing", "Chat settings row is missing.")
    return int(row["revision"])


def _bump_chat_revision(
    conn: sqlite3.Connection,
    *,
    expected_revision: int,
    updated_at: str,
) -> int:
    cursor = conn.execute(
        "UPDATE chat_settings "
        "SET revision = revision + 1, updated_at = ? "
        "WHERE id = 1 AND revision = ?",
        (updated_at, expected_revision),
    )
    if cursor.rowcount == 0:
        actual = _load_chat_revision(conn)
        raise CharacterCardRevisionConflictError(
            expected_revision=expected_revision,
            actual_revision=actual,
        )
    return expected_revision + 1


def decode_character_card_row(
    row: sqlite3.Row,
    *,
    assignment_count: int = 0,
) -> CharacterCardRecord | None:
    """Decode a stored ``character_cards`` row into a ``CharacterCardRecord``.

    Shared between the panel and runtime mention path. Returns ``None`` when
    ``definition_json`` cannot be decoded as a JSON object.
    """
    raw_json = row["definition_json"]
    if not isinstance(raw_json, str):
        return None
    try:
        definition = json.loads(raw_json)
    except (ValueError, TypeError):
        return None
    if not isinstance(definition, dict):
        return None
    return CharacterCardRecord(
        id=int(row["id"]),
        name=str(row["name"]),
        source_spec=str(row["source_spec"]),
        normalizer_version=int(row["normalizer_version"]),
        definition=definition,
        definition_json=raw_json,
        import_hash=str(row["import_hash"]),
        created_at=str(row["created_at"]),
        assignment_count=assignment_count,
    )


def load_character_card_record(
    conn: sqlite3.Connection,
    card_id: int,
    *,
    include_assignments: bool = True,
) -> CharacterCardRecord | None:
    """Load and decode one stored character card row by ID."""
    row = conn.execute(
        "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
        "FROM character_cards WHERE id = ?",
        (card_id,),
    ).fetchone()
    if row is None:
        return None
    assignments = count_card_assignments(conn, int(row["id"])) if include_assignments else 0
    return decode_character_card_row(row, assignment_count=assignments)


def get_character_card_by_catalog_key(
    conn: sqlite3.Connection,
    catalog_key: str,
    *,
    include_assignments: bool = True,
) -> CharacterCardRecord | None:
    """Load and decode one stored character card row by its catalog key."""
    row = conn.execute(
        "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
        "FROM character_cards WHERE import_hash = ?",
        (catalog_key,),
    ).fetchone()
    if row is None:
        return None
    assignments = count_card_assignments(conn, int(row["id"])) if include_assignments else 0
    return decode_character_card_row(row, assignment_count=assignments)


def load_character_card_snapshot(
    conn: sqlite3.Connection,
    card_id: int,
) -> tuple[int, CharacterCardRecord | None]:
    """Read the current chat settings revision and target card in one read snapshot."""
    with read_transaction(conn):
        revision = _load_chat_revision(conn)
        card = load_character_card_record(conn, card_id, include_assignments=True)
        return (revision, card)


def list_character_cards(conn: sqlite3.Connection) -> list[CharacterCardSummary]:
    """Return all character cards ordered newest first with assignment counts."""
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
            assignment_count=count_card_assignments(conn, int(row["id"])),
        )
        for row in rows
    ]


def get_character_card(conn: sqlite3.Connection, card_id: int) -> CharacterCardRecord | None:
    """Fetch a single character card record by ID, or ``None`` if absent."""
    return load_character_card_record(conn, card_id, include_assignments=True)


def create_character_card(
    conn: sqlite3.Connection,
    draft: CharacterCardDraft,
    *,
    expected_revision: int,
    actor: str | None = None,
    now: datetime | None = None,
) -> CharacterCardSaveResult:
    """Create a new custom character card atomically with revision CAS and audit."""
    rev = _validate_expected_revision(expected_revision)
    _validate_draft_types(draft)
    clean_actor = _normalize_actor(actor) if actor is not None else None
    created_at = _utc_iso(now)

    with transaction(conn):
        current_revision = _load_chat_revision(conn)
        if current_revision != rev:
            raise CharacterCardRevisionConflictError(
                expected_revision=rev,
                actual_revision=current_revision,
            )

        field_errors: dict[str, str] = {}
        validated_name = ""
        try:
            _validate_unicode_scalars(draft.name)
            validated_name = _validate_card_name(draft.name)
        except CharacterCardError as exc:
            field_errors["name"] = str(exc)

        validated_text: dict[str, str] = {}
        for field_name in _EDITABLE_TEXT_FIELDS:
            raw_val = getattr(draft, field_name)
            try:
                _validate_unicode_scalars(raw_val)
                validated_text[field_name] = _validate_text_field(
                    raw_val,
                    field_name=field_name,
                    required=False,
                )
            except CharacterCardError as exc:
                field_errors[field_name] = str(exc)

        validated_examples: list[list[dict[str, str]]] = []
        try:
            validated_examples = parse_editor_examples(
                draft.examples_text,
                card_name=validated_name or None,
            )
        except CharacterCardError as exc:
            field_errors["examples"] = str(exc)

        if field_errors:
            raise CharacterCardFormValidationError(field_errors)

        definition = factory_character_definition()
        for field_name in _EDITABLE_TEXT_FIELDS:
            definition[field_name] = validated_text[field_name]
        definition["examples"] = validated_examples

        definition_json = canonical_definition_json(definition)
        if len(definition_json.encode("utf-8")) > MAX_NORMALIZED_JSON_BYTES:
            raise CharacterCardFormValidationError(
                {
                    "__all__": (
                        f"Combined card definition exceeds {MAX_NORMALIZED_JSON_BYTES} UTF-8 bytes."
                    )
                },
                category="normalized_json_too_large",
            )

        catalog_key = f"{CUSTOM_CATALOG_KEY_PREFIX}{uuid.uuid4()}"
        cursor = conn.execute(
            "INSERT INTO character_cards "
            "(name, source_spec, normalizer_version, definition_json, import_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                validated_name,
                SOURCE_SPEC_CUSTOM,
                NORMALIZER_VERSION,
                definition_json,
                catalog_key,
                created_at,
            ),
        )
        card_id = int(cursor.lastrowid)
        new_revision = _bump_chat_revision(
            conn,
            expected_revision=rev,
            updated_at=created_at,
        )

        populated_fields = ["name"]
        for field_name in _EDITABLE_TEXT_FIELDS:
            if validated_text[field_name]:
                populated_fields.append(field_name)
        if validated_examples:
            populated_fields.append("examples")
        changed_fields = tuple(sorted(populated_fields))

        if clean_actor is not None:
            audit_change = {
                "card_id": card_id,
                "kind": SOURCE_SPEC_CUSTOM,
                "source_spec": SOURCE_SPEC_CUSTOM,
                "normalizer_version": NORMALIZER_VERSION,
                "revision": new_revision,
                "changed_fields": list(changed_fields),
            }
            conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    created_at,
                    clean_actor,
                    "character.card.create",
                    f"character_card:{card_id}",
                    json.dumps(audit_change, sort_keys=True),
                ),
            )

        record = CharacterCardRecord(
            id=card_id,
            name=validated_name,
            source_spec=SOURCE_SPEC_CUSTOM,
            normalizer_version=NORMALIZER_VERSION,
            definition=definition,
            definition_json=definition_json,
            import_hash=catalog_key,
            created_at=created_at,
            assignment_count=0,
        )
        return CharacterCardSaveResult(
            card=record,
            changed=True,
            revision=new_revision,
            changed_fields=changed_fields,
        )


def update_character_card(
    conn: sqlite3.Connection,
    card_id: int,
    draft: CharacterCardDraft,
    *,
    expected_revision: int,
    actor: str | None = None,
    now: datetime | None = None,
) -> CharacterCardSaveResult:
    """Update an existing character card in place with revision CAS and untouched preservation."""
    rev = _validate_expected_revision(expected_revision)
    _validate_draft_types(draft)
    clean_actor = _normalize_actor(actor) if actor is not None else None
    updated_at = _utc_iso(now)

    with transaction(conn):
        current_revision = _load_chat_revision(conn)
        if current_revision != rev:
            raise CharacterCardRevisionConflictError(
                expected_revision=rev,
                actual_revision=current_revision,
            )

        if isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1 or card_id > _SQLITE_INT64_MAX:
            raise CharacterCardNotFoundError(card_id)

        row = conn.execute(
            "SELECT id, name, source_spec, normalizer_version, definition_json, import_hash, created_at "
            "FROM character_cards WHERE id = ?",
            (card_id,),
        ).fetchone()
        if row is None:
            raise CharacterCardNotFoundError(card_id)

        assignments = count_card_assignments(conn, card_id)
        existing = decode_character_card_row(row, assignment_count=assignments)
        if existing is None:
            raise CharacterCardValidationError(
                "corrupt_card_definition",
                "Stored character card definition is invalid.",
            )

        existing_defn = existing.definition
        field_errors: dict[str, str] = {}

        validated_name = existing.name
        try:
            _validate_unicode_scalars(draft.name)
            validated_name = _validate_card_name(draft.name)
        except CharacterCardError as exc:
            field_errors["name"] = str(exc)

        merged_text: dict[str, str] = {}
        for field_name in _EDITABLE_TEXT_FIELDS:
            stored_val = str(existing_defn.get(field_name, ""))
            submitted_raw = getattr(draft, field_name)
            submitted_lf = _normalize_line_endings(submitted_raw)
            if submitted_lf == expected_form_text(stored_val):
                merged_text[field_name] = stored_val
            else:
                try:
                    _validate_unicode_scalars(submitted_lf)
                    if len(submitted_lf.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
                        raise CharacterCardValidationError(
                            "text_field_too_large",
                            f"Field {field_name!r} exceeds {MAX_TEXT_FIELD_BYTES} UTF-8 bytes.",
                        )
                    merged_text[field_name] = submitted_lf
                except CharacterCardError as exc:
                    field_errors[field_name] = str(exc)

        stored_examples = existing_defn.get("examples", [])
        if not isinstance(stored_examples, list):
            stored_examples = []
        expected_examples_text = expected_form_text(
            serialize_examples_for_editor(stored_examples)
        )
        submitted_examples_lf = _normalize_line_endings(draft.examples_text)
        if submitted_examples_lf == expected_examples_text:
            merged_examples = stored_examples
        else:
            try:
                merged_examples = _merge_editor_examples(
                    submitted_examples_lf,
                    stored_examples,
                    card_name=validated_name,
                )
            except CharacterCardError as exc:
                field_errors["examples"] = str(exc)
                merged_examples = stored_examples

        if field_errors:
            raise CharacterCardFormValidationError(field_errors)

        merged_definition = dict(existing_defn)
        for field_name in _EDITABLE_TEXT_FIELDS:
            merged_definition[field_name] = merged_text[field_name]
        merged_definition["examples"] = merged_examples

        new_definition_json = canonical_definition_json(merged_definition)
        if len(new_definition_json.encode("utf-8")) > MAX_NORMALIZED_JSON_BYTES:
            raise CharacterCardFormValidationError(
                {
                    "__all__": (
                        f"Combined card definition exceeds {MAX_NORMALIZED_JSON_BYTES} UTF-8 bytes."
                    )
                },
                category="normalized_json_too_large",
            )

        changed_list: list[str] = []
        if validated_name != existing.name:
            changed_list.append("name")
        for field_name in _EDITABLE_TEXT_FIELDS:
            if merged_text[field_name] != existing_defn.get(field_name, ""):
                changed_list.append(field_name)
        if merged_examples != stored_examples:
            changed_list.append("examples")

        if not changed_list:
            return CharacterCardSaveResult(
                card=existing,
                changed=False,
                revision=current_revision,
                changed_fields=(),
            )

        conn.execute(
            "UPDATE character_cards SET name = ?, definition_json = ? WHERE id = ?",
            (validated_name, new_definition_json, card_id),
        )
        new_revision = _bump_chat_revision(
            conn,
            expected_revision=rev,
            updated_at=updated_at,
        )
        changed_fields = tuple(sorted(changed_list))

        if clean_actor is not None:
            audit_change = {
                "card_id": card_id,
                "kind": card_kind(existing.import_hash, existing.source_spec),
                "source_spec": existing.source_spec,
                "normalizer_version": existing.normalizer_version,
                "revision": new_revision,
                "changed_fields": list(changed_fields),
            }
            conn.execute(
                "INSERT INTO audit_log (at, actor, action, target, change_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    updated_at,
                    clean_actor,
                    "character.card.update",
                    f"character_card:{card_id}",
                    json.dumps(audit_change, sort_keys=True),
                ),
            )

        updated_record = CharacterCardRecord(
            id=existing.id,
            name=validated_name,
            source_spec=existing.source_spec,
            normalizer_version=existing.normalizer_version,
            definition=merged_definition,
            definition_json=new_definition_json,
            import_hash=existing.import_hash,
            created_at=existing.created_at,
            assignment_count=existing.assignment_count,
        )
        return CharacterCardSaveResult(
            card=updated_record,
            changed=True,
            revision=new_revision,
            changed_fields=changed_fields,
        )


def delete_character_card(
    conn: sqlite3.Connection,
    card_id: int,
    *,
    expected_revision: int,
    actor: str | None = None,
    now: datetime | None = None,
) -> int:
    """Delete an unassigned character card atomically with revision CAS.

    Raises ``CharacterCardRevisionConflictError`` if ``expected_revision`` is stale,
    ``CharacterCardNotFoundError`` if the row does not exist, and
    ``CharacterCardConflictError`` if the card is referenced by an assignment
    or any foreign key constraint.
    """
    rev = _validate_expected_revision(expected_revision)
    clean_actor = _normalize_actor(actor) if actor is not None else None
    deleted_at = _utc_iso(now)

    with transaction(conn):
        current_revision = _load_chat_revision(conn)
        if current_revision != rev:
            raise CharacterCardRevisionConflictError(
                expected_revision=rev,
                actual_revision=current_revision,
            )

        if isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1 or card_id > _SQLITE_INT64_MAX:
            raise CharacterCardNotFoundError(card_id)

        row = conn.execute(
            "SELECT id, source_spec, normalizer_version, import_hash "
            "FROM character_cards WHERE id = ?",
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
                assignment_count=count_card_assignments(conn, card_id),
            ) from exc

        new_revision = _bump_chat_revision(
            conn,
            expected_revision=rev,
            updated_at=deleted_at,
        )

        if clean_actor is not None:
            audit_change = {
                "card_id": card_id,
                "kind": card_kind(str(row["import_hash"]), str(row["source_spec"])),
                "source_spec": str(row["source_spec"]),
                "normalizer_version": int(row["normalizer_version"]),
                "revision": new_revision,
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
        return new_revision
