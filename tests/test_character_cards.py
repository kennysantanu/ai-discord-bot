"""Unit tests for character card import, normalization, canonical hashing, catalog, and migration 007."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sqlite3
import struct
import tempfile
import threading
import unittest
from unittest import mock
import zlib

from aibot.core.character_cards import (
    MAX_DECODED_JSON_BYTES,
    MAX_LORE_CONTENT_BYTES,
    MAX_LORE_KEY_BYTES,
    MAX_NAME_CODE_POINTS,
    MAX_TEXT_FIELD_BYTES,
    MAX_UPLOAD_BYTES,
    MAX_WARNING_LENGTH,
    MAX_WARNINGS,
    NORMALIZER_VERSION,
    PNG_SIGNATURE,
    SOURCE_SPEC_V1,
    SOURCE_SPEC_V2,
    SOURCE_SPEC_V3,
    CharacterCardConflictError,
    CharacterCardNotFoundError,
    CharacterCardParseError,
    CharacterCardValidationError,
    compute_import_hash,
    count_card_assignments,
    delete_character_card,
    extract_png_card_payload,
    get_character_card,
    import_character_card,
    list_character_cards,
    normalize_character_card,
    parse_strict_json,
)
from aibot.core.db import connect, transaction
from aibot.core.migrate import current_version, default_migrations_dir, migrate


def _png_chunk(chunk_type: bytes, data: bytes, *, crc_override: int | None = None) -> bytes:
    crc = (zlib.crc32(chunk_type + data) & 0xFFFFFFFF) if crc_override is None else crc_override
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _text_chunk(keyword: str, payload: bytes, *, crc_override: int | None = None) -> bytes:
    return _png_chunk(b"tEXt", keyword.encode("latin-1") + b"\x00" + payload, crc_override=crc_override)


def _card_text_chunk(keyword: str, card_obj: dict[str, object]) -> bytes:
    encoded = base64.b64encode(json.dumps(card_obj, ensure_ascii=False).encode("utf-8"))
    return _text_chunk(keyword, encoded)


def _build_png(chunks: list[bytes], *, include_iend: bool = True, trailing: bytes = b"") -> bytes:
    # Minimal valid IHDR (1x1 RGB) without ever needing pixel decoding.
    ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    parts = [PNG_SIGNATURE, _png_chunk(b"IHDR", ihdr_data), *chunks]
    if include_iend:
        parts.append(_png_chunk(b"IEND", b""))
    if trailing:
        parts.append(trailing)
    return b"".join(parts)


def _v1_card(**overrides: object) -> dict[str, object]:
    card: dict[str, object] = {
        "name": "Clockwork Archivist",
        "description": "A brass automaton tending a quiet observatory.",
        "personality": "Methodical, dryly humorous, patient.",
        "scenario": "Late evening inside the star chart gallery.",
        "first_mes": "Welcome back, {{user}}. The lenses are calibrated.",
        "mes_example": "<START>\n{{user}}: Any comets tonight?\n{{char}}: One faint streak near Lyra.",
    }
    card.update(overrides)
    return card


def _v2_card(data_overrides: dict[str, object] | None = None, **top_overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "name": "Clockwork Archivist",
        "description": "A brass automaton tending a quiet observatory.",
        "personality": "Methodical, dryly humorous, patient.",
        "scenario": "Late evening inside the star chart gallery.",
        "first_mes": "Welcome back, {{user}}. The lenses are calibrated.",
        "mes_example": "<START>\n{{user}}: Any comets tonight?\n{{char}}: One faint streak near Lyra.",
        "system_prompt": "Stay concise and grounded.",
        "post_history_instructions": "Answer in character as {{char}}.",
        "alternate_greetings": ["The brass dome creaks open."],
        "creator": "Observatory Guild",
        "character_version": "1.0",
        "creator_notes": "Synthetic original fixture.",
        "tags": ["astronomy", "clockwork"],
        "extensions": {},
    }
    if data_overrides:
        data.update(data_overrides)
    card: dict[str, object] = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": data,
    }
    card.update(top_overrides)
    return card


def _v3_card(
    data_overrides: dict[str, object] | None = None,
    *,
    spec_version: str = "3.0",
    **top_overrides: object,
) -> dict[str, object]:
    card = _v2_card(data_overrides)
    card["spec"] = "chara_card_v3"
    card["spec_version"] = spec_version
    card.update(top_overrides)
    return card


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class TestPngExtraction(unittest.TestCase):
    def test_prefers_ccv3_over_chara_case_insensitively_regardless_of_order(self) -> None:
        v2 = _v2_card({"name": "From Chara"})
        v3 = _v3_card({"name": "From CCv3"})
        # Place Chara before CCv3 with mixed case keywords.
        png = _build_png([_card_text_chunk("Chara", v2), _card_text_chunk("CCv3", v3)])

        card = normalize_character_card(png)
        self.assertEqual(card.source_spec, SOURCE_SPEC_V3)
        self.assertEqual(card.name, "From CCv3")

    def test_chara_only_v1_and_v2_pngs_extract_cleanly(self) -> None:
        v1_png = _build_png([_card_text_chunk("CHARA", _v1_card(name="V1 Automaton"))])
        v1_norm = normalize_character_card(v1_png)
        self.assertEqual(v1_norm.source_spec, SOURCE_SPEC_V1)
        self.assertEqual(v1_norm.name, "V1 Automaton")

        v2_png = _build_png([_card_text_chunk("chara", _v2_card({"name": "V2 Automaton"}))])
        v2_norm = normalize_character_card(v2_png)
        self.assertEqual(v2_norm.source_spec, SOURCE_SPEC_V2)
        self.assertEqual(v2_norm.name, "V2 Automaton")

    def test_crc_failures_rejected_on_ihdr_text_and_iend(self) -> None:
        # Bad CRC on tEXt chunk.
        bad_text = _build_png(
            [_text_chunk("chara", base64.b64encode(_json_bytes(_v1_card())), crc_override=0xDEADBEEF)]
        )
        with self.assertRaises(CharacterCardParseError) as cm:
            extract_png_card_payload(bad_text)
        self.assertEqual(cm.exception.category, "png_crc_mismatch")

        # Bad CRC on IHDR chunk.
        ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        bad_ihdr = (
            PNG_SIGNATURE
            + _png_chunk(b"IHDR", ihdr_data, crc_override=0x12345678)
            + _card_text_chunk("chara", _v1_card())
            + _png_chunk(b"IEND", b"")
        )
        with self.assertRaises(CharacterCardParseError) as cm2:
            extract_png_card_payload(bad_ihdr)
        self.assertEqual(cm2.exception.category, "png_crc_mismatch")

        # Bad CRC on IEND chunk.
        bad_iend = _build_png(
            [_card_text_chunk("chara", _v1_card()), _png_chunk(b"IEND", b"", crc_override=0x0)],
            include_iend=False,
        )
        with self.assertRaises(CharacterCardParseError) as cm3:
            extract_png_card_payload(bad_iend)
        self.assertEqual(cm3.exception.category, "png_crc_mismatch")

    def test_length_and_truncation_failures_rejected(self) -> None:
        # Truncated right after signature.
        with self.assertRaises(CharacterCardParseError) as cm:
            extract_png_card_payload(PNG_SIGNATURE)
        self.assertEqual(cm.exception.category, "png_truncated")

        # Truncated mid-chunk header.
        with self.assertRaises(CharacterCardParseError) as cm2:
            extract_png_card_payload(PNG_SIGNATURE + b"\x00\x00\x00")
        self.assertEqual(cm2.exception.category, "png_truncated")

        # Chunk length extends past EOF.
        oversized_len_chunk = struct.pack(">I", 9999) + b"tEXt" + b"short"
        with self.assertRaises(CharacterCardParseError) as cm3:
            extract_png_card_payload(PNG_SIGNATURE + oversized_len_chunk)
        self.assertEqual(cm3.exception.category, "png_truncated")

        # Chunk length exceeds 31-bit PNG limit.
        huge_len = struct.pack(">I", 0x80000000) + b"tEXt" + b"\x00\x00\x00\x00"
        with self.assertRaises(CharacterCardParseError) as cm4:
            extract_png_card_payload(PNG_SIGNATURE + huge_len)
        self.assertEqual(cm4.exception.category, "png_invalid_chunk_length")

        # Missing IEND.
        no_iend = _build_png([_card_text_chunk("chara", _v1_card())], include_iend=False)
        with self.assertRaises(CharacterCardParseError) as cm5:
            extract_png_card_payload(no_iend)
        self.assertEqual(cm5.exception.category, "png_truncated")

        # Non-zero IEND length.
        bad_iend_len = _build_png(
            [_card_text_chunk("chara", _v1_card()), _png_chunk(b"IEND", b"x")],
            include_iend=False,
        )
        with self.assertRaises(CharacterCardParseError) as cm6:
            extract_png_card_payload(bad_iend_len)
        self.assertEqual(cm6.exception.category, "png_invalid_iend")

    def test_stops_at_iend_and_ignores_trailing_chunks(self) -> None:
        trailing_dup = _card_text_chunk("chara", _v1_card(name="After IEND")) + b"\xff\x00corrupt"
        png = _build_png([_card_text_chunk("chara", _v1_card(name="Before IEND"))], trailing=trailing_dup)
        card = normalize_character_card(png)
        self.assertEqual(card.name, "Before IEND")

    def test_duplicate_recognized_chunks_rejected(self) -> None:
        dup_chara = _build_png(
            [_card_text_chunk("chara", _v1_card()), _card_text_chunk("CHARA", _v1_card())]
        )
        with self.assertRaises(CharacterCardParseError) as cm:
            extract_png_card_payload(dup_chara)
        self.assertEqual(cm.exception.category, "duplicate_png_chunk")

        dup_ccv3 = _build_png(
            [_card_text_chunk("ccv3", _v3_card()), _card_text_chunk("CCV3", _v3_card())]
        )
        with self.assertRaises(CharacterCardParseError) as cm2:
            extract_png_card_payload(dup_ccv3)
        self.assertEqual(cm2.exception.category, "duplicate_png_chunk")

        # Even with valid ccv3, duplicate chara chunks are rejected.
        dup_chara_with_ccv3 = _build_png(
            [
                _card_text_chunk("ccv3", _v3_card()),
                _card_text_chunk("chara", _v2_card()),
                _card_text_chunk("Chara", _v2_card()),
            ]
        )
        with self.assertRaises(CharacterCardParseError) as cm3:
            extract_png_card_payload(dup_chara_with_ccv3)
        self.assertEqual(cm3.exception.category, "duplicate_png_chunk")

    def test_missing_metadata_and_malformed_text_chunk_rejected(self) -> None:
        no_meta = _build_png([_text_chunk("Comment", b"just a note"), _png_chunk(b"IDAT", b"not-real-zlib")])
        with self.assertRaises(CharacterCardParseError) as cm:
            extract_png_card_payload(no_meta)
        self.assertEqual(cm.exception.category, "missing_png_metadata")

        no_nul = _build_png([_png_chunk(b"tEXt", b"chara_without_nul")])
        with self.assertRaises(CharacterCardParseError) as cm2:
            extract_png_card_payload(no_nul)
        self.assertEqual(cm2.exception.category, "png_malformed_text_chunk")

    def test_malformed_preferred_ccv3_reports_error_even_with_valid_chara(self) -> None:
        valid_chara = _card_text_chunk("chara", _v2_card({"name": "Fallback Chara"}))

        # Invalid base64 in ccv3.
        bad_b64 = _build_png([valid_chara, _text_chunk("ccv3", b"!!!not-base64!!!")])
        with self.assertRaises(CharacterCardParseError) as cm1:
            normalize_character_card(bad_b64)
        self.assertEqual(cm1.exception.category, "invalid_base64")

        # Invalid UTF-8 in ccv3.
        bad_utf8 = _build_png([valid_chara, _text_chunk("ccv3", base64.b64encode(b"\xff\xfe"))])
        with self.assertRaises(CharacterCardParseError) as cm2:
            normalize_character_card(bad_utf8)
        self.assertEqual(cm2.exception.category, "invalid_utf8")

        # Invalid JSON in ccv3.
        bad_json = _build_png([valid_chara, _text_chunk("ccv3", base64.b64encode(b"{broken"))])
        with self.assertRaises(CharacterCardParseError) as cm3:
            normalize_character_card(bad_json)
        self.assertEqual(cm3.exception.category, "invalid_json")

        # Unsupported spec in ccv3.
        bad_spec = _build_png(
            [valid_chara, _card_text_chunk("ccv3", {"spec": "unknown_v9", "spec_version": "9.0", "data": {}})]
        )
        with self.assertRaises(CharacterCardValidationError) as cm4:
            normalize_character_card(bad_spec)
        self.assertEqual(cm4.exception.category, "unsupported_spec")

    def test_no_network_access_and_no_pixel_decoding(self) -> None:
        v3 = _v3_card(
            {
                "name": "Offline Card",
                "assets": [
                    {
                        "type": "icon",
                        "uri": "https://example.invalid/avatar.png",
                        "name": "main",
                        "ext": "png",
                    }
                ],
                "extensions": {"world": "https://example.invalid/world.json"},
            }
        )
        # IDAT contains arbitrary non-deflate bytes with valid chunk CRC; parser must never decode pixels.
        png = _build_png([_png_chunk(b"IDAT", b"\xde\xad\xbe\xef" * 16), _card_text_chunk("ccv3", v3)])

        with (
            mock.patch.object(socket, "create_connection", side_effect=AssertionError("network call forbidden")),
            mock.patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS lookup forbidden")),
        ):
            card = normalize_character_card(png)

        self.assertEqual(card.name, "Offline Card")
        self.assertNotIn("assets", card.definition)
        self.assertNotIn("extensions", card.definition)
        self.assertIn("Unsupported V3 field dropped: assets.", card.warnings)

    def test_upload_size_limit_enforced(self) -> None:
        oversized = PNG_SIGNATURE + b"\x00" * MAX_UPLOAD_BYTES
        with self.assertRaises(CharacterCardValidationError) as cm:
            normalize_character_card(oversized)
        self.assertEqual(cm.exception.category, "upload_too_large")


class TestStrictJsonParsing(unittest.TestCase):
    def test_duplicate_keys_rejected_at_root_and_nested(self) -> None:
        raw_root = b'{"name": "A", "name": "B"}'
        with self.assertRaises(CharacterCardParseError) as cm1:
            parse_strict_json(raw_root)
        self.assertEqual(cm1.exception.category, "duplicate_json_key")

        raw_nested = b'{"spec": "chara_card_v2", "data": {"a": 1, "a": 2}}'
        with self.assertRaises(CharacterCardParseError) as cm2:
            parse_strict_json(raw_nested)
        self.assertEqual(cm2.exception.category, "duplicate_json_key")

    def test_invalid_utf8_and_invalid_unicode_scalars_rejected(self) -> None:
        for bad_bytes in (b"\xff\xfe{}", b'{"a":"\xc0\xaf"}', b'{"a":"\xed\xa0\x80"}'):
            with self.subTest(bad_bytes=bad_bytes):
                with self.assertRaises(CharacterCardParseError) as cm:
                    parse_strict_json(bad_bytes)
                self.assertEqual(cm.exception.category, "invalid_utf8")

        # Unpaired high and low surrogates via JSON escapes.
        for bad_escape in (
            b'{"name": "bad\\uD800value"}',
            b'{"name": "bad\\uDC00value"}',
            b'{"bad\\uD801key": "ok"}',
        ):
            with self.subTest(bad_escape=bad_escape):
                with self.assertRaises(CharacterCardParseError) as cm:
                    parse_strict_json(bad_escape)
                self.assertEqual(cm.exception.category, "invalid_unicode_scalar")

        # Valid surrogate pair decodes cleanly to a Unicode scalar value.
        valid_pair = parse_strict_json(b'{"emoji": "\\uD83D\\uDE00"}')
        self.assertEqual(valid_pair["emoji"], "\U0001f600")

    def test_nesting_limit_16_accepted_and_17_rejected(self) -> None:
        def _nested_obj(depth: int) -> bytes:
            text = '{"a":' * (depth - 1) + "{}" + "}" * (depth - 1)
            return text.encode("utf-8")

        parsed_16 = parse_strict_json(_nested_obj(16))
        self.assertIsInstance(parsed_16, dict)

        with self.assertRaises(CharacterCardParseError) as cm:
            parse_strict_json(_nested_obj(17))
        self.assertEqual(cm.exception.category, "json_nesting_exceeded")

        # Braces inside string literals must not count toward nesting depth.
        string_braces = parse_strict_json(b'{"text": "{{{{{{{{{{{{{{{{{{{{{{{{{{{{"}')
        self.assertEqual(string_braces["text"], "{" * 28)

    def test_non_json_numbers_rejected(self) -> None:
        for raw in (
            b'{"n": NaN}',
            b'{"n": Infinity}',
            b'{"n": -Infinity}',
            b'{"n": 1e500}',
            b'{"n": -1e500}',
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(CharacterCardParseError) as cm:
                    parse_strict_json(raw)
                self.assertEqual(cm.exception.category, "non_json_number")

    def test_decoded_json_128kib_limit(self) -> None:
        prefix = b'{"x":"'
        suffix = b'"}'
        exact = prefix + b"a" * (MAX_DECODED_JSON_BYTES - len(prefix) - len(suffix)) + suffix
        self.assertEqual(len(exact), MAX_DECODED_JSON_BYTES)
        parsed = parse_strict_json(exact)
        self.assertEqual(len(parsed["x"]), MAX_DECODED_JSON_BYTES - len(prefix) - len(suffix))

        too_big = prefix + b"a" * (MAX_DECODED_JSON_BYTES - len(prefix) - len(suffix) + 1) + suffix
        with self.assertRaises(CharacterCardValidationError) as cm:
            parse_strict_json(too_big)
        self.assertEqual(cm.exception.category, "decoded_json_too_large")

    def test_png_decoded_payload_128kib_limit(self) -> None:
        huge_json = b'{"x":"' + b"a" * MAX_DECODED_JSON_BYTES + b'"}'
        png = _build_png([_text_chunk("chara", base64.b64encode(huge_json))])
        with self.assertRaises(CharacterCardValidationError) as cm:
            extract_png_card_payload(png)
        self.assertEqual(cm.exception.category, "decoded_json_too_large")


class TestCardNormalizationAndLimits(unittest.TestCase):
    def test_v1_v2_v3_normalization_and_newer_v3_warning(self) -> None:
        v1_norm = normalize_character_card(_json_bytes(_v1_card()))
        self.assertEqual(v1_norm.source_spec, SOURCE_SPEC_V1)
        self.assertEqual(v1_norm.normalizer_version, NORMALIZER_VERSION)
        self.assertEqual(v1_norm.warnings, ())

        # V2 nested data takes precedence over legacy top-level copies.
        v2_raw = _v2_card({"name": "Nested Name", "description": "Line1\r\nLine2\rLine3"})
        v2_raw["name"] = "Stale Top Level"
        v2_norm = normalize_character_card(_json_bytes(v2_raw))
        self.assertEqual(v2_norm.source_spec, SOURCE_SPEC_V2)
        self.assertEqual(v2_norm.name, "Nested Name")
        self.assertEqual(v2_norm.definition["description"], "Line1\nLine2\nLine3")

        # V3 3.0 has no version compatibility warning and keeps nickname.
        v3_norm = normalize_character_card(_json_bytes(_v3_card({"nickname": "Archie"})))
        self.assertEqual(v3_norm.source_spec, SOURCE_SPEC_V3)
        self.assertEqual(v3_norm.definition["creator_metadata"]["nickname"], "Archie")
        self.assertEqual(v3_norm.warnings, ())

        # V3 3.1 accepted with compatibility warning.
        v3_newer = normalize_character_card(_json_bytes(_v3_card(spec_version="3.1")))
        self.assertEqual(v3_newer.source_spec, SOURCE_SPEC_V3)
        self.assertTrue(any("3.1" in w for w in v3_newer.warnings))

        # V3 3.0.2 accepted with compatibility warning.
        v3_patch = normalize_character_card(_json_bytes(_v3_card(spec_version="3.0.2")))
        self.assertTrue(any("3.0.2" in w for w in v3_patch.warnings))

    def test_unknown_families_and_unsupported_wrappers_rejected(self) -> None:
        cases = [
            ({"spec": "chara_card_v4", "spec_version": "4.0", "data": _v1_card()}, "unsupported_spec"),
            ({"spec": "chara_card_v1", "spec_version": "1.0", "data": _v1_card()}, "unsupported_spec"),
            ({"spec": "chara_card_v2", "spec_version": "2.1", "data": _v1_card()}, "unsupported_spec_version"),
            ({"spec": "chara_card_v2", "spec_version": 2.0, "data": _v1_card()}, "unsupported_spec_version"),
            ({"spec": "chara_card_v3", "spec_version": "2.9", "data": _v1_card()}, "unsupported_spec_version"),
            ({"spec": "chara_card_v3", "spec_version": "4.0", "data": _v1_card()}, "unsupported_spec_version"),
            ({"spec": "chara_card_v3", "spec_version": "3.1-beta", "data": _v1_card()}, "unsupported_spec_version"),
            ({"spec_version": "2.0", "data": _v1_card()}, "unsupported_wrapper"),
            ({"data": _v1_card()}, "unsupported_wrapper"),
        ]
        for payload, expected_category in cases:
            with self.subTest(expected=expected_category, payload=payload.get("spec")):
                with self.assertRaises(CharacterCardValidationError) as cm:
                    normalize_character_card(_json_bytes(payload))
                self.assertEqual(cm.exception.category, expected_category)

    def test_v3_spec_version_bounded_ascii_validation(self) -> None:
        # 4-digit components are accepted with compatibility warning.
        v3_max = normalize_character_card(_json_bytes(_v3_card(spec_version="3.9999.9999")))
        self.assertEqual(v3_max.source_spec, SOURCE_SPEC_V3)
        self.assertIn(
            "Card uses chara_card_v3 spec_version 3.9999.9999; imported using the supported 3.0 subset.",
            v3_max.warnings,
        )

        # Overlong components (including 5,000 digits) and non-ASCII digits raise
        # CharacterCardValidationError, never a bare ValueError.
        invalid_versions = [
            "3." + "9" * 5000,
            "9" * 5000 + ".0",
            "3.0." + "9" * 5000,
            "3.12345",
            "\u0663.\u0660",  # Arabic-Indic "٣.٠"
            "3.\u0661",
            "3.0.\u0662",
        ]
        for bad_version in invalid_versions:
            with self.subTest(spec_version_len=len(bad_version), prefix=bad_version[:16]):
                try:
                    normalize_character_card(_json_bytes(_v3_card(spec_version=bad_version)))
                except CharacterCardValidationError as exc:
                    self.assertEqual(exc.category, "unsupported_spec_version")
                except ValueError as exc:
                    self.fail(f"Raised bare ValueError instead of CharacterCardValidationError: {exc}")
                else:
                    self.fail(f"Expected CharacterCardValidationError for spec_version={bad_version[:16]!r}")

    def test_v3_dropped_fields_warn_bounded(self) -> None:
        # Non-empty dropped V3 fields emit a single bounded warning naming the dropped fields.
        dropped_all = _v3_card(
            {
                "group_only_greetings": ["Group hello " + ("x" * 2000)],
                "creator_notes_multilingual": {"ja": "メモ " + ("y" * 2000)},
                "assets": [
                    {
                        "type": "icon",
                        "uri": "https://example.invalid/" + ("z" * 1000),
                        "name": "main",
                        "ext": "png",
                    }
                ],
                "source": ["https://example.invalid/source/" + ("w" * 1000)],
            }
        )
        norm_all = normalize_character_card(_json_bytes(dropped_all))
        self.assertEqual(
            norm_all.warnings,
            (
                "Unsupported V3 fields dropped: "
                "group_only_greetings, creator_notes_multilingual, assets, source.",
            ),
        )
        self.assertLessEqual(len(norm_all.warnings[0]), MAX_WARNING_LENGTH)
        for field in ("group_only_greetings", "creator_notes_multilingual", "assets", "source"):
            self.assertNotIn(field, norm_all.definition)

        # Each dropped V3 field warns individually when populated.
        single_cases = [
            ("group_only_greetings", ["Group greeting"]),
            ("creator_notes_multilingual", {"fr": "Notes"}),
            ("assets", [{"type": "icon", "uri": "ccdefault:", "name": "main", "ext": "png"}]),
            ("source", ["https://example.invalid/card"]),
        ]
        for field_name, field_value in single_cases:
            with self.subTest(dropped_field=field_name):
                norm_single = normalize_character_card(_json_bytes(_v3_card({field_name: field_value})))
                self.assertEqual(norm_single.warnings, (f"Unsupported V3 field dropped: {field_name}.",))

        # Empty or null defaults do not emit false dropped-field warnings.
        empty_v3 = _v3_card(
            {
                "group_only_greetings": [],
                "creator_notes_multilingual": {},
                "assets": [],
                "source": [],
            }
        )
        self.assertEqual(normalize_character_card(_json_bytes(empty_v3)).warnings, ())

        null_v3 = _v3_card(
            {
                "group_only_greetings": None,
                "creator_notes_multilingual": None,
                "assets": None,
                "source": None,
            }
        )
        self.assertEqual(normalize_character_card(_json_bytes(null_v3)).warnings, ())

    def test_name_and_text_field_caps(self) -> None:
        # 64 emoji code points accepted; 65 rejected.
        emoji_64 = "\U0001f680" * MAX_NAME_CODE_POINTS
        norm = normalize_character_card(_json_bytes(_v1_card(name=emoji_64)))
        self.assertEqual(norm.name, emoji_64)

        for bad_name in (
            "",
            "   ",
            "Line1\nLine2",
            "Line1\rLine2",
            "Line1\u2028Line2",
            "a" * 65,
            "Bad\x00Name",
            "Alice\u202eBob",
            "Alice\u200bBob",
            "Alice\u200dBob",
            "\ufeffAlice",
            "\u2066Alice\u2069",
            "Ali\u00adce",
        ):
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(CharacterCardValidationError) as cm:
                    normalize_character_card(_json_bytes(_v1_card(name=bad_name)))
                self.assertEqual(cm.exception.category, "invalid_name")

        # Exact 16 KiB text field accepted; 16 KiB + 1 rejected.
        exact_desc = "x" * MAX_TEXT_FIELD_BYTES
        norm_exact = normalize_character_card(_json_bytes(_v1_card(description=exact_desc)))
        self.assertEqual(len(norm_exact.definition["description"].encode("utf-8")), MAX_TEXT_FIELD_BYTES)

        with self.assertRaises(CharacterCardValidationError) as cm2:
            normalize_character_card(_json_bytes(_v1_card(description="x" * (MAX_TEXT_FIELD_BYTES + 1))))
        self.assertEqual(cm2.exception.category, "text_field_too_large")

        # Normalized JSON > 64 KiB rejected even when individual fields are <= 16 KiB.
        huge_card = _v2_card(
            {
                "description": "a" * MAX_TEXT_FIELD_BYTES,
                "personality": "b" * MAX_TEXT_FIELD_BYTES,
                "scenario": "c" * MAX_TEXT_FIELD_BYTES,
                "system_prompt": "d" * MAX_TEXT_FIELD_BYTES,
                "post_history_instructions": "e" * 4096,
            }
        )
        with self.assertRaises(CharacterCardValidationError) as cm3:
            normalize_character_card(_json_bytes(huge_card))
        self.assertEqual(cm3.exception.category, "normalized_json_too_large")

    def test_examples_normalization_unrecognized_and_block_cap(self) -> None:
        blocks = [
            "<START>\n{{user}}: Hello\ncontinued question\n{{char}}: Hi {{user}}!\nSecond line.",
            "<START>\nNarrator: An unrecognized narration block.",
        ]
        # Add 16 more recognized blocks to exceed the 16-block cap (18 total).
        for i in range(16):
            blocks.append(f"<START>\n{{{{user}}}}: Q{i}\n{{{{char}}}}: A{i}")
        mes_example = "\n".join(blocks)

        norm = normalize_character_card(_json_bytes(_v1_card(mes_example=mes_example)))
        self.assertEqual(len(norm.definition["examples"]), 15)
        self.assertEqual(
            norm.definition["examples"][0],
            [
                {"speaker": "user", "content": "Hello\ncontinued question"},
                {"speaker": "char", "content": "Hi {{user}}!\nSecond line."},
            ],
        )
        self.assertEqual(
            norm.definition["unrecognized_examples"],
            ["Narrator: An unrecognized narration block."],
        )
        self.assertTrue(any("first 16" in w for w in norm.warnings))
        self.assertTrue(any("Example block 1" in w for w in norm.warnings))

    def test_unsupported_macro_placeholders_preserved_and_warned(self) -> None:
        card = _v2_card(
            {
                "system_prompt": "Keep {{original}} and greet {{USER}} as {{Char}} ({{user}}/{{char}}).",
                "description": "Time is {{time}} for {{User}} and {{CHAR}}.",
                "mes_example": "<START>\n{{USER}}: Hello {{Char}}!\n{{Char}}: Welcome back, {{USER}}.",
            }
        )
        norm = normalize_character_card(_json_bytes(card))
        self.assertIn("{{original}}", norm.definition["system_prompt"])
        self.assertIn("{{time}}", norm.definition["description"])
        self.assertEqual(
            norm.definition["examples"],
            [
                [
                    {"speaker": "user", "content": "Hello {{Char}}!"},
                    {"speaker": "char", "content": "Welcome back, {{USER}}."},
                ]
            ],
        )
        self.assertEqual(norm.definition["unrecognized_examples"], [])
        self.assertEqual(
            norm.warnings,
            (
                "Unsupported placeholder {{time}} in description; preserved literally.",
                "Unsupported placeholder {{original}} in system_prompt; preserved literally.",
            ),
        )

    def test_stored_card_fields_remain_raw_unescaped_text(self) -> None:
        import aibot.core.character_cards as cc_mod

        self.assertFalse(hasattr(cc_mod, "render_escaped_card_summary"))
        self.assertFalse(hasattr(cc_mod, "render_escaped_card_detail"))

        xss_name = '<script>alert("n")</script> & \'q\''
        card_payload = _v2_card(
            {
                "name": xss_name,
                "description": '<img src=x onerror="1"> & desc',
                "personality": "<b>bold</b>",
                "scenario": "'single' & \"double\"",
                "system_prompt": "Keep {{<bad>}} <tag>",
                "post_history_instructions": "</textarea><script>",
                "first_mes": "<a>hi</a>",
                "alternate_greetings": ["<div>alt</div>"],
                "mes_example": "<START>\n{{user}}: <i>u</i>\n{{char}}: <b>c</b>\n<START>\n<unrec>raw</unrec>",
                "creator": "<creator>",
                "character_version": "<1.0>",
                "creator_notes": "<notes>",
                "tags": ["<tag>"],
                "character_book": {
                    "entries": [
                        {
                            "keys": ["<key>"],
                            "secondary_keys": ["<sec>"],
                            "content": "<lore>text</lore>",
                            "enabled": True,
                            "insertion_order": 10,
                        }
                    ]
                },
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            conn = connect(Path(tmpdir) / "escape.db")
            try:
                migrate(conn)
                res = import_character_card(conn, _json_bytes(card_payload))
                record = get_character_card(conn, res.card_id)
                assert record is not None
                # Stored DB values remain raw unescaped text for prompt assembly;
                # Jinja autoescaping handles HTML encoding in the panel.
                self.assertEqual(record.name, xss_name)
                self.assertEqual(record.definition["description"], '<img src=x onerror="1"> & desc')
                self.assertEqual(record.definition["lore_entries"][0]["content"], "<lore>text</lore>")
                self.assertTrue(any("<bad>" in w for w in record.definition["warnings"]))

                summary = list_character_cards(conn)[0]
                self.assertEqual(summary.name, xss_name)
            finally:
                conn.close()


class TestNormalizedLoreContract(unittest.TestCase):
    def test_pinned_normalizer_v1_lore_shape_and_defaults(self) -> None:
        fixture = _v3_card(
            {
                "name": "Pinned Lore Fixture",
                "character_book": {
                    "entries": [
                        # 0: Minimal defaults + explicit extensions.position 0 overriding after_char.
                        {
                            "keys": ["  Dr. Watson ", "C++"],
                            "content": "Uses literal punctuation keys.\r\nSecond line.",
                            "enabled": True,
                            "use_regex": True,
                            "position": "after_char",
                            "insertion_order": 100.0,
                            "extensions": {
                                "position": 0,
                                "exclude_recursion": True,
                                "prevent_recursion": True,
                                "depth": 4,
                                "role": 0,
                                "group": "",
                                "group_weight": 100,
                                "triggers": [],
                                "sticky": 0,
                                "cooldown": 0,
                                "delay": 0,
                                "delay_until_recursion": False,
                                "vectorized": False,
                                "ignoreBudget": False,
                                "match_persona_description": False,
                            },
                        },
                        # 1: Disabled probability roll below 100, selective=False with secondary_keys kept,
                        # logic 1 (NOT_ALL), whole-word, case-sensitive, scan_depth 0, constant True.
                        {
                            "keys": [],
                            "secondary_keys": ["lantern", "beacon"],
                            "content": "Constant observatory note.",
                            "enabled": True,
                            "constant": True,
                            "selective": False,
                            "position": "before_char",
                            "insertion_order": 50,
                            "extensions": {
                                "selectiveLogic": 1,
                                "case_sensitive": True,
                                "match_whole_words": True,
                                "scan_depth": 0,
                                "useProbability": False,
                                "probability": 35.0,
                                "position": 1,
                            },
                        },
                        # 2: Logic 2 (NOT_ANY), disabled entry preserved, spec position before_char.
                        {
                            "keys": ["eclipse"],
                            "secondary_keys": ["cloud"],
                            "content": "Disabled solar table.",
                            "enabled": False,
                            "selective": True,
                            "position": "before_char",
                            "insertion_order": 50,
                            "extensions": {
                                "selectiveLogic": 2,
                                "scan_depth": 8,
                                "useProbability": True,
                                "probability": 100,
                            },
                        },
                        # 3: Logic 3 (AND_ALL), omitted position defaults to after_char,
                        # fractional insertion_order preserved.
                        {
                            "keys": ["comet"],
                            "secondary_keys": ["tail"],
                            "content": "Comet catalog entry.",
                            "enabled": True,
                            "selective": True,
                            "insertion_order": 12.5,
                            "extensions": {
                                "selectiveLogic": 3,
                                "scan_depth": None,
                                "case_sensitive": None,
                                "match_whole_words": None,
                                "useProbability": None,
                                "probability": None,
                            },
                        },
                        # 4: Explicit logic 0 (AND_ANY) and spec position after_char.
                        {
                            "keys": ["astrolabe"],
                            "content": "Brass rings measure altitude.",
                            "enabled": True,
                            "position": "after_char",
                            "insertion_order": 10,
                            "extensions": {"selectiveLogic": 0},
                        },
                    ]
                },
            }
        )

        norm = normalize_character_card(_json_bytes(fixture))
        self.assertEqual(norm.normalizer_version, 1)
        self.assertEqual(
            norm.warnings,
            ("Lore entry 0: use_regex key treated as literal.",),
        )

        expected_lore = [
            {
                "keys": ["Dr. Watson", "C++"],
                "secondary_keys": [],
                "content": "Uses literal punctuation keys.\nSecond line.",
                "enabled": True,
                "constant": False,
                "selective": False,
                "selective_logic": "AND_ANY",
                "case_sensitive": False,
                "match_whole_words": False,
                "scan_depth": 2,
                "use_probability": True,
                "probability": 100,
                "position": "before_char",
                "insertion_order": 100,
            },
            {
                "keys": [],
                "secondary_keys": ["lantern", "beacon"],
                "content": "Constant observatory note.",
                "enabled": True,
                "constant": True,
                "selective": False,
                "selective_logic": "NOT_ALL",
                "case_sensitive": True,
                "match_whole_words": True,
                "scan_depth": 0,
                "use_probability": False,
                "probability": 35,
                "position": "after_char",
                "insertion_order": 50,
            },
            {
                "keys": ["eclipse"],
                "secondary_keys": ["cloud"],
                "content": "Disabled solar table.",
                "enabled": False,
                "constant": False,
                "selective": True,
                "selective_logic": "NOT_ANY",
                "case_sensitive": False,
                "match_whole_words": False,
                "scan_depth": 8,
                "use_probability": True,
                "probability": 100,
                "position": "before_char",
                "insertion_order": 50,
            },
            {
                "keys": ["comet"],
                "secondary_keys": ["tail"],
                "content": "Comet catalog entry.",
                "enabled": True,
                "constant": False,
                "selective": True,
                "selective_logic": "AND_ALL",
                "case_sensitive": False,
                "match_whole_words": False,
                "scan_depth": 2,
                "use_probability": True,
                "probability": 100,
                "position": "after_char",
                "insertion_order": 12.5,
            },
            {
                "keys": ["astrolabe"],
                "secondary_keys": [],
                "content": "Brass rings measure altitude.",
                "enabled": True,
                "constant": False,
                "selective": False,
                "selective_logic": "AND_ANY",
                "case_sensitive": False,
                "match_whole_words": False,
                "scan_depth": 2,
                "use_probability": True,
                "probability": 100,
                "position": "after_char",
                "insertion_order": 10,
            },
        ]
        self.assertEqual(norm.definition["lore_entries"], expected_lore)
        self.assertIs(type(norm.definition["lore_entries"][0]["insertion_order"]), int)
        self.assertIs(type(norm.definition["lore_entries"][1]["probability"]), int)

    def test_use_regex_literal_compatibility_warning_and_matching(self) -> None:
        card = _v3_card(
            {
                "character_book": {
                    "entries": [
                        # 0: use_regex=True with regex-like metacharacters is kept literally with warning.
                        {
                            "keys": ["colou?r", "cat|dog"],
                            "content": "Literal pattern keys.",
                            "enabled": True,
                            "use_regex": True,
                            "insertion_order": 20,
                        },
                        # 1: use_regex=True with metacharacter only in secondary_keys warns too.
                        {
                            "keys": ["plain"],
                            "secondary_keys": ["a\\b"],
                            "content": "Secondary backslash key.",
                            "enabled": True,
                            "selective": True,
                            "use_regex": True,
                            "insertion_order": 15,
                        },
                        # 2: use_regex=True with plain keys emits no warning.
                        {
                            "keys": ["observatory", "star chart"],
                            "secondary_keys": ["brass lens"],
                            "content": "Plain keys.",
                            "enabled": True,
                            "use_regex": True,
                            "insertion_order": 10,
                        },
                        # 3: use_regex=False with metacharacters emits no warning.
                        {
                            "keys": ["Dr. Watson", "C++", "colou?r", "cat|dog"],
                            "content": "Non-regex metacharacter keys.",
                            "enabled": True,
                            "use_regex": False,
                            "insertion_order": 5,
                        },
                        # 4: use_regex=True with slash-delimited regex still skips the whole entry.
                        {
                            "keys": ["colou?r", "/cat|dog/i"],
                            "content": "Skipped slash regex.",
                            "enabled": True,
                            "use_regex": True,
                            "insertion_order": 4,
                        },
                        # 5: use_regex=True with macro placeholder still skips the whole entry.
                        {
                            "keys": ["{{char}}"],
                            "content": "Skipped macro key.",
                            "enabled": True,
                            "use_regex": True,
                            "insertion_order": 3,
                        },
                    ]
                }
            }
        )
        norm = normalize_character_card(_json_bytes(card))

        lore = norm.definition["lore_entries"]
        self.assertEqual(len(lore), 4)
        self.assertEqual(lore[0]["keys"], ["colou?r", "cat|dog"])
        self.assertNotIn("use_regex", lore[0])
        self.assertEqual(lore[1]["secondary_keys"], ["a\\b"])
        self.assertEqual(lore[2]["keys"], ["observatory", "star chart"])
        self.assertEqual(lore[3]["keys"], ["Dr. Watson", "C++", "colou?r", "cat|dog"])

        # Literal matching check on normalized keys: "colou?r" and "cat|dog" match literally, not as regex.
        stored_keys = lore[0]["keys"]
        self.assertTrue(any(k.casefold() in "check colou?r literally".casefold() for k in stored_keys))
        self.assertFalse(any(k.casefold() in "check color literally".casefold() for k in stored_keys))
        self.assertTrue(any(k.casefold() in "exact cat|dog token".casefold() for k in stored_keys))
        self.assertFalse(any(k.casefold() in "only dog here".casefold() for k in stored_keys))

        self.assertEqual(
            norm.warnings,
            (
                "Lore entry 0: use_regex key treated as literal.",
                "Lore entry 1: use_regex key treated as literal.",
                "Lore entry 4 skipped: keys contains a regex-pattern key.",
                "Lore entry 5 skipped: keys contains a macro placeholder key.",
            ),
        )

        # Every regex metacharacter listed in the compatibility rule triggers the warning under use_regex=True.
        for meta in r"\.^$?*+[]{}|()":
            with self.subTest(meta=meta):
                meta_card = _v3_card(
                    {
                        "character_book": {
                            "entries": [
                                {
                                    "keys": [f"a{meta}b"],
                                    "content": "Meta key test.",
                                    "enabled": True,
                                    "use_regex": True,
                                    "insertion_order": 1,
                                }
                            ]
                        }
                    }
                )
                meta_norm = normalize_character_card(_json_bytes(meta_card))
                self.assertEqual(len(meta_norm.definition["lore_entries"]), 1)
                self.assertEqual(meta_norm.definition["lore_entries"][0]["keys"], [f"a{meta}b"])
                self.assertEqual(
                    meta_norm.warnings,
                    ("Lore entry 0: use_regex key treated as literal.",),
                )

    def test_all_lore_skip_rules_and_book_warnings(self) -> None:
        base_entry = lambda **kw: {
            "keys": ["star"],
            "content": "Valid text.",
            "enabled": True,
            "insertion_order": 10,
            **kw,
        }

        skipped_cases: list[tuple[object, str]] = [
            # 0: Active probability roll (default useProbability=True, probability=50)
            (base_entry(extensions={"probability": 50}), "probabilistic activation roll is not supported"),
            # 1: Explicit useProbability=True with probability=99.5
            (
                base_entry(extensions={"useProbability": True, "probability": 99.5}),
                "probabilistic activation roll is not supported",
            ),
            # 2: scan_depth > 8
            (base_entry(extensions={"scan_depth": 9}), "scan_depth must be an integer between 0 and 8"),
            # 3: negative scan_depth
            (base_entry(extensions={"scan_depth": -1}), "scan_depth must be an integer between 0 and 8"),
            # 4: after_char overridden by at-depth (4)
            (
                base_entry(position="after_char", extensions={"position": 4}),
                "unsupported or malformed extensions.position",
            ),
            # 5: after_char overridden by author's note (2)
            (
                base_entry(position="after_char", extensions={"position": 2}),
                "unsupported or malformed extensions.position",
            ),
            # 6..9: author's note (3), examples (5, 6), outlet (7)
            (
                base_entry(position="after_char", extensions={"position": 3}),
                "unsupported or malformed extensions.position",
            ),
            (
                base_entry(position="after_char", extensions={"position": 5}),
                "unsupported or malformed extensions.position",
            ),
            (
                base_entry(position="after_char", extensions={"position": 6}),
                "unsupported or malformed extensions.position",
            ),
            (
                base_entry(position="after_char", extensions={"position": 7}),
                "unsupported or malformed extensions.position",
            ),
            # 10: Regex key in primary keys
            (base_entry(keys=["good", "/comet/i"]), "keys contains a regex-pattern key"),
            # 11: Regex key in secondary_keys
            (base_entry(secondary_keys=["/^night$/gim"]), "secondary_keys contains a regex-pattern key"),
            # 12: Macro placeholder in primary keys
            (base_entry(keys=["{{char}}"]), "keys contains a macro placeholder key"),
            # 13: Macro placeholder in secondary_keys
            (base_entry(secondary_keys=["hello {{user}}"]), "secondary_keys contains a macro placeholder key"),
            # 14: Blank key
            (base_entry(keys=["valid", "   "]), "keys contains a blank key"),
            # 15: > 16 keys
            (base_entry(keys=[f"k{i}" for i in range(17)]), "keys exceeds 16 keys"),
            # 16: Key > 128 UTF-8 bytes
            (
                base_entry(keys=["k" * (MAX_LORE_KEY_BYTES + 1)]),
                "keys contains a key exceeding 128 UTF-8 bytes",
            ),
            # 17: Content > 8 KiB
            (
                base_entry(content="z" * (MAX_LORE_CONTENT_BYTES + 1)),
                f"content exceeds {MAX_LORE_CONTENT_BYTES} UTF-8 bytes",
            ),
            # 18: Leading @@ decorator
            (base_entry(content="@@depth 4\nInjected note"), "leading @@/@@@ decorators are not supported"),
            # 19: Leading @@@ decorator
            (
                base_entry(content="  \n@@@dont_activate\nFallback note"),
                "leading @@/@@@ decorators are not supported",
            ),
            # 20: Positive sticky
            (base_entry(extensions={"sticky": 2}), "unsupported sticky value"),
            # 21: Positive cooldown
            (base_entry(extensions={"cooldown": 1}), "unsupported cooldown value"),
            # 22: Positive delay
            (base_entry(extensions={"delay": 3}), "unsupported delay value"),
            # 23: Recursion-only rule
            (base_entry(extensions={"delay_until_recursion": True}), "unsupported delay_until_recursion"),
            # 24: ignoreBudget
            (base_entry(extensions={"ignoreBudget": True}), "unsupported ignore_budget"),
            # 25: ignore_budget
            (base_entry(extensions={"ignore_budget": True}), "unsupported ignore_budget"),
            # 26: vectorized
            (base_entry(extensions={"vectorized": True}), "unsupported vectorized"),
            # 27: nonempty group
            (base_entry(extensions={"group": "astronomy-group"}), "nonempty group restriction is not supported"),
            # 28: nonempty triggers
            (base_entry(extensions={"triggers": ["normal"]}), "nonempty triggers list is not supported"),
            # 29: scan-source flag
            (
                base_entry(extensions={"match_character_description": True}),
                "unsupported match_character_description",
            ),
            # 30: unknown selectiveLogic
            (base_entry(extensions={"selectiveLogic": 9}), "unsupported or malformed selectiveLogic"),
            # 31: missing enabled
            ({"keys": ["x"], "content": "No enabled", "insertion_order": 1}, "enabled must be a boolean"),
            # 32: missing insertion_order
            ({"keys": ["x"], "content": "No order", "enabled": True}, "missing required insertion_order"),
            # 33: non-object entry
            ("not-an-entry-object", "entry is not an object"),
            # 34: non-object extensions
            (base_entry(extensions=["bad"]), "extensions must be an object"),
            # 35: non-boolean use_regex
            (base_entry(use_regex="yes"), "use_regex must be a boolean"),
            # 36: blank content
            (base_entry(content="  \n\t "), "content is blank"),
            # 37: non-boolean case_sensitive
            (base_entry(extensions={"case_sensitive": "true"}), "case_sensitive must be a boolean"),
            # 38: group_override
            (base_entry(extensions={"group_override": True}), "unsupported group_override"),
            # 39: use_group_scoring
            (base_entry(extensions={"use_group_scoring": True}), "unsupported use_group_scoring"),
            # 40: nonempty characterFilter
            (
                base_entry(extensions={"characterFilter": {"names": ["Clockwork Archivist"]}}),
                "nonempty characterFilter is not supported",
            ),
            # 41: malformed timed effect
            (base_entry(extensions={"sticky": "bad"}), "malformed sticky"),
            # 42: top-level timed effect
            (base_entry(delay=2), "unsupported delay value"),
        ]
        # Append one valid entry whose content exceeds 960 bytes (should be ACCEPTED with runtime warning).
        large_but_valid = base_entry(content="L" * 1000)

        card = _v2_card(
            {
                "character_book": {
                    "scan_depth": 4,
                    "token_budget": 512,
                    "recursive_scanning": True,
                    "entries": [*(entry for entry, _ in skipped_cases), large_but_valid],
                }
            }
        )
        norm = normalize_character_card(_json_bytes(card))

        self.assertEqual(len(norm.definition["lore_entries"]), 1)
        self.assertEqual(norm.definition["lore_entries"][0]["content"], "L" * 1000)

        expected_warnings = (
            "Character book scan_depth is ignored; per-entry and bot policy apply.",
            "Character book token_budget is ignored; bot budget policy applies.",
            "Character book recursive_scanning is not supported and is ignored.",
            *(f"Lore entry {idx} skipped: {reason}." for idx, (_, reason) in enumerate(skipped_cases)),
            f"Lore entry {len(skipped_cases)} exceeds 960 bytes with framing and may be skipped during runtime activation.",
        )
        self.assertEqual(norm.warnings, expected_warnings)

    def test_lore_book_64_entry_inspection_cap_and_bounded_warnings(self) -> None:
        # 70 invalid entries -> only first 64 inspected, and warnings strictly bounded to MAX_WARNINGS.
        entries = [{"keys": ["/bad/i"], "content": "x", "enabled": True, "insertion_order": i} for i in range(70)]
        card = _v2_card({"character_book": {"entries": entries}})
        norm = normalize_character_card(_json_bytes(card))

        self.assertEqual(norm.definition["lore_entries"], [])
        self.assertLessEqual(len(norm.warnings), MAX_WARNINGS)
        self.assertTrue(all(len(w) <= MAX_WARNING_LENGTH for w in norm.warnings))
        self.assertTrue(any("first 64" in w for w in norm.warnings))
        self.assertTrue(any("omitted" in w for w in norm.warnings))


class TestCanonicalHashingAndCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "cards.db"
        self.conn = connect(self.db_path)
        migrate(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmpdir.cleanup()

    def test_canonical_hash_stability_across_json_png_specs_and_variants(self) -> None:
        base_book = {
            "entries": [
                {
                    "keys": ["alpha", "beta"],
                    "content": "Lore line 1\nLore line 2",
                    "enabled": True,
                    "insertion_order": 100,
                }
            ]
        }
        v2_json_obj = _v2_card({"character_book": base_book})
        # Equivalent V3 3.1 card with CRLF, integral float 100.0, reordered keys, extra ignored extensions,
        # and a V3 3.1 compatibility warning.
        v3_equivalent_obj = _v3_card(
            {
                "description": str(v2_json_obj["data"]["description"]).replace("\n", "\r\n"),
                "character_book": {
                    "entries": [
                        {
                            "insertion_order": 100.0,
                            "enabled": True,
                            "content": "Lore line 1\r\nLore line 2",
                            "keys": ["alpha", "beta"],
                            "extensions": {"probability": 100.0, "useProbability": True},
                        }
                    ]
                },
                "extensions": {"unused_ext": {"x": 1}},
            },
            spec_version="3.1",
        )

        norm_v2_json = normalize_character_card(_json_bytes(v2_json_obj))
        norm_v2_png = normalize_character_card(_build_png([_card_text_chunk("chara", v2_json_obj)]))
        norm_v3_json = normalize_character_card(_json_bytes(v3_equivalent_obj))
        norm_v3_png = normalize_character_card(
            _build_png([_card_text_chunk("chara", v2_json_obj), _card_text_chunk("ccv3", v3_equivalent_obj)])
        )

        # V3 3.1 has a warning while V2 has none, yet hashes must match because warnings are excluded.
        self.assertEqual(norm_v2_json.warnings, ())
        self.assertTrue(len(norm_v3_json.warnings) > 0)
        self.assertEqual(norm_v2_json.import_hash, norm_v2_png.import_hash)
        self.assertEqual(norm_v2_json.import_hash, norm_v3_json.import_hash)
        self.assertEqual(norm_v2_json.import_hash, norm_v3_png.import_hash)

        # Same-name variant gets a distinct hash and distinct ID.
        variant_obj = _v2_card({"description": "A different observatory description.", "character_book": base_book})
        norm_variant = normalize_character_card(_json_bytes(variant_obj))
        self.assertNotEqual(norm_variant.import_hash, norm_v2_json.import_hash)

        # Array order is preserved in hash (swapping keys produces a distinct hash).
        swapped_keys_obj = _v2_card(
            {
                "character_book": {
                    "entries": [
                        {
                            "keys": ["beta", "alpha"],
                            "content": "Lore line 1\nLore line 2",
                            "enabled": True,
                            "insertion_order": 100,
                        }
                    ]
                }
            }
        )
        norm_swapped = normalize_character_card(_json_bytes(swapped_keys_obj))
        self.assertNotEqual(norm_swapped.import_hash, norm_v2_json.import_hash)

        # Public normalize/import functions do not expose a normalizer_version override.
        with self.assertRaises(TypeError):
            normalize_character_card(_json_bytes(v2_json_obj), normalizer_version=2)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            import_character_card(self.conn, _json_bytes(v2_json_obj), normalizer_version=2)  # type: ignore[call-arg]

        # Normalizer version bump (simulated via test-only patch) yields a distinct hash and distinct card ID.
        r1 = import_character_card(self.conn, _json_bytes(v2_json_obj))
        r1_dup = import_character_card(self.conn, _build_png([_card_text_chunk("ccv3", v3_equivalent_obj)]))
        with mock.patch("aibot.core.character_cards.NORMALIZER_VERSION", 2):
            r2 = import_character_card(self.conn, _json_bytes(v2_json_obj))
        r_var = import_character_card(self.conn, _json_bytes(variant_obj))

        self.assertFalse(r1.duplicate)
        self.assertTrue(r1_dup.duplicate)
        self.assertEqual(r1_dup.card_id, r1.card_id)
        self.assertFalse(r2.duplicate)
        self.assertEqual(r2.normalizer_version, 2)
        self.assertNotEqual(r2.card_id, r1.card_id)
        self.assertNotEqual(r2.import_hash, r1.import_hash)
        self.assertFalse(r_var.duplicate)
        self.assertNotEqual(r_var.card_id, r1.card_id)

        # Verify compute_import_hash directly excludes warnings and validates normalizer_version.
        h_with = compute_import_hash(
            normalizer_version=1,
            name=norm_v3_json.name,
            definition=norm_v3_json.definition,
        )
        h_without = compute_import_hash(
            normalizer_version=1,
            name=norm_v2_json.name,
            definition={k: v for k, v in norm_v2_json.definition.items() if k != "warnings"},
        )
        self.assertEqual(h_with, h_without)
        for bad_ver in (0, -1, True, "1"):
            with self.subTest(bad_normalizer_version=bad_ver):
                with self.assertRaises(CharacterCardValidationError) as cm_ver:
                    compute_import_hash(
                        normalizer_version=bad_ver,  # type: ignore[arg-type]
                        name=norm_v2_json.name,
                        definition=norm_v2_json.definition,
                    )
                self.assertEqual(cm_ver.exception.category, "invalid_normalizer_version")

    def test_pinned_complete_fixture_json_sha256_and_allowlisted_keys(self) -> None:
        fixture = {
            "spec": "chara_card_v3",
            "spec_version": "3.1",
            "avatar": "ignored-top-level.png",
            "data": {
                "name": "Pinned Observatory",
                "description": "Keeps brass telescopes aligned.",
                "personality": "Calm and exact.",
                "scenario": "Quiet dome at midnight.",
                "first_mes": "Hello, {{USER}}.",
                "mes_example": "<START>\n{{USER}}: Status?\n{{Char}}: Clear skies.\n<START>\nUnrecognized note.",
                "system_prompt": "Stay concise as {{Char}}.",
                "post_history_instructions": "Reply in character.",
                "alternate_greetings": ["The shutter slides open."],
                "creator": "Observatory Guild",
                "character_version": "1.2",
                "creator_notes": "Pinned hash fixture.",
                "tags": [" astronomy ", "", "clockwork"],
                "nickname": "Obs",
                "character_book": {
                    "entries": [
                        {
                            "keys": ["lyra"],
                            "secondary_keys": ["harp"],
                            "content": "Lyra rises in the northeast.",
                            "enabled": True,
                            "constant": False,
                            "selective": True,
                            "position": "before_char",
                            "insertion_order": 10.0,
                            "extensions": {
                                "selectiveLogic": 3,
                                "case_sensitive": False,
                                "match_whole_words": True,
                                "scan_depth": 4,
                                "useProbability": True,
                                "probability": 100.0,
                            },
                        }
                    ]
                },
                "extensions": {"ignored_ext": True},
                "creation_date": 1700000000,
                "custom_extra": "must-not-appear",
            },
        }
        norm = normalize_character_card(_json_bytes(fixture))

        allowlisted_top_level_keys = {
            "creator_metadata",
            "description",
            "examples",
            "greetings",
            "lore_entries",
            "personality",
            "post_history_instructions",
            "scenario",
            "system_prompt",
            "unrecognized_examples",
            "warnings",
        }
        self.assertEqual(set(norm.definition.keys()), allowlisted_top_level_keys)
        self.assertEqual(set(json.loads(norm.definition_json).keys()), allowlisted_top_level_keys)

        expected_definition_json = (
            '{"creator_metadata":{"character_version":"1.2","creator":"Observatory Guild",'
            '"creator_notes":"Pinned hash fixture.","nickname":"Obs","tags":["astronomy","clockwork"]},'
            '"description":"Keeps brass telescopes aligned.",'
            '"examples":[[{"content":"Status?","speaker":"user"},{"content":"Clear skies.","speaker":"char"}]],'
            '"greetings":{"alternate_greetings":["The shutter slides open."],"first_mes":"Hello, {{USER}}."},'
            '"lore_entries":[{"case_sensitive":false,"constant":false,"content":"Lyra rises in the northeast.",'
            '"enabled":true,"insertion_order":10,"keys":["lyra"],"match_whole_words":true,'
            '"position":"before_char","probability":100,"scan_depth":4,"secondary_keys":["harp"],'
            '"selective":true,"selective_logic":"AND_ALL","use_probability":true}],'
            '"personality":"Calm and exact.",'
            '"post_history_instructions":"Reply in character.",'
            '"scenario":"Quiet dome at midnight.",'
            '"system_prompt":"Stay concise as {{Char}}.",'
            '"unrecognized_examples":["Unrecognized note."],'
            '"warnings":["Card uses chara_card_v3 spec_version 3.1; imported using the supported 3.0 subset.",'
            '"Example block 1 was not recognized and will not be assembled."]}'
        )
        expected_sha256_hex = "6a2fe116d6d3f7cb4b3bf6123b71723539d76afbf80ef4da36e32032992dd2c5"

        self.assertEqual(norm.definition_json, expected_definition_json)
        self.assertEqual(norm.import_hash, expected_sha256_hex)

        # Independently check the pinned hash against canonical hash input construction.
        defn_without_warnings = {
            k: v for k, v in json.loads(expected_definition_json).items() if k != "warnings"
        }
        expected_hash_input = json.dumps(
            {
                "definition": defn_without_warnings,
                "name": "Pinned Observatory",
                "normalizer_version": 1,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.assertEqual(
            hashlib.sha256(expected_hash_input.encode("utf-8")).hexdigest(),
            expected_sha256_hex,
        )

    def test_concurrent_duplicate_imports_resolve_atomically(self) -> None:
        payload = _json_bytes(_v2_card({"name": "Concurrent Card"}))
        workers = 6
        barrier = threading.Barrier(workers)

        def _worker() -> tuple[int, bool]:
            conn = connect(self.db_path)
            try:
                barrier.wait()
                res = import_character_card(conn, payload)
                return (res.card_id, res.duplicate)
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker) for _ in range(workers)]
            results = [f.result() for f in futures]

        card_ids = {cid for cid, _ in results}
        self.assertEqual(len(card_ids), 1)
        self.assertEqual(sum(1 for _, dup in results if not dup), 1)
        self.assertEqual(sum(1 for _, dup in results if dup), workers - 1)
        self.assertEqual(len(list_character_cards(self.conn)), 1)

    def test_catalog_crud_audit_revision_and_delete_conflict(self) -> None:
        rev_before = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()["revision"]
        t1 = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 7, 11, 0, 0, tzinfo=timezone.utc)

        res1 = import_character_card(
            self.conn,
            _json_bytes(_v1_card(name="Card One", description="Secret prompt body one")),
            actor="admin",
            now=t1,
        )
        res2 = import_character_card(
            self.conn,
            _json_bytes(_v2_card({"name": "Card Two", "description": "Secret prompt body two"})),
            actor="admin",
            now=t2,
        )

        # Listing orders newest first and shows assignment_count=0.
        listed = list_character_cards(self.conn)
        self.assertEqual([c.id for c in listed], [res2.card_id, res1.card_id])
        self.assertEqual(listed[0].assignment_count, 0)
        self.assertEqual(count_card_assignments(self.conn, res1.card_id), 0)

        # Fetch returns full parsed definition.
        fetched = get_character_card(self.conn, res1.card_id)
        assert fetched is not None
        self.assertEqual(fetched.name, "Card One")
        self.assertEqual(fetched.definition["description"], "Secret prompt body one")
        self.assertIsNone(get_character_card(self.conn, 999999))

        # Delete unassigned card succeeds.
        delete_character_card(self.conn, res2.card_id, actor="admin", now=t2)
        self.assertIsNone(get_character_card(self.conn, res2.card_id))

        # Deleting missing card raises CharacterCardNotFoundError.
        with self.assertRaises(CharacterCardNotFoundError):
            delete_character_card(self.conn, res2.card_id)

        # Unassigned imports and deletes leave chat_settings.revision unchanged.
        rev_after = self.conn.execute("SELECT revision FROM chat_settings WHERE id = 1").fetchone()["revision"]
        self.assertEqual(rev_after, rev_before)

        # Audit entries store metadata only, never card prompt text.
        audits = self.conn.execute(
            "SELECT action, change_json FROM audit_log WHERE action LIKE 'character.card.%'"
        ).fetchall()
        self.assertEqual(len(audits), 3)
        for row in audits:
            self.assertNotIn("Secret prompt body", row["change_json"])

        # Foreign-key referencing table triggers CharacterCardConflictError atomically.
        with transaction(self.conn):
            self.conn.execute(
                "CREATE TABLE test_card_refs ("
                "  id INTEGER PRIMARY KEY,"
                "  card_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE RESTRICT"
                ")"
            )
            self.conn.execute("INSERT INTO test_card_refs (card_id) VALUES (?)", (res1.card_id,))

        with self.assertRaises(CharacterCardConflictError) as cm_fk:
            delete_character_card(self.conn, res1.card_id)
        self.assertEqual(cm_fk.exception.category, "card_in_use")
        self.assertEqual(cm_fk.exception.assignment_count, 0)
        self.assertIn("currently referenced by channel assignments", str(cm_fk.exception))
        self.assertIsNotNone(get_character_card(self.conn, res1.card_id))
        self.assertEqual(count_card_assignments(self.conn, res1.card_id), 0)
        self.assertEqual(list_character_cards(self.conn)[0].assignment_count, 0)


class TestCharacterCardsMigration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_migration_from_empty_db_creates_table_constraints_and_checksum(self) -> None:
        conn = connect(self.tmp / "empty.db")
        try:
            applied = migrate(conn)
            self.assertEqual(applied, [1, 2, 3, 4, 5, 6, 7, 8, 9])
            self.assertEqual(current_version(conn), 9)

            cols = [
                (str(r["name"]), str(r["type"]), int(r["notnull"]), int(r["pk"]))
                for r in conn.execute("PRAGMA table_info(character_cards)").fetchall()
            ]
            self.assertEqual(
                cols,
                [
                    ("id", "INTEGER", 0, 1),
                    ("name", "TEXT", 1, 0),
                    ("source_spec", "TEXT", 1, 0),
                    ("normalizer_version", "INTEGER", 1, 0),
                    ("definition_json", "TEXT", 1, 0),
                    ("import_hash", "TEXT", 1, 0),
                    ("created_at", "TEXT", 1, 0),
                ],
            )

            # Verify CHECK (normalizer_version >= 1).
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(conn):
                    conn.execute(
                        "INSERT INTO character_cards "
                        "(name, source_spec, normalizer_version, definition_json, import_hash, created_at) "
                        "VALUES ('Bad', 'chara_card_v1', 0, '{}', 'h0', '2026-12-07T00:00:00+00:00')"
                    )

            # Verify recorded checksum matches 007_character_cards.sql bytes.
            with default_migrations_dir() as pkg_dir:
                expected_sha = hashlib.sha256((pkg_dir / "007_character_cards.sql").read_bytes()).hexdigest()
            mig_row = conn.execute(
                "SELECT name, checksum FROM schema_migrations WHERE version = 7"
            ).fetchone()
            assert mig_row is not None
            self.assertEqual(mig_row["name"], "007_character_cards.sql")
            self.assertEqual(mig_row["checksum"], expected_sha)
        finally:
            conn.close()

    def test_upgrade_from_version_6_preserves_data_and_records_checksum(self) -> None:
        mig_006_dir = self.tmp / "mig_006"
        mig_006_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
                "005_channels.sql",
                "006_chat_settings.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_006_dir / name)

        conn = connect(self.tmp / "upgrade_006.db")
        try:
            self.assertEqual(migrate(conn, mig_006_dir), [1, 2, 3, 4, 5, 6])
            self.assertEqual(current_version(conn), 6)

            with transaction(conn):
                conn.execute(
                    "UPDATE chat_settings SET fallback_reply = 'custom-fallback', revision = 3 WHERE id = 1"
                )

            self.assertEqual(migrate(conn), [7, 8, 9])
            self.assertEqual(current_version(conn), 9)

            settings_row = conn.execute(
                "SELECT fallback_reply, revision, default_character_id, context_tokens, context_messages "
                "FROM chat_settings WHERE id = 1"
            ).fetchone()
            assert settings_row is not None
            self.assertEqual(settings_row["fallback_reply"], "custom-fallback")
            self.assertEqual(settings_row["revision"], 3)
            self.assertIsNone(settings_row["default_character_id"])
            self.assertEqual(settings_row["context_tokens"], 4096)
            self.assertEqual(settings_row["context_messages"], 0)

            cs_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(chat_settings)").fetchall()}
            self.assertIn("default_character_id", cs_cols)
            self.assertIn("context_tokens", cs_cols)
            self.assertIn("context_messages", cs_cols)

            # New table is ready for imports and all 9 migration checksums are recorded.
            res = import_character_card(conn, _json_bytes(_v1_card(name="Post-Upgrade Card")))
            self.assertFalse(res.duplicate)
            checksum_count = conn.execute(
                "SELECT COUNT(*) FROM schema_migrations WHERE length(checksum) = 64"
            ).fetchone()[0]
            self.assertEqual(checksum_count, 9)
        finally:
            conn.close()

    def test_pr2_pinned_fixture_upgrades_and_activates_without_reimport(self) -> None:
        from aibot.core.chat_prompt import (
            AFTER_LORE_SECTION_HEADER,
            BEFORE_LORE_SECTION_HEADER,
            TranscriptRecord,
            assemble_prompt,
            resolve_profile,
        )
        from aibot.core.chat_provider import MAX_MESSAGE_BYTES
        from aibot.core.chat_settings import (
            ChatProfilesUpdate,
            capture_mention_snapshot,
            update_chat_profiles,
        )

        # Build the exact PR 2 schema (migrations 1..7 only).
        mig_007_dir = self.tmp / "mig_007"
        mig_007_dir.mkdir()
        with default_migrations_dir() as pkg_dir:
            for name in (
                "001_foundation.sql",
                "002_bot_status.sql",
                "003_panel.sql",
                "004_admin_credentials.sql",
                "005_channels.sql",
                "006_chat_settings.sql",
                "007_character_cards.sql",
            ):
                shutil.copy2(pkg_dir / name, mig_007_dir / name)

        # Exact PR 2 pinned lore fixture from test_pinned_normalizer_v1_lore_shape_and_defaults.
        pinned_fixture = _v3_card(
            {
                "name": "Pinned Lore Fixture",
                "character_book": {
                    "entries": [
                        {
                            "keys": ["  Dr. Watson ", "C++"],
                            "content": "Uses literal punctuation keys.\r\nSecond line.",
                            "enabled": True,
                            "use_regex": True,
                            "position": "after_char",
                            "insertion_order": 100.0,
                            "extensions": {
                                "position": 0,
                                "exclude_recursion": True,
                                "prevent_recursion": True,
                                "depth": 4,
                                "role": 0,
                                "group": "",
                                "group_weight": 100,
                                "triggers": [],
                                "sticky": 0,
                                "cooldown": 0,
                                "delay": 0,
                                "delay_until_recursion": False,
                                "vectorized": False,
                                "ignoreBudget": False,
                                "match_persona_description": False,
                            },
                        },
                        {
                            "keys": [],
                            "secondary_keys": ["lantern", "beacon"],
                            "content": "Constant observatory note.",
                            "enabled": True,
                            "constant": True,
                            "selective": False,
                            "position": "before_char",
                            "insertion_order": 50,
                            "extensions": {
                                "selectiveLogic": 1,
                                "case_sensitive": True,
                                "match_whole_words": True,
                                "scan_depth": 0,
                                "useProbability": False,
                                "probability": 35.0,
                                "position": 1,
                            },
                        },
                        {
                            "keys": ["eclipse"],
                            "secondary_keys": ["cloud"],
                            "content": "Disabled solar table.",
                            "enabled": False,
                            "selective": True,
                            "position": "before_char",
                            "insertion_order": 50,
                            "extensions": {
                                "selectiveLogic": 2,
                                "scan_depth": 8,
                                "useProbability": True,
                                "probability": 100,
                            },
                        },
                        {
                            "keys": ["comet"],
                            "secondary_keys": ["tail"],
                            "content": "Comet catalog entry.",
                            "enabled": True,
                            "selective": True,
                            "insertion_order": 12.5,
                            "extensions": {
                                "selectiveLogic": 3,
                                "scan_depth": None,
                                "case_sensitive": None,
                                "match_whole_words": None,
                                "useProbability": None,
                                "probability": None,
                            },
                        },
                        {
                            "keys": ["astrolabe"],
                            "content": "Brass rings measure altitude.",
                            "enabled": True,
                            "position": "after_char",
                            "insertion_order": 10,
                            "extensions": {"selectiveLogic": 0},
                        },
                    ]
                },
            }
        )

        conn = connect(self.tmp / "upgrade_007.db")
        try:
            self.assertEqual(migrate(conn, mig_007_dir), [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(current_version(conn), 7)

            imported = import_character_card(conn, _json_bytes(pinned_fixture), actor="test")
            self.assertFalse(imported.duplicate)
            self.assertEqual(imported.normalizer_version, 1)
            original_id = imported.card_id
            original_hash = imported.import_hash

            # Upgrade from PR 2 schema to latest schema (migrations 8 and 9).
            self.assertEqual(migrate(conn), [8, 9])
            self.assertEqual(current_version(conn), 9)

            with transaction(conn):
                conn.execute(
                    "INSERT INTO channel_allowlist (guild_id, channel_id, added_at, added_by) "
                    "VALUES ('7', '10', '2026-12-07T00:00:00+00:00', 'test')"
                )

            # Assign the already-stored card without re-importing.
            update_chat_profiles(
                conn,
                ChatProfilesUpdate(
                    expected_revision=0,
                    default_character_id=original_id,
                    context_tokens=4096,
                    context_messages=5,
                ),
                actor="test",
            )
            self.assertEqual(len(list_character_cards(conn)), 1)

            snapshot = capture_mention_snapshot(conn, guild_id=7, channel_id=10, parent_id=None)
            assert snapshot is not None and snapshot.card is not None
            self.assertEqual(snapshot.card.id, original_id)
            self.assertEqual(snapshot.card.import_hash, original_hash)
            self.assertEqual(snapshot.card.normalizer_version, 1)

            profile = resolve_profile(snapshot.settings, snapshot.override, snapshot.card)
            self.assertFalse(profile.is_builtin)

            # Trigger entry 0 (Dr. Watson, before_char), entry 1 (constant, after_char order 50),
            # entry 3 (comet + tail AND_ALL across current+ambient, after_char order 12.5),
            # entry 4 (astrolabe, after_char order 10); entry 2 (eclipse) is disabled -> omitted.
            assembled = assemble_prompt(
                profile=profile,
                user_text="Ask Dr. Watson about the comet and astrolabe during the eclipse.",
                author_name="Alice",
                context_tokens=snapshot.settings.context_tokens,
                context_messages=snapshot.settings.context_messages,
                history_records=(
                    TranscriptRecord(source="member", speaker="Bob", text="Its tail was bright."),
                ),
            )
            self.assertEqual([m.role for m in assembled.messages], ["system", "user"])
            sys_text = assembled.messages[0].content
            self.assertIn(
                f"{BEFORE_LORE_SECTION_HEADER}\nUses literal punctuation keys.\nSecond line.",
                sys_text,
            )
            self.assertIn(
                f"{AFTER_LORE_SECTION_HEADER}\n"
                "Brass rings measure altitude.\n\n"
                "Comet catalog entry.\n\n"
                "Constant observatory note.",
                sys_text,
            )
            self.assertNotIn("Disabled solar table.", sys_text)
            self.assertEqual(assembled.admitted_lore, 4)
            self.assertLessEqual(assembled.total_bytes, MAX_MESSAGE_BYTES)
            self.assertLessEqual(assembled.estimated_tokens, 4096 - 1024)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
