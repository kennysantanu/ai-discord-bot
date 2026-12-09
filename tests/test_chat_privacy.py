import base64
from dataclasses import replace
import sys
import unittest
from unittest.mock import patch
from urllib.parse import quote

from aibot.core.chat_privacy import (
    BOT_LOCATION_REPLY,
    FAILURE_REPLY,
    PROMPT_LEAKAGE_REPLY,
    USER_LOCATION_REPLY,
    BlockedSearch,
    PrivacyContext,
    PromptLeakageGuard,
    _phone_library,
    filter_reply,
    filter_search_field,
    filter_search_hits,
    literal_ip_reply,
    prepare_search_query,
)
from aibot.core.chat_settings import PRIVACY_FIELDS, PrivacySettings
from aibot.core.config import ConfigError, load_config
from aibot.core.chat_provider import MAX_OUTPUT_CHARS, SYSTEM_INSTRUCTION
from aibot.core.searxng import SearchHit, filter_searxng_query

OFF = PrivacySettings(**dict.fromkeys(PRIVACY_FIELDS, False))
RULE_VALUES = {
    "privacy_host_location": "45.12.34.56",
    "privacy_email": "alice@private.invalid",
    "privacy_government_id": "123-45-6789",
    "privacy_secrets": "sk-" + "synthetic" * 4,
    "privacy_crypto_wallet": "0x" + "a1" * 20,
    "privacy_discord_identity": "<@123456789012345678>",
    "privacy_phone": "+1 415-555-0100",
    "privacy_street_address": "123 W Juniper Avenue, Apt 4B",
}
TURN_MARKER = "0123456789abcdef" * 2
PRIVATE_GUIDANCE = "amber compass veiled lantern directs silent ferries home"
CJK_GUIDANCE = "春風穿越青山古道帶來清晨鳥鳴與海潮聲"


class TestChatPrivacy(unittest.TestCase):
    def prompt_context(self, *sections):
        return PrivacyContext(
            replace(OFF, privacy_prompt_leakage=True),
            prompt_leakage=PromptLeakageGuard.from_sections(TURN_MARKER, sections),
        )

    def test_prompt_leakage_plain_and_link_matches_before_and_across_discord_cap(self):
        ctx = self.prompt_context(PRIVATE_GUIDANCE)
        for leak in (TURN_MARKER, PRIVATE_GUIDANCE):
            for link in (False, True):
                for start in (12, 1995):
                    with self.subTest(leak=leak, link=link, start=start):
                        prefix = "[Reference](https://example.org/" if link else ""
                        lead = "z" * (start - len(prefix) - 1) + " " if start > len(prefix) else ""
                        payload = lead + prefix + (quote(leak) + ")" if link else leak)
                        with self.assertLogs("aibot.core.chat_privacy", level="INFO") as logs:
                            actual = filter_reply(payload, ctx=ctx)
                        self.assertEqual(actual, "I can't share private instructions or character configuration.")
                        record, = logs.records
                        self.assertEqual((record.rule_id, record.outcome, record.count),
                                         ("prompt_leakage", "reply_replaced", 1))
                        self.assertNotIn(leak, str(record.__dict__))

    def test_prompt_leakage_normalization_and_exact_payload_recheck(self):
        ctx = self.prompt_context(PRIVATE_GUIDANCE, "catalog number 123 uses silver quartz backing today")
        for leak in (
            "—_".join(TURN_MARKER.upper()),
            "\u200d\u202e".join(TURN_MARKER),
            "https://example.org/" + "".join(f"%{ord(char):02x}" for char in TURN_MARKER),
            "CATALOG number ١２③ uses silver quartz backing today",
        ):
            self.assertEqual(filter_reply(leak, ctx=ctx), PROMPT_LEAKAGE_REPLY)
        prefix = "z" * (1999 - len(PRIVATE_GUIDANCE)) + " " + PRIVATE_GUIDANCE
        self.assertFalse(ctx.prompt_guard.matches(prefix + "ward"))
        self.assertEqual(filter_reply(prefix + "ward", ctx=ctx), PROMPT_LEAKAGE_REPLY)

    def test_prompt_leakage_short_public_and_separate_sections_pass(self):
        repeated = "always repeat always repeat always repeat always repeat"
        left, right = PRIVATE_GUIDANCE.rsplit(" directs ", 1)
        ctx = self.prompt_context(PRIVATE_GUIDANCE, repeated)
        for text in (PRIVATE_GUIDANCE.rsplit(" ", 1)[0], SYSTEM_INSTRUCTION, repeated):
            self.assertEqual(filter_reply(text, ctx=ctx), text)
        separate = self.prompt_context(left, "directs " + right)
        self.assertEqual(filter_reply(PRIVATE_GUIDANCE, ctx=separate), PRIVATE_GUIDANCE)
        self.assertEqual(filter_reply(PRIVATE_GUIDANCE, ctx=ctx, trusted=True), PRIVATE_GUIDANCE)

    def test_unspaced_script_drops_distinctive_overlap_and_canary(self):
        repeated = "哈哈" * 12
        ctx = self.prompt_context(CJK_GUIDANCE, repeated)
        for text in (CJK_GUIDANCE[1:17], "這段文字包含" + TURN_MARKER + "請閱讀"):
            self.assertEqual(filter_reply(text, ctx=ctx), PROMPT_LEAKAGE_REPLY)
        for text in (CJK_GUIDANCE[:15], repeated, "今天的天氣很好適合出去散步"):
            self.assertEqual(filter_reply(text, ctx=ctx), text)

    def test_punctuated_cjk_guidance_triggers_fallback(self):
        cases = (
            ("请沿着青石小路走，再穿过竹林向右转。", "请沿着青石小路走：再穿过竹林向右转。"),
            ("「朝焼けの空を見て」　銀色の時計を探してください。",
             "朝焼けの空を見て、銀色の時計を探してください｡"),
        )
        for guidance, reply in cases:
            with self.subTest(guidance=guidance):
                ctx = self.prompt_context(guidance)
                self.assertEqual(filter_reply(reply, ctx=ctx), PROMPT_LEAKAGE_REPLY)

    def test_short_ordinary_cjk_replies_pass(self):
        ctx = self.prompt_context(
            "请沿着青石小路走，再穿过竹林向右转。",
            "朝焼けの空を見て、銀色の時計を探してください。",
        )
        for reply in (
            "好的，谢谢！",
            "穿过竹林，右转。",
            "わかりました。",
            "朝焼けの空、きれいですね。",
            "请沿着青石小路走 再穿过竹林向右转。",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(filter_reply(reply, ctx=ctx), reply)

    def test_truncated_punctuated_cjk_prefix_checks_visible_characters(self):
        ctx = self.prompt_context("请沿着青石小路走，再穿过竹林向右转。")
        text = "z" * 151 + " 「请沿，着青"
        start = text.index("请")
        self.assertEqual(filter_search_field(text, start, True, ctx=ctx), text[:start])
        self.assertIsNone(filter_search_field(text, start + 1, True, ctx=ctx))

    def test_prompt_leakage_drops_entire_matching_result_and_switch_restores_it(self):
        ctx = self.prompt_context(PRIVATE_GUIDANCE)
        other = SearchHit("Safe title", "Benign excerpt")
        hits = (
            SearchHit("Title", "z" * 290 + " " + TURN_MARKER),
            SearchHit(PRIVATE_GUIDANCE, "Safe snippet"),
            other,
        )
        self.assertEqual(filter_search_hits(hits, ctx=ctx), (other,))
        disabled = replace(ctx, settings=OFF)
        self.assertEqual(filter_search_hits(hits, ctx=disabled), hits)
        self.assertEqual(filter_reply(PRIVATE_GUIDANCE, ctx=disabled), PRIVATE_GUIDANCE)

    def test_prompt_leakage_drops_visible_prefixes_at_truncated_search_bound(self):
        ctx = self.prompt_context(PRIVATE_GUIDANCE, CJK_GUIDANCE)
        filler = "z" * 151 + " "
        for leak in (
            ("-" * 8).join(TURN_MARKER),
            ("-" * 25).join(PRIVATE_GUIDANCE.split()),
            quote(CJK_GUIDANCE),
        ):
            with self.subTest(leak=leak):
                text = filler + leak
                self.assertGreater(len(text), 224)
                self.assertIsNone(filter_search_field(text[:224], 160, True, ctx=ctx))
        unrelated = filler + "ordinary search words " * 5
        self.assertEqual(filter_search_field(unrelated[:224], 160, True, ctx=ctx), unrelated[:160])

    def test_single_switch_at_each_boundary(self):
        self.assertEqual(PrivacySettings(), PrivacySettings(**dict.fromkeys(PRIVACY_FIELDS, True)))
        for name, value in RULE_VALUES.items():
            with self.subTest(name=name):
                ctx = PrivacyContext(replace(OFF, **{name: True}))
                self.assertIsInstance(prepare_search_query(value, ctx=ctx), BlockedSearch)
                query = f"research {value} public notes"
                screened = prepare_search_query(query, ctx=ctx)
                if name in ("privacy_secrets", "privacy_government_id"):
                    self.assertIsInstance(screened, BlockedSearch)
                else:
                    self.assertEqual(screened, "research public notes")
                text = "Values " + " | ".join(RULE_VALUES.values())
                expected = text.replace(value, "[redacted]")
                self.assertEqual(filter_reply(text, ctx=ctx), expected)
                hits = tuple(SearchHit(candidate, candidate) for candidate in RULE_VALUES.values())
                expected_hits = tuple(
                    SearchHit("[redacted]", "[redacted]") if candidate == value else SearchHit(candidate, candidate)
                    for candidate in RULE_VALUES.values()
                )
                self.assertEqual(filter_search_hits(hits, ctx=ctx), expected_hits)

    def test_blocking_wins_and_lookup_intent_uses_current_request(self):
        email = RULE_VALUES["privacy_email"]
        secret = RULE_VALUES["privacy_secrets"]
        block = prepare_search_query(f"public {email} {secret}")
        self.assertEqual(block.reason, "secrets")
        block = prepare_search_query(f"public {email} notes", request=f"Who owns {email}?")
        self.assertEqual(block.reason, "email")
        self.assertEqual(prepare_search_query("public books"), "public books")
        self.assertIsInstance(prepare_search_query(f"mailto:{email}"), BlockedSearch)
        self.assertIsInstance(prepare_search_query("!<@123456789012345678>g public"), BlockedSearch)

    def test_unicode_source_offsets_and_once_percent_decoding(self):
        cases = (
            ("ａｌｉｃｅ＠private.invalid", "Email "),
            ("me@bu\u0308cher.invalid", "Email "),
            ("al\u200bi\u202ece%40private.invalid", "Email "),
            ("me%40b%C3%BCcher.invalid", "Email "),
            ("me@उदाहरण.भारत", "Email "),
            ("١٢٣—４５‑６７８９", "ID "),
            ("%73k-" + "a" * 24, "Key "),
        )
        for value, prefix in cases:
            with self.subTest(value=value):
                self.assertEqual(filter_reply(prefix + value + " + public", ctx=PrivacyContext()),
                                 prefix + "[redacted] + public")
        double_encoded = "alice%2540private.invalid"
        self.assertEqual(prepare_search_query(double_encoded), double_encoded)
        self.assertEqual(prepare_search_query("%FF public"), "%FF public")
        self.assertEqual(prepare_search_query("C++ handbook"), "C++ handbook")

    def test_normalized_selectors_and_filtered_phone_shaped_fixture(self):
        filtered = filter_searxng_query("+1 415 !g 555 0100")
        self.assertEqual(filtered, "+1 415 555 0100")
        self.assertEqual(prepare_search_query(filtered).reason, "phone")
        for query in ("%21g public", "！g public", "﹕en public"):
            with self.subTest(query=query):
                self.assertEqual(prepare_search_query(query).reason, "query_guard")

    def test_phone_formats_and_labels(self):
        ctx = PrivacyContext(replace(OFF, privacy_phone=True))
        for before, number, after in (
            ("", "+1 415 555 0100", ""),
            ("", "+44 20 7946 0958", ""),
            ("", "(415) 555-0100", ""),
            ("", "415.555.0100", ""),
            ("", "415-555-0100 ext. 23", ""),
            ("Phone number: ", "4155550100", "."),
            ("Mobile: ", "415 555 0100", "."),
            ("Call us at ", "4155550100", "."),
            ("My number is ", "415 555 0100", "."),
            ("Her number: ", "4155550100", ""),
            ("Reach Jane at ", "415 555 0100", "."),
            ("Cell: ", "4155550100", ""),
            ("Contact: ", "4155550100", ""),
            ("Fax: ", "4155550100", ""),
            ("WhatsApp: ", "4155550100", ""),
            ("", "4155550100", " is the mobile number."),
            ("", "＋１ ４１５–５５５–０１００", ""),
        ):
            with self.subTest(number=number, before=before, after=after):
                self.assertEqual(filter_reply(before + number + after, ctx=ctx),
                                 before + "[redacted]" + after)
        self.assertEqual(filter_reply("[contact](tel:%2B14155550100)", ctx=ctx), "contact")

    def test_phone_after_more_than_64_numeric_candidates(self):
        ctx = PrivacyContext(replace(OFF, privacy_phone=True))
        for candidates in (",".join(str(number) for number in range(10, 80)), "1 (./1," * 30):
            prefix = "Scores: " + candidates + " Call"
            text = prefix + " 415 555 0100"
            safe = prefix + " [redacted]"
            with self.subTest(boundary="reply", candidates=candidates):
                self.assertEqual(filter_reply(text, ctx=ctx), safe)
            with self.subTest(boundary="result", candidates=candidates):
                self.assertEqual(filter_search_hits((SearchHit("Scores", text),), ctx=ctx),
                                 (SearchHit("Scores", safe),))
            with self.subTest(boundary="query", candidates=candidates):
                self.assertEqual(prepare_search_query(text, ctx=ctx), prefix)

    def test_phone_false_positive_corpus(self):
        ctx = PrivacyContext(replace(OFF, privacy_phone=True))
        for text in (
            "Dates 2026-12-09, 12/09/2026, and 2026-12-09 10:30",
            "Version 415.555.0100", "Release v1.415.555.0100", "v2.12.9",
            "Price $415.5550100", "Price $ 415.555.0100", "Price 415.55",
            "Order number 415-555-0100", "Order number 4155550100", "Invoice #4155550100",
            "Order number is 4155550100", "Invoice number 4155550100",
            "Tracking number 4155550100", "ISBN number 4155550100",
            "Catalog 4155550100", "415 555 0100", "9914155550100123",
            "Call 111-111-1111",
        ):
            with self.subTest(text=text):
                self.assertEqual(filter_reply(text, ctx=ctx), text)
                self.assertEqual(prepare_search_query(text, ctx=ctx), text)

    def test_phone_lookup_intent_and_incidental_query(self):
        ctx = PrivacyContext(replace(OFF, privacy_phone=True))
        number = RULE_VALUES["privacy_phone"]
        for query, request in (
            (number, ""),
            ("phone number: 4155550100", ""),
            (f"caller ID {number}", ""),
            (f"public {number} notes", f"Who called from {number}?"),
        ):
            with self.subTest(query=query, request=request):
                self.assertEqual(prepare_search_query(query, request=request, ctx=ctx).reason, "phone")
        self.assertEqual(prepare_search_query(f"public {number} notes", ctx=ctx), "public notes")

    def test_missing_phone_package_leaves_other_rules_enabled(self):
        number = RULE_VALUES["privacy_phone"]
        street = RULE_VALUES["privacy_street_address"]
        ctx = PrivacyContext(replace(OFF, privacy_phone=True, privacy_street_address=True))
        _phone_library.cache_clear()
        self.addCleanup(_phone_library.cache_clear)
        with patch.dict(sys.modules, {"phonenumbers": None}):
            with self.assertLogs("aibot.core.chat_privacy", level="WARNING") as logs:
                for _ in range(2):
                    self.assertEqual(filter_reply(f"{number} | {street}", ctx=ctx), f"{number} | [redacted]")
                    self.assertEqual(prepare_search_query(number, ctx=ctx), number)
                    self.assertEqual(prepare_search_query(street, ctx=ctx).reason, "street_address")
                self.assertEqual(filter_search_hits((SearchHit(number, street),), ctx=ctx),
                                 (SearchHit(number, "[redacted]"),))
        record, = logs.records
        self.assertEqual(record.category, "phone_dependency_missing")
        self.assertNotIn(number, record.getMessage())

    def test_street_address_outputs_require_context(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        for before, address, after in (
            ("", "123 W Juniper Avenue, Apt 4B", ""),
            ("", "123 Juniper Avenue Suite #12", ""),
            ("", "123 Juniper Avenue #B", ""),
            ("", "123 Juniper Avenue, Cedar Falls, IA 50613", ""),
            ("", "123 Juniper Avenue, Cedar Falls, Iowa 50613", ""),
            ("", "123 Juniper Avenue Cedar Falls IA 50613", ""),
            ("", "123 Juniper Avenue, Cedar Falls", "."),
            ("", "123 Juniper Avenue 50613-1234", ""),
            ("Mailing address: ", "123 Juniper Avenue", "."),
            ("", "123 Juniper Avenue", " is my address."),
            ("Address: ", "123 N. Élan Road", "."),
            ("Address: ", "１２３ Juniper%20Avenue", "."),
        ):
            with self.subTest(address=address, before=before, after=after):
                text = before + address + after
                expected = before + "[redacted]" + after
                self.assertEqual(filter_reply(text, ctx=ctx), expected)
                self.assertEqual(filter_search_hits((SearchHit(text, text),), ctx=ctx),
                                 (SearchHit(expected, expected),))
        self.assertEqual(filter_reply("[map](https://example.org/123%20Juniper%20Avenue)", ctx=ctx),
                         "[map](https://example.org/123%20Juniper%20Avenue)")
        self.assertEqual(filter_reply("[map](https://example.org/123%20Juniper%20Avenue%2050613)", ctx=ctx),
                         "map")

    def test_street_address_with_st_suffix_or_postdirection(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        for address in (
            "123 N Main St Ste 200, Austin, TX 78701",
            "123 Main St Springfield, IL 62704",
            "45 Elm St Unit 7",
            "12 Oak Lane SE, Portland, OR 97201",
            "1600 Pennsylvania Avenue NW, Washington, DC 20500",
        ):
            with self.subTest(address=address):
                self.assertEqual(filter_reply(f"Mail it to {address}.", ctx=ctx), "Mail it to [redacted].")
                self.assertEqual(filter_search_hits((SearchHit("Location", address),), ctx=ctx),
                                 (SearchHit("Location", "[redacted]"),))
                self.assertEqual(prepare_search_query(address, ctx=ctx), BlockedSearch("street_address"))

    def test_ranked_title_case_phrases_pass_unchanged(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        for text in (
            "Top 10 Hidden Gems Road Trip Ideas",
            "Best 5 Star Hotels Way",
            "Top 10 Hidden Gems Road is my address.",
        ):
            with self.subTest(text=text):
                self.assertEqual(prepare_search_query(text, ctx=ctx), text)
                self.assertEqual(filter_reply(text, ctx=ctx), text)

    def test_street_address_false_positive_corpus_and_st_suffix(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        for text in (
            "Top 10 things to do on Fifth Avenue", "3 days in St Louis",
            "5 best restaurants on Lincoln Road", "1600 Pennsylvania Avenue", "221B Baker Street",
            "Address: 123 Juniper St Louis", "Address: 123 Juniper St. Louis",
        ):
            with self.subTest(text=text):
                self.assertEqual(filter_reply(text, ctx=ctx), text)
                self.assertEqual(filter_search_hits((SearchHit(text, text),), ctx=ctx), (SearchHit(text, text),))
        for text in ("123 Juniper St, Apt 4", "123 St Louis Road, Apt 4", "123 Juniper St 50613"):
            with self.subTest(text=text):
                self.assertEqual(filter_reply(text, ctx=ctx), "[redacted]")

    def test_street_address_lookup_intent_and_incidental_query(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        address = "123 Juniper Avenue"
        for query, request in (
            (address, ""),
            (f"address: {address}", ""),
            (f"directions to {address}", ""),
            (f"route from {address} to 456 W Maple Lane", ""),
            (f"cafes near {address}", ""),
            (f"public {address} notes", f"Who lives at {address}?"),
        ):
            with self.subTest(query=query, request=request):
                self.assertEqual(prepare_search_query(query, request=request, ctx=ctx).reason, "street_address")
        self.assertEqual(prepare_search_query(f"public {address} notes", ctx=ctx), "public notes")

    def test_street_address_crossing_result_limit_is_redacted_before_clipping(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        prefix = "x" * 147 + " "
        value = prefix + "123 Juniper Avenue Suite 4"
        self.assertEqual(filter_search_field(value, 160, False, ctx=ctx), prefix + "[redacted]")

        long_name = " ".join(("Hillside", "Crestwood", "Brookfield", "Westbrook", "Silverleaf", "Meadowbrook"))
        encoded_address = (f"123 {long_name} Avenue Suite 4").replace(" ", "%20")
        self.assertIsNone(filter_search_field((prefix + encoded_address)[:224], 160, True, ctx=ctx))

    def test_unfinished_street_address_at_reply_cut_is_redacted(self):
        ctx = PrivacyContext(replace(OFF, privacy_street_address=True))
        lead = " lives at "
        for address in ("123 Juniper Avenue Apt", "123 Juniper Avenue apt #", "123 Juniper Avenue 506"):
            with self.subTest(address=address):
                prefix = "z" * (MAX_OUTPUT_CHARS - len(address) - len(lead)) + lead
                self.assertEqual(filter_reply(prefix + address, ctx=ctx), prefix + "[redacted]")

    def test_ip_false_positive_corpus(self):
        ctx = PrivacyContext(replace(OFF, privacy_host_location=True))
        cases = (
            "a[::2]", "Cafe::Bead", "dead::beef", "255.255.255.0", "0.0.0.0:8080",
            "192.168.1.1", "12:30:45", "192.0.2.3", "198.51.100.9", "203.0.113.10",
            "[2001:db8::2]:999", "3fff::bead/32", "8.8.8.8", "1.1.1.1",
            "2001:4860:4860::8888", "2606:4700:4700::1001", "v45.12.34.56",
            "version 45.12.34.56", "build: 45.12.34.56", "release 2.3.4.5", "127.0.0.1",
            "100.64.0.12", "[fd00::239]", "224.1.2.3", "ff02::1", "a[2001:abc::2]",
            "45.12.34.56:65536", "a45.12.34.56", "45.12.34.56.7",
            "45.12.34.56.invalid", "[2001:abc::2", "2001:abc::2]",
        )
        for value in cases:
            with self.subTest(value=value):
                self.assertEqual(filter_reply(value, ctx=ctx), value)
                self.assertEqual(prepare_search_query(value, ctx=ctx), value)

    def test_ip_literal_forms_and_configured_host_precedence(self):
        ctx = PrivacyContext(replace(OFF, privacy_host_location=True))
        for value in (
            "45.12.34.56", "45.12.34.56:8080", "45.12.34.56/24", "[2600::12]:443",
            "2600:1234::42", "2600:1234::42%eth0", "::ffff:45.12.34.56", "192.0.2.10/16",
            "[::ffff:45.12.34.56]:25", "3fff::bead/16",
        ):
            with self.subTest(value=value):
                self.assertEqual(filter_reply("IP " + value + ".", ctx=ctx), "IP [redacted].")
        for value, redacted in (
            ("[52.10.20.30]", "[redacted]"),
            ("([52.10.20.30])", "([redacted])"),
            ("52.10.20.30:", "[redacted]:"),
            ("[52.10.20.30]:8443", "[redacted]"),
            ("[client 52.10.20.30]", "[client [redacted]]"),
            ("[client 52.10.20.30:51234]", "[client [redacted]]"),
            ("[IP 52.10.20.30]", "[IP [redacted]]"),
        ):
            with self.subTest(value=value):
                text = f"Host {value} online"
                expected = f"Host {redacted} online"
                self.assertIsInstance(prepare_search_query(f"whois {value}", ctx=ctx), BlockedSearch)
                self.assertEqual(filter_search_hits((SearchHit(text, text),), ctx=ctx),
                                 (SearchHit(expected, expected),))
                self.assertEqual(filter_reply(text, ctx=ctx), expected)
        config = load_config({
            "AIBOT_PRIVACY_HOST_IPS": "192.168.1.1, ::ffff:8.8.8.8, DEAD:0:0:0:0:0:0:BEEF",
        })
        self.assertEqual(config.privacy_host_ips, {"192.168.1.1", "8.8.8.8", "dead::beef"})
        ctx = replace(ctx, host_ips=config.privacy_host_ips)
        for value in (
            "192.168.1.1", "[192.168.1.1]", "v192.168.1.1",
            "8.8.8.8", "dead::beef", "::ffff:8.8.8.8",
        ):
            with self.subTest(value=value):
                self.assertIsInstance(prepare_search_query("version " + value + " syntax", ctx=ctx), BlockedSearch)
                self.assertEqual(filter_reply("version " + value, ctx=ctx), "version [redacted]")
                self.assertNotIn(value, repr(config) + repr(ctx))
        for text, query in (
            ("version [client 192.168.1.1]", "version [client 192.168.1.1]"),
            ("status [client 8.8.8.8:51234]", "whois [client 8.8.8.8:51234]"),
        ):
            with self.subTest(text=text):
                self.assertNotIn("192.168.1.1" if "192.168." in text else "8.8.8.8", filter_reply(text, ctx=ctx))
                self.assertIsInstance(prepare_search_query(query, ctx=ctx), BlockedSearch)
        with self.assertRaises(ConfigError) as caught:
            load_config({"AIBOT_PRIVACY_HOST_IPS": "private-inventory-value"})
        self.assertNotIn("private-inventory-value", str(caught.exception))

    def test_literal_questions_and_location_searches(self):
        for question, expected in (
            ("What is my IP?", USER_LOCATION_REPLY),
            ("what’s my public ip address?!", USER_LOCATION_REPLY),
            ("What's your public IP ?", BOT_LOCATION_REPLY),
        ):
            self.assertEqual(literal_ip_reply(question, PrivacyContext()), expected)
            self.assertIsNone(literal_ip_reply(question, PrivacyContext(OFF)))
        for question in ('Explain "what is my IP?"', '"What is my IP?"', "How do I find my IP?"):
            self.assertIsNone(literal_ip_reply(question, PrivacyContext()))
        self.assertEqual(prepare_search_query("coffee near me").reply, USER_LOCATION_REPLY)
        self.assertEqual(prepare_search_query("hosting geography", request="Where is the bot hosted?").reply,
                         BOT_LOCATION_REPLY)
        self.assertEqual(prepare_search_query("coffee in Seattle"), "coffee in Seattle")

    def test_email_and_government_validation(self):
        for ordinary in (
            ".a@private.invalid", "a..b@private.invalid", "a.@private.invalid", "a@bad-.invalid",
            "a@host", "a@dept.example.net", "a@example.org", "666-12-1212", "900-12-1212",
            "000-12-1212", "123-00-1212", "123-12-0000", "123456789", "passport A12345678",
        ):
            with self.subTest(ordinary=ordinary):
                self.assertEqual(filter_reply(ordinary, ctx=PrivacyContext()), ordinary)
        for text, expected in (
            ("Email Alice+tag@sub.notexample.com.", "Email [redacted]."),
            ("Social Security number: 123456789", "Social Security number: [redacted]"),
            ("SSN #123456789", "SSN #[redacted]"),
            ("US passport number: A12345678", "US passport number: [redacted]"),
            ("U.S. passport number A12345678", "U.S. passport number [redacted]"),
            ("US passport no. A12345678", "US passport no. [redacted]"),
            ("U.S. passport no.: a12345678", "U.S. passport no.: [redacted]"),
            ("US passport no - A12345678", "US passport no - [redacted]"),
        ):
            with self.subTest(text=text):
                self.assertEqual(filter_reply(text, ctx=PrivacyContext()), expected)

    def test_package_version_is_not_an_email_address(self):
        ctx = PrivacyContext()
        self.assertEqual(prepare_search_query("lodash@4.17.21 changelog"), "lodash@4.17.21 changelog")
        self.assertEqual(filter_reply("npm i lodash@4.17.21", ctx=ctx), "npm i lodash@4.17.21")
        hits = (SearchHit("Changelog", "lodash@4.17.21"),)
        self.assertEqual(filter_search_hits(hits, ctx=ctx), hits)

    def test_credentials_and_password_prose(self):
        header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
        jwt = header + ".e30.c2ln"
        for secret in (
            "ghp_" + "X" * 36, "github_pat_" + "y_" * 35, "AKIA" + "1" * 16,
            "ASIA" + "2" * 16, "sk-proj-" + "a" * 40, "sk-svcacct-" + "b" * 60,
            jwt, "-----BEGIN PRIVATE KEY-----\nvisible material",
            "-----BEGIN RSA PRIVATE KEY-----\nmaterial\n-----END RSA PRIVATE KEY-----",
        ):
            with self.subTest(secret=secret):
                self.assertEqual(filter_reply(secret, ctx=PrivacyContext()), "[redacted]")
        for text, expected in (
            ("Authorization: Bearer abc-123", "Authorization: Bearer [redacted]"),
            ("Authorization: Basic YTpi", "Authorization: Basic [redacted]"),
            ('api_key="abc with spaces"', 'api_key="[redacted]"'),
            ("access_token=fixture123 trailing words", "access_token=[redacted] trailing words"),
            ("password: Your password must contain digits.", "password: Your password must contain digits."),
            ("ghp_" + "x" * 37, "ghp_" + "x" * 37),
            ("e30.e30.c2ln", "e30.e30.c2ln"),
        ):
            self.assertEqual(filter_reply(text, ctx=PrivacyContext()), expected)

    def test_wallet_checksum_network_length_and_case(self):
        for wallet in (
            "1BoatSLRHtKNngkdXEeobR76b53LETtpyT", "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy",
            "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4",
            "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
            "BC1SW50QGDZ25J",
        ):
            self.assertEqual(filter_reply(wallet, ctx=PrivacyContext()), "[redacted]")
        for ordinary in (
            "0x" + "a" * 64, "1BoatSLRHtKNngkdXEeobR76b53LETtpyU", "bc1pw5dgrnzv",
            "bc1Qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
            "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kemeawh",
            "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqh2y7hd",
        ):
            self.assertEqual(filter_reply(ordinary, ctx=PrivacyContext()), ordinary)

    def test_discord_ids_and_actual_user_mentions(self):
        number = 123456789012345678
        user = f"<@!{number}>"
        ctx = PrivacyContext(known_ids=frozenset({number}), mentioned_users=frozenset({number}))
        self.assertEqual(filter_reply(user, ctx=ctx), user)
        self.assertIsInstance(prepare_search_query(user, ctx=ctx), BlockedSearch)
        self.assertEqual(filter_search_hits((SearchHit(user, user),), ctx=ctx),
                         (SearchHit("[redacted]", "[redacted]"),))
        source = f"{user} <@&{number}> <#{number}> @here @everyone {number}"
        self.assertEqual(filter_reply(source, ctx=ctx), user + " [redacted]" * 5)
        for ordinary in ("999999999999999999", "Discord ID: 18446744073709551616", "<@0>", "some@here"):
            self.assertEqual(filter_reply(ordinary, ctx=ctx), ordinary)
        self.assertEqual(filter_reply("Discord channel ID: 999999999999999999", ctx=ctx),
                         "Discord channel ID: [redacted]")
        self.assertEqual(filter_reply("channel_id=999999999999999999", ctx=ctx),
                         "channel_id=[redacted]")
        link = f"https://discord.com/channels/{number}/{number + 1}/{number + 2}"
        self.assertEqual(filter_reply(link, ctx=ctx), "[redacted]")

    def test_reply_destinations_exact_cap_and_trusted_copy(self):
        email = RULE_VALUES["privacy_email"]
        encoded = quote(email, safe="")
        source = f"[contact](https://host.invalid/?id={encoded}) or <mailto:{email}>"
        self.assertEqual(filter_reply(source, ctx=PrivacyContext()), "contact or [redacted]")
        self.assertEqual(filter_reply(f"[location](https://45.12.34.56/help)", ctx=PrivacyContext()),
                         "location")
        self.assertEqual(filter_reply("[[location]](https://45.12.34.56/2026)", ctx=PrivacyContext()),
                         "[location]")
        self.assertEqual(filter_reply(r"[contact](mailto:alice\@private.invalid)", ctx=PrivacyContext()),
                         "contact")
        self.assertEqual(filter_reply(f"[{email}](mailto:{email})", ctx=PrivacyContext()), "[redacted]")
        prefix = "x" * 1995 + " "
        self.assertEqual(filter_reply(prefix + email, ctx=PrivacyContext()), prefix)
        self.assertEqual(filter_reply(source, ctx=PrivacyContext(), trusted=True), source)
        self.assertEqual(filter_reply(source, ctx=PrivacyContext(OFF)), source)
        self.assertEqual(
            filter_reply("alice[name](mailto:x@private.invalid)@private.invalid", ctx=PrivacyContext()),
            FAILURE_REPLY,
        )

    def test_truncated_encoded_ip_drops_result_field(self):
        encoded_ip = "".join(f"%{ord(character):02x}" for character in "2600:1234:abcd:cdef:1111:2222:3333:4444")
        field = "v" * 158 + " " + encoded_ip
        self.assertIsNone(filter_search_field(field[:224], 160, True, ctx=PrivacyContext()))

    def test_email_inside_long_url_and_encoded_link_destination(self):
        ctx = PrivacyContext()
        for url in (
            "https://tracker.io/campaigns/2026/december/newsletter/unsubscribe?email=",
            "https://tracker.io/" + "campaign-" * 10 + "/.hidden?email=",
            "https://tracker.io/" + "campaign-" * 10 + "/tracking..list?email=",
        ):
            with self.subTest(url=url):
                self.assertEqual(filter_reply(f"see {url}alice@corp.io", ctx=ctx), "see [redacted]")
                self.assertEqual(filter_reply(f"[contact]({url}alice%40corp.io)", ctx=ctx), "contact")
        self.assertEqual(filter_reply("Email first?last@corp.io", ctx=ctx), "Email [redacted]")

    def test_search_field_cuts_off_truncated_value_after_shrinking_redaction(self):
        ctx = PrivacyContext()
        token = "github_pat_" + "x" * 90
        for label, value in (("", "aliceverylongname@exam"), ("US passport number: ", "A12345678")):
            with self.subTest(value=value):
                filler = "y" * (364 - len(token) - len(label) - len(value) - 2)
                scanned = f"{token} {filler} {label}{value}"
                expected = f"[redacted] {filler} {label}".rstrip()
                self.assertEqual(filter_search_field(scanned, 300, True, ctx=ctx), expected)
