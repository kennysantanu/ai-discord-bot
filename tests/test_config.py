"""Tests for aibot.core.config."""

from __future__ import annotations

from pathlib import Path
import unittest

from aibot.core.config import Config, ConfigError, Secret, load_config


class TestConfig(unittest.TestCase):
    def test_chat_config_optional_secret_and_exact_local_policy(self):
        cfg = load_config({"AIBOT_CHAT_KEY_FILE": "/does-not-exist/fixture.key"})
        self.assertEqual(cfg.chat_key_file, Path("/does-not-exist/fixture.key"))
        self.assertFalse(cfg.chat_key_file_is_default)
        self.assertIsNone(cfg.chat_local_origin)
        local = load_config({"AIBOT_CHAT_LOCAL_ORIGIN": "HTTP://LMSTUDIO.TEST:80/",
                             "AIBOT_CHAT_LOCAL_IP": "127.0.0.1"})
        self.assertEqual(local.chat_local_origin, "http://lmstudio.test:80")
        self.assertEqual(local.chat_local_ip, "127.0.0.1")

    def test_chat_key_file_default_and_explicit_override(self) -> None:
        default_cfg = load_config({})
        self.assertEqual(default_cfg.chat_key_file, Path("data/chat.key"))
        self.assertTrue(default_cfg.chat_key_file_is_default)

        custom_db_cfg = load_config({"AIBOT_DB_PATH": "/var/lib/aibot/prod.db"})
        self.assertEqual(custom_db_cfg.chat_key_file, Path("/var/lib/aibot/chat.key"))
        self.assertTrue(custom_db_cfg.chat_key_file_is_default)

        blank_env_cfg = load_config(
            {"AIBOT_DB_PATH": "/var/lib/aibot/prod.db", "AIBOT_CHAT_KEY_FILE": "   "}
        )
        self.assertEqual(blank_env_cfg.chat_key_file, Path("/var/lib/aibot/chat.key"))
        self.assertTrue(blank_env_cfg.chat_key_file_is_default)

        explicit_same_path = load_config(
            {
                "AIBOT_DB_PATH": "/var/lib/aibot/prod.db",
                "AIBOT_CHAT_KEY_FILE": "/var/lib/aibot/chat.key",
            }
        )
        self.assertEqual(explicit_same_path.chat_key_file, Path("/var/lib/aibot/chat.key"))
        self.assertFalse(explicit_same_path.chat_key_file_is_default)

    def test_chat_local_policy_rejects_ambiguous_or_incomplete_configuration(self):
        for origin, ip in [
            ("http://lmstudio.test:1234", ""), ("", "127.0.0.1"),
            ("https://lmstudio.test", "127.0.0.1"), ("http://[broken", "127.0.0.1"),
            ("http://lmstudio.test:", "127.0.0.1"), ("http://127.1", "127.0.0.1"),
            ("http://2130706433", "127.0.0.1"), ("http://0x7f000001", "127.0.0.1"),
            ("http://user:pass@lmstudio.test", "127.0.0.1"),
            ("http://lmstudio.test/v1", "127.0.0.1"),
            ("http://lmstudio.test?x=1", "127.0.0.1"),
            ("http://127.0.0.1:1234", "127.0.0.2"),
            ("http://[::ffff:127.0.0.1]", "::ffff:127.0.0.1"),
        ]:
            with self.subTest(origin=origin):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_CHAT_LOCAL_ORIGIN": origin, "AIBOT_CHAT_LOCAL_IP": ip})

    def test_chat_local_origin_rejects_non_ascii_hosts_without_remapping(self):
        for host in ("straße.example", "ς.example", "a\u200db.example", "a\u200cb.example", "café.example", "K.example"):
            with self.subTest(host=host):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_CHAT_LOCAL_ORIGIN": f"http://{host}:1234",
                                 "AIBOT_CHAT_LOCAL_IP": "127.0.0.1"})
        cfg = load_config({"AIBOT_CHAT_LOCAL_ORIGIN": "HTTP://XN--STRAE-OQA.EXAMPLE:1234/",
                           "AIBOT_CHAT_LOCAL_IP": "127.0.0.1"})
        self.assertEqual(cfg.chat_local_origin, "http://xn--strae-oqa.example:1234")

    def test_defaults(self) -> None:
        cfg = load_config({})
        self.assertEqual(cfg.env, "dev")
        self.assertEqual(cfg.db_path, Path("data/aibot.db"))
        self.assertFalse(cfg.db_path.is_absolute())
        self.assertIsNone(cfg.guild_id)
        self.assertIsNone(cfg.discord_token)
        self.assertEqual(cfg.log_level, "INFO")
        self.assertEqual(cfg.panel_host, "127.0.0.1")
        self.assertEqual(cfg.panel_port, 8080)
        self.assertFalse(hasattr(cfg, "admin_password_hash"))
        self.assertIsNone(cfg.session_secret)
        self.assertEqual(cfg.chat_key_file, Path("data/chat.key"))
        self.assertTrue(cfg.chat_key_file_is_default)
        self.assertFalse(cfg.reaction_roles_member_intent)

    def test_reaction_roles_member_intent_env_parsing(self) -> None:
        self.assertTrue(
            load_config({"AIBOT_REACTION_ROLES_MEMBER_INTENT": "1"}).reaction_roles_member_intent
        )
        self.assertFalse(
            load_config({"AIBOT_REACTION_ROLES_MEMBER_INTENT": "0"}).reaction_roles_member_intent
        )
        self.assertFalse(
            load_config(
                {"AIBOT_REACTION_ROLES_MEMBER_INTENT": "1"},
                require_panel=True,
            ).reaction_roles_member_intent
        )
        with self.assertRaises(ConfigError):
            load_config({"AIBOT_REACTION_ROLES_MEMBER_INTENT": "maybe"})

    def test_env_parsing_and_whitespace_stripping(self) -> None:
        cfg = load_config(
            {
                "AIBOT_ENV": "  prod ",
                "AIBOT_DB_PATH": "  relative/custom.db  ",
                "AIBOT_GUILD_ID": " 123456789012345678 ",
                "DISCORD_TOKEN": "  secret-token-value  ",
                "AIBOT_LOG_LEVEL": " debug ",
                "AIBOT_PANEL_HOST": " 0.0.0.0 ",
                "AIBOT_PANEL_PORT": " 9090 ",
                "AIBOT_SESSION_SECRET": " sess-secret-123 ",
            }
        )
        self.assertEqual(cfg.env, "prod")
        self.assertEqual(cfg.db_path, Path("relative/custom.db"))
        self.assertFalse(cfg.db_path.is_absolute())
        self.assertEqual(cfg.guild_id, 123456789012345678)
        self.assertIsInstance(cfg.discord_token, Secret)
        assert cfg.discord_token is not None
        self.assertEqual(cfg.discord_token.reveal(), "secret-token-value")
        self.assertEqual(cfg.discord_token, Secret("secret-token-value"))
        self.assertEqual(cfg.log_level, "DEBUG")
        self.assertEqual(cfg.panel_host, "0.0.0.0")
        self.assertEqual(cfg.panel_port, 9090)
        self.assertIsInstance(cfg.session_secret, Secret)
        assert cfg.session_secret is not None
        self.assertEqual(cfg.session_secret.reveal(), "sess-secret-123")
        self.assertEqual(cfg.session_secret, Secret("sess-secret-123"))
        self.assertEqual(cfg.chat_key_file, Path("relative/chat.key"))
        self.assertTrue(cfg.chat_key_file_is_default)

    def test_invalid_env_rejected(self) -> None:
        for bad in ("staging", "", "   ", "DEV"):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_ENV": bad})

    def test_empty_db_path_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_DB_PATH": bad})

    def test_invalid_guild_id_rejected(self) -> None:
        for bad in ("abc", "12.34", "0", "-42"):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_GUILD_ID": bad})

    def test_invalid_panel_port_rejected(self) -> None:
        for bad in ("abc", "", "0", "-1", "65536", "99999"):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    load_config({"AIBOT_PANEL_PORT": bad})

    def test_require_bot_missing_fields(self) -> None:
        with self.assertRaises(ConfigError) as ctx_token:
            load_config({"AIBOT_GUILD_ID": "12345"}, require_bot=True)
        self.assertIn("DISCORD_TOKEN", str(ctx_token.exception))

        with self.assertRaises(ConfigError) as ctx_guild:
            load_config({"DISCORD_TOKEN": "tok-123"}, require_bot=True)
        self.assertIn("AIBOT_GUILD_ID", str(ctx_guild.exception))

        with self.assertRaises(ConfigError) as ctx_both:
            load_config({}, require_bot=True)
        self.assertIn("DISCORD_TOKEN", str(ctx_both.exception))
        self.assertIn("AIBOT_GUILD_ID", str(ctx_both.exception))

        cfg = load_config(
            {"DISCORD_TOKEN": "tok-123", "AIBOT_GUILD_ID": "12345"},
            require_bot=True,
        )
        self.assertIsInstance(cfg, Config)
        self.assertEqual(cfg.guild_id, 12345)

    def test_require_panel_needs_no_secrets_and_ignores_discord_token(self) -> None:
        cfg_empty = load_config({}, require_panel=True)
        self.assertIsNone(cfg_empty.session_secret)
        self.assertIsNone(cfg_empty.discord_token)

        cfg = load_config(
            {
                "AIBOT_SESSION_SECRET": "sess-secret-value",
                "DISCORD_TOKEN": "should-never-be-read",
            },
            require_panel=True,
        )
        self.assertEqual(cfg.session_secret, Secret("sess-secret-value"))
        self.assertIsNone(cfg.discord_token)
        self.assertNotIn("sess-secret-value", repr(cfg))

    def test_token_never_in_repr(self) -> None:
        secret = "super-secret-discord-token-999"
        session_secret = "super-secret-session-value-999"
        cfg = load_config(
            {
                "DISCORD_TOKEN": secret,
                "AIBOT_SESSION_SECRET": session_secret,
            }
        )
        rendered = repr(cfg)
        self.assertNotIn(secret, rendered)
        self.assertNotIn(session_secret, rendered)
        assert cfg.discord_token is not None
        assert cfg.session_secret is not None
        self.assertNotIn(secret, repr(cfg.discord_token))
        self.assertNotIn(secret, str(cfg.discord_token))
        self.assertNotIn(session_secret, repr(cfg.session_secret))
        self.assertNotIn(session_secret, str(cfg.session_secret))
        self.assertEqual(cfg.discord_token.reveal(), secret)
        self.assertEqual(cfg.session_secret.reveal(), session_secret)

    def test_secret_equality_supports_non_ascii(self) -> None:
        self.assertEqual(Secret("pässwörd-🔐"), Secret("pässwörd-🔐"))
        self.assertNotEqual(Secret("pässwörd-🔐"), Secret("pässwörd-🔑"))
        self.assertNotEqual(Secret("pässwörd-🔐"), "pässwörd-🔐")


if __name__ == "__main__":
    unittest.main()
