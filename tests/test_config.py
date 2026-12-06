"""Tests for aibot.core.config."""

from __future__ import annotations

from pathlib import Path
import unittest

from aibot.core.config import Config, ConfigError, Secret, load_config


class TestConfig(unittest.TestCase):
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
        self.assertIsNone(cfg.admin_password_hash)
        self.assertIsNone(cfg.session_secret)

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
                "AIBOT_ADMIN_PASSWORD_HASH": " scrypt$abc ",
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
        self.assertIsInstance(cfg.admin_password_hash, Secret)
        assert cfg.admin_password_hash is not None
        self.assertEqual(cfg.admin_password_hash.reveal(), "scrypt$abc")
        self.assertEqual(cfg.admin_password_hash, Secret("scrypt$abc"))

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

    def test_require_panel_missing_fields_and_ignores_discord_token(self) -> None:
        with self.assertRaises(ConfigError) as ctx_hash:
            load_config({"AIBOT_SESSION_SECRET": "sess-secret"}, require_panel=True)
        self.assertIn("AIBOT_ADMIN_PASSWORD_HASH", str(ctx_hash.exception))

        with self.assertRaises(ConfigError) as ctx_secret:
            load_config({"AIBOT_ADMIN_PASSWORD_HASH": "scrypt$x"}, require_panel=True)
        self.assertIn("AIBOT_SESSION_SECRET", str(ctx_secret.exception))

        with self.assertRaises(ConfigError) as ctx_both:
            load_config({}, require_panel=True)
        self.assertIn("AIBOT_ADMIN_PASSWORD_HASH", str(ctx_both.exception))
        self.assertIn("AIBOT_SESSION_SECRET", str(ctx_both.exception))

        cfg = load_config(
            {
                "AIBOT_ADMIN_PASSWORD_HASH": "scrypt$hash",
                "AIBOT_SESSION_SECRET": "sess-secret-value",
                "DISCORD_TOKEN": "should-never-be-read",
            },
            require_panel=True,
        )
        self.assertEqual(cfg.admin_password_hash, Secret("scrypt$hash"))
        self.assertEqual(cfg.session_secret, Secret("sess-secret-value"))
        self.assertIsNone(cfg.discord_token)
        self.assertNotIn("sess-secret-value", repr(cfg))

    def test_token_never_in_repr(self) -> None:
        secret = "super-secret-discord-token-999"
        pw_hash = "scrypt$secret-hash-value"
        cfg = load_config(
            {
                "DISCORD_TOKEN": secret,
                "AIBOT_ADMIN_PASSWORD_HASH": pw_hash,
            }
        )
        rendered = repr(cfg)
        self.assertNotIn(secret, rendered)
        self.assertNotIn(pw_hash, rendered)
        assert cfg.discord_token is not None
        assert cfg.admin_password_hash is not None
        self.assertNotIn(secret, repr(cfg.discord_token))
        self.assertNotIn(secret, str(cfg.discord_token))
        self.assertNotIn(pw_hash, repr(cfg.admin_password_hash))
        self.assertNotIn(pw_hash, str(cfg.admin_password_hash))
        self.assertEqual(cfg.discord_token.reveal(), secret)
        self.assertEqual(cfg.admin_password_hash.reveal(), pw_hash)

    def test_secret_equality_supports_non_ascii(self) -> None:
        self.assertEqual(Secret("pässwörd-🔐"), Secret("pässwörd-🔐"))
        self.assertNotEqual(Secret("pässwörd-🔐"), Secret("pässwörd-🔑"))
        self.assertNotEqual(Secret("pässwörd-🔐"), "pässwörd-🔐")


if __name__ == "__main__":
    unittest.main()
