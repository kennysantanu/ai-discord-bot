"""CLI entrypoint for ``python -m aibot``."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from contextlib import closing
import getpass
import sqlite3
import sys
from typing import Any

from aibot.core.config import ConfigError, load_config
from aibot.core.db import connect
from aibot.core.logging import configure_logging, get_logger
from aibot.core.migrate import MigrationError, current_version, default_migrations_dir, migrate
from aibot.core.registry import MANIFESTS, RegistryError, list_features, seed_features, validate_registry

discord: Any = None


def _discord_error_classes() -> tuple[
    type[BaseException] | tuple[()],
    type[BaseException] | tuple[()],
]:
    mod = discord
    if mod is None:
        try:
            import discord as imported_discord
        except ModuleNotFoundError:  # pragma: no cover - host tests may run without discord.py
            imported_discord = None
        mod = imported_discord
    login_failure = getattr(mod, "LoginFailure", ())
    privileged_intents = getattr(mod, "PrivilegedIntentsRequired", ())
    return login_failure, privileged_intents


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aibot", description="aibot v2 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("migrate", help="Apply database migrations and seed features")

    run_parser = subparsers.add_parser("run", help="Run an aibot service")
    run_parser.add_argument("service", choices=("bot", "panel"), help="Service to run")

    commands_parser = subparsers.add_parser(
        "commands", help="Manage Discord application commands"
    )
    commands_subparsers = commands_parser.add_subparsers(
        dest="commands_action", required=True
    )
    clear_global_parser = commands_subparsers.add_parser(
        "clear-global",
        help="Clear all global Discord application commands (one-time v1->v2 cutover)",
    )
    clear_global_parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm clearing all global Discord application commands",
    )

    admin_parser = subparsers.add_parser("admin", help="Admin panel utilities")
    admin_subparsers = admin_parser.add_subparsers(dest="admin_action", required=True)
    hash_pw_parser = admin_subparsers.add_parser(
        "hash-password",
        help="Generate a scrypt password hash (scrypt:<n>:<r>:<p>:<salt_b64>:<hash_b64>) for AIBOT_ADMIN_PASSWORD_HASH",
    )
    hash_pw_parser.add_argument(
        "--stdin",
        action="store_true",
        dest="from_stdin",
        help="Read the password from standard input instead of an interactive TTY",
    )

    return parser


def _cmd_migrate() -> int:
    try:
        cfg = load_config()
        validate_registry(MANIFESTS)
        with closing(connect(cfg.db_path)) as conn:
            with default_migrations_dir() as migrations_dir:
                applied = migrate(conn, migrations_dir)
            seed_features(conn, MANIFESTS)
            feature_count = len(list_features(conn))
            version = current_version(conn)
    except UnicodeDecodeError as exc:
        err = MigrationError(f"migration file is not valid UTF-8: {exc}")
        print(f"error: {err}", file=sys.stderr)
        return 1
    except (ConfigError, MigrationError, RegistryError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"migrated={applied} features={feature_count} version={version}")
    return 0


def _cmd_run_bot() -> int:
    try:
        cfg = load_config(require_bot=True)
        configure_logging(cfg.log_level)
        validate_registry(MANIFESTS)
    except (ConfigError, RegistryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logger = get_logger("aibot.cli")
    login_failure_cls, privileged_intents_cls = _discord_error_classes()

    try:
        with closing(connect(cfg.db_path)) as conn:
            try:
                with default_migrations_dir() as migrations_dir:
                    applied = migrate(conn, migrations_dir)
                version = current_version(conn)
            except UnicodeDecodeError as exc:
                raise MigrationError(f"migration file is not valid UTF-8: {exc}") from exc

            logger.info(
                "migrated=%s version=%s",
                applied,
                version,
                extra={"migrated": applied, "version": version},
            )

            from aibot.bot.runner import run_bot

            return asyncio.run(run_bot(cfg, conn))
    except MigrationError as exc:
        logger.error(
            "bot startup failed: %s (%s)",
            exc,
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except login_failure_cls as exc:
        logger.error(
            "bot startup failed: improper token or rejected credentials (%s)",
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except privileged_intents_cls as exc:
        logger.error(
            "bot startup failed: privileged intents required (%s)",
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except Exception as exc:
        logger.error(
            "bot runtime failed: %s (%s)",
            exc,
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1


def _cmd_run_panel() -> int:
    try:
        cfg = load_config(require_panel=True)
        configure_logging(cfg.log_level)
        validate_registry(MANIFESTS)
    except (ConfigError, RegistryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logger = get_logger("aibot.cli")

    try:
        with closing(connect(cfg.db_path, busy_timeout_ms=1000, check_same_thread=False)) as conn:
            try:
                with default_migrations_dir() as migrations_dir:
                    applied = migrate(conn, migrations_dir)
                seed_features(conn, MANIFESTS)
                version = current_version(conn)
            except UnicodeDecodeError as exc:
                raise MigrationError(f"migration file is not valid UTF-8: {exc}") from exc

            logger.info(
                "migrated=%s version=%s",
                applied,
                version,
                extra={"migrated": applied, "version": version},
            )

            from aibot.panel.runner import run_panel

            return run_panel(cfg, conn)
    except MigrationError as exc:
        logger.error(
            "panel startup failed: %s (%s)",
            exc,
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except Exception as exc:
        logger.error(
            "panel runtime failed: %s (%s)",
            exc,
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1


def _cmd_admin_hash_password(*, from_stdin: bool) -> int:
    from aibot.panel.auth import hash_password

    if from_stdin:
        password = sys.stdin.read().rstrip("\r\n")
    else:
        if not sys.stdin.isatty():
            print(
                "error: stdin is not a TTY; re-run with --stdin to pipe a password",
                file=sys.stderr,
            )
            return 1
        try:
            password = getpass.getpass("Password: ")
        except (EOFError, KeyboardInterrupt):
            print("error: password input cancelled", file=sys.stderr)
            return 1

    if not password:
        print("error: password must not be empty", file=sys.stderr)
        return 1

    print(hash_password(password))
    return 0


def _cmd_commands_clear_global(*, yes: bool) -> int:
    if not yes:
        print(
            "refusing to clear global Discord commands without --yes: "
            "this command would log in with DISCORD_TOKEN, clear all global "
            "application commands (guild=None), and sync an empty global command tree. "
            "Re-run with --yes to proceed.",
            file=sys.stderr,
        )
        return 1

    try:
        cfg = load_config(require_bot=True)
        configure_logging(cfg.log_level)
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logger = get_logger("aibot.cli")
    login_failure_cls, privileged_intents_cls = _discord_error_classes()

    from aibot.bot.runner import clear_global_commands

    try:
        remaining = asyncio.run(clear_global_commands(cfg))
    except login_failure_cls as exc:
        logger.error(
            "clear-global failed: improper token or rejected credentials (%s)",
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except privileged_intents_cls as exc:
        logger.error(
            "clear-global failed: privileged intents required (%s)",
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1
    except Exception as exc:
        logger.error(
            "clear-global failed: %s (%s)",
            exc,
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        return 1

    logger.info(
        "cleared global application commands",
        extra={"remaining_commands": remaining},
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "migrate":
        return _cmd_migrate()

    if args.command == "run":
        if args.service == "bot":
            return _cmd_run_bot()
        if args.service == "panel":
            return _cmd_run_panel()
        parser.error(f"unknown service: {args.service}")
        return 2

    if args.command == "admin":
        if args.admin_action == "hash-password":
            return _cmd_admin_hash_password(from_stdin=bool(args.from_stdin))
        parser.error(f"unknown admin action: {args.admin_action}")
        return 2

    if args.command == "commands":
        if args.commands_action == "clear-global":
            return _cmd_commands_clear_global(yes=bool(args.yes))
        parser.error(f"unknown commands action: {args.commands_action}")
        return 2

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
