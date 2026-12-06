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
    set_pw_parser = admin_subparsers.add_parser(
        "set-password",
        help="Set or rotate the admin panel password in SQLite and revoke all sessions",
    )
    set_pw_parser.add_argument(
        "--stdin",
        action="store_true",
        dest="from_stdin",
        help="Read one password line from standard input instead of an interactive TTY",
    )
    reset_pw_parser = admin_subparsers.add_parser(
        "reset-password",
        help="Delete the stored admin password, revoke sessions, and return to setup mode",
    )
    reset_pw_parser.add_argument(
        "--force",
        action="store_true",
        help="Confirm resetting the admin password and revoking all sessions",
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


def _cmd_admin_set_password(*, from_stdin: bool) -> int:
    from aibot.panel.auth import (
        PasswordPolicyError,
        set_credential,
        validate_password_policy,
    )

    if from_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        if not sys.stdin.isatty():
            print(
                "error: stdin is not a TTY; re-run with --stdin to pipe a password",
                file=sys.stderr,
            )
            return 1
        try:
            password = getpass.getpass("New admin password: ")
            confirm = getpass.getpass("Confirm admin password: ")
        except (EOFError, KeyboardInterrupt):
            print("error: password input cancelled", file=sys.stderr)
            return 1
        if password != confirm:
            print("error: passwords do not match", file=sys.stderr)
            return 1

    try:
        validate_password_policy(password)
    except PasswordPolicyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        cfg = load_config()
        with closing(connect(cfg.db_path)) as conn:
            with default_migrations_dir() as migrations_dir:
                migrate(conn, migrations_dir)
            set_credential(conn, password, actor="cli", overwrite=True)
    except UnicodeDecodeError as exc:
        err = MigrationError(f"migration file is not valid UTF-8: {exc}")
        print(f"error: {err}", file=sys.stderr)
        return 1
    except (ConfigError, MigrationError, PasswordPolicyError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("Admin password updated; all sessions revoked.")
    return 0


def _cmd_admin_reset_password(*, force: bool) -> int:
    if not force:
        print(
            "refusing to reset admin password without --force: "
            "this command would delete the stored admin credential, revoke all active "
            "admin sessions, and return the panel to first-run setup mode. "
            "Re-run with --force to proceed.",
            file=sys.stderr,
        )
        return 1

    from aibot.panel.auth import delete_credential

    try:
        cfg = load_config()
        with closing(connect(cfg.db_path)) as conn:
            with default_migrations_dir() as migrations_dir:
                migrate(conn, migrations_dir)
            delete_credential(conn, actor="cli")
    except UnicodeDecodeError as exc:
        err = MigrationError(f"migration file is not valid UTF-8: {exc}")
        print(f"error: {err}", file=sys.stderr)
        return 1
    except (ConfigError, MigrationError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("Admin password reset; all sessions revoked. Panel is back in setup mode.")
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
        if args.admin_action == "set-password":
            return _cmd_admin_set_password(from_stdin=bool(args.from_stdin))
        if args.admin_action == "reset-password":
            return _cmd_admin_reset_password(force=bool(args.force))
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
