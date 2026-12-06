"""CLI entrypoint for ``python -m arky``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import closing
import sqlite3
import sys

from arky.core.config import ConfigError, load_config
from arky.core.db import connect
from arky.core.migrate import MigrationError, current_version, default_migrations_dir, migrate
from arky.core.registry import MANIFESTS, RegistryError, list_features, seed_features, validate_registry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arky", description="Arky v2 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("migrate", help="Apply database migrations and seed features")

    run_parser = subparsers.add_parser("run", help="Run an Arky service")
    run_parser.add_argument("service", choices=("bot", "panel"), help="Service to run")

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "migrate":
        return _cmd_migrate()

    if args.command == "run":
        print("not implemented in this stage", file=sys.stderr)
        return 2

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
