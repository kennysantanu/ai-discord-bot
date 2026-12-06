"""Panel lifecycle runner using uvicorn programmatically."""

from __future__ import annotations

import sqlite3
import sys

from aibot.core.config import Config, ConfigError
from aibot.core.logging import get_logger

logger = get_logger(__name__)


def run_panel(config: Config, conn: sqlite3.Connection) -> int:
    """Validate panel config and run the FastAPI admin panel under uvicorn."""
    missing: list[str] = []
    if config.admin_password_hash is None or not config.admin_password_hash.reveal():
        missing.append("AIBOT_ADMIN_PASSWORD_HASH")
    if config.session_secret is None or not config.session_secret.reveal():
        missing.append("AIBOT_SESSION_SECRET")
    if missing:
        print(
            f"error: missing required panel configuration: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    import uvicorn

    from aibot.panel.app import PANEL_BUSY_TIMEOUT_MS, create_app

    conn.execute(f"PRAGMA busy_timeout={PANEL_BUSY_TIMEOUT_MS}")
    try:
        app = create_app(config, conn)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    uv_config = uvicorn.Config(
        app,
        host=config.panel_host,
        port=config.panel_port,
        log_level=config.log_level.lower(),
        access_log=False,
        proxy_headers=False,
    )
    server = uvicorn.Server(uv_config)
    logger.info(
        "starting admin panel",
        extra={"host": config.panel_host, "port": config.panel_port},
    )
    server.run()
    return 0
