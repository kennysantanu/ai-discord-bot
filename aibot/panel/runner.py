"""Panel lifecycle runner using uvicorn programmatically."""

from __future__ import annotations

import sqlite3
import sys

from aibot.core.config import Config, ConfigError
from aibot.core.logging import get_logger
from aibot.panel.tls import ensure_panel_tls_bundle

logger = get_logger(__name__)


def run_panel(config: Config, conn: sqlite3.Connection) -> int:
    """Configure and run the FastAPI admin panel under uvicorn."""
    import uvicorn

    from aibot.panel.app import PANEL_BUSY_TIMEOUT_MS, create_app

    conn.execute(f"PRAGMA busy_timeout={PANEL_BUSY_TIMEOUT_MS}")
    try:
        ssl_certfile = None
        if config.panel_tls:
            ssl_certfile = str(
                ensure_panel_tls_bundle(config.db_path.parent, config.panel_address)
            )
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
        ssl_certfile=ssl_certfile,
    )
    server = uvicorn.Server(uv_config)
    logger.info(
        "starting admin panel",
        extra={
            "host": config.panel_host,
            "port": config.panel_port,
            "scheme": "https" if config.panel_tls else "http",
        },
    )
    server.run()
    return 0
