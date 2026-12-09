"""SQLAlchemy engine factories for schema inspection and read-only execution."""

import logging
from typing import Any

from sqlalchemy import Engine, create_engine, text

from querypilot.config import Settings, get_settings

logger = logging.getLogger(__name__)


def create_inspector_engine(settings: Settings | None = None) -> Engine:
    """Create a SQLAlchemy engine for schema inspection and health checks."""
    cfg = settings or get_settings()
    return create_engine(
        cfg.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def create_readonly_engine(settings: Settings | None = None) -> Engine:
    """Create a read-only SQLAlchemy engine with statement timeout enforced.

    For PostgreSQL, sets `default_transaction_read_only=on` and `statement_timeout`
    at the connection level so every session is deterministically read-only.
    """
    cfg = settings or get_settings()
    url = cfg.effective_readonly_url
    connect_args: dict[str, Any] = {}

    if url.startswith("postgresql"):
        connect_args["options"] = (
            f"-c default_transaction_read_only=on "
            f"-c statement_timeout={cfg.sql_statement_timeout_ms}"
        )

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        connect_args=connect_args,
    )


def check_database_health(engine: Engine) -> bool:
    """Verify database connectivity with a lightweight SELECT 1."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False
