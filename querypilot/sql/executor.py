"""Read-only SQL execution with timeout enforcement and safe result serialization."""

import datetime
import decimal
import logging
import time
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import Engine, text

logger = logging.getLogger(__name__)


class ExecutionResult(BaseModel):
    """Structured result from executing a validated SQL query."""

    success: bool
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0
    error: str | None = None


def _serialize_value(val: Any) -> Any:
    """Convert database types (Decimal, date, datetime) to JSON-safe primitives."""
    if isinstance(val, decimal.Decimal):
        return float(val)
    if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
        return val.isoformat()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


class QueryExecutor:
    """Executes validated read-only SQL against the database."""

    def __init__(
        self,
        engine: Engine,
        max_rows: int = 100,
        statement_timeout_ms: int = 5000,
    ) -> None:
        self.engine = engine
        self.max_rows = max_rows
        self.statement_timeout_ms = statement_timeout_ms

    def execute(self, sql: str) -> ExecutionResult:
        """Execute a validated SQL query in a read-only transaction."""
        start = time.perf_counter()
        is_postgres = self.engine.dialect.name == "postgresql"

        try:
            with self.engine.connect() as conn:
                if is_postgres:
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(
                        text(f"SET LOCAL statement_timeout = {int(self.statement_timeout_ms)}")
                    )

                result = conn.execute(text(sql))
                columns = list(result.keys())
                fetched = result.fetchmany(self.max_rows + 1)
                truncated = len(fetched) > self.max_rows
                rows_to_return = fetched[: self.max_rows]

                serialized_rows = [
                    {
                        col: _serialize_value(val)
                        for col, val in zip(columns, row)
                    }
                    for row in rows_to_return
                ]

                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return ExecutionResult(
                    success=True,
                    columns=columns,
                    rows=serialized_rows,
                    row_count=len(serialized_rows),
                    truncated=truncated,
                    execution_time_ms=round(elapsed_ms, 2),
                )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.warning("Query execution failed after %.2f ms: %s", elapsed_ms, exc)
            return ExecutionResult(
                success=False,
                execution_time_ms=round(elapsed_ms, 2),
                error=str(exc),
            )
