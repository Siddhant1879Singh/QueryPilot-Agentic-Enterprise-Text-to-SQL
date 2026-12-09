"""FastAPI route definitions for QueryPilot."""

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from querypilot.api.schemas import HealthResponse, QueryRequest, QueryResponse, SchemaResponse
from querypilot.db.connection import check_database_health

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_container(request: Request) -> Any:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(status_code=503, detail="QueryPilot service is not initialized.")
    return container


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Check application, database, and Qdrant health."""
    container = _get_container(request)
    db_ok = check_database_health(container.inspector_engine)
    qdrant_ok = container.vector_store.check_health()
    overall = "healthy" if (db_ok and qdrant_ok) else "degraded"
    return HealthResponse(
        status=overall,
        database=db_ok,
        qdrant=qdrant_ok,
        llm_provider=container.settings.llm_provider,
        llm_model=container.settings.llm_model,
        indexed_tables=len(container.schema.tables),
    )


@router.get("/schema", response_model=SchemaResponse, tags=["Schema"])
def get_schema(request: Request) -> SchemaResponse:
    """Return inspected database schema and business definitions."""
    container = _get_container(request)
    return SchemaResponse(
        table_count=len(container.schema.tables),
        tables=container.schema.tables,
        business_definitions=container.schema.business_definitions,
    )


@router.post("/schema/refresh", response_model=SchemaResponse, tags=["Schema"])
def refresh_schema(request: Request) -> SchemaResponse:
    """Re-inspect the database schema and re-index embeddings in Qdrant."""
    container = _get_container(request)
    container.refresh_schema()
    return SchemaResponse(
        table_count=len(container.schema.tables),
        tables=container.schema.tables,
        business_definitions=container.schema.business_definitions,
    )


@router.post("/query", response_model=QueryResponse, tags=["Query"])
def run_query(payload: QueryRequest, request: Request) -> QueryResponse:
    """Execute the agentic Text-to-SQL workflow for a natural-language question."""
    container = _get_container(request)
    start = time.perf_counter()

    initial_state = {
        "question": payload.question.strip(),
        "correction_attempts": 0,
        "max_correction_attempts": container.settings.max_correction_attempts,
        "trace": [],
    }

    try:
        final_state = container.graph.invoke(initial_state)
    except Exception as exc:
        logger.exception("Unhandled error during QueryPilot workflow")
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    exec_res = final_state.get("execution_result") or {}
    sql = final_state.get("sanitized_sql") or final_state.get("generated_sql") or None

    return QueryResponse(
        status=final_state.get("status", "failed"),
        question=payload.question,
        sql=sql,
        columns=exec_res.get("columns", []),
        results=exec_res.get("rows", []),
        row_count=exec_res.get("row_count", 0),
        truncated=exec_res.get("truncated", False),
        explanation=final_state.get("explanation", ""),
        clarification_question=final_state.get("clarification_question"),
        query_plan=final_state.get("query_plan"),
        correction_attempts=final_state.get("correction_attempts", 0),
        validation_errors=final_state.get("validation_errors", []),
        error_message=final_state.get("error_message"),
        latency_ms=latency_ms,
        trace=final_state.get("trace", []),
    )
