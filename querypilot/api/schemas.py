"""Pydantic request and response schemas for the FastAPI backend."""

from typing import Any

from pydantic import BaseModel, Field

from querypilot.db.inspector import BusinessDefinition, TableInfo


class QueryRequest(BaseModel):
    """Natural-language query request."""

    question: str = Field(..., min_length=2, max_length=2000)


class QueryResponse(BaseModel):
    """Structured response for POST /query."""

    status: str  # "success" | "clarification_needed" | "failed"
    question: str
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    explanation: str = ""
    clarification_question: str | None = None
    query_plan: dict[str, Any] | None = None
    correction_attempts: int = 0
    validation_errors: list[str] = Field(default_factory=list)
    error_message: str | None = None
    latency_ms: float = 0.0
    trace: list[str] = Field(default_factory=list)


class SchemaResponse(BaseModel):
    """Response for GET /schema."""

    table_count: int
    tables: list[TableInfo]
    business_definitions: list[BusinessDefinition]


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str  # "healthy" | "degraded"
    database: bool
    qdrant: bool
    llm_provider: str
    llm_model: str
    indexed_tables: int
