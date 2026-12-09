"""Structured workflow state and planning/diagnosis models for LangGraph."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    """Structured plan produced before SQL generation."""

    needs_clarification: bool = False
    clarification_question: str | None = None
    intent_summary: str = ""
    tables: list[str] = Field(default_factory=list)
    joins: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    aggregations: list[str] = Field(default_factory=list)
    sorting: list[str] = Field(default_factory=list)
    limit: int | None = None


class ErrorDiagnosis(BaseModel):
    """Structured diagnosis of a SQL validation or execution failure."""

    category: Literal[
        "incorrect_column",
        "incorrect_join",
        "data_type_mismatch",
        "grouping_error",
        "syntax_error",
        "policy_violation",
        "other",
    ] = "other"
    root_cause: str = ""
    correction_strategy: str = ""


class QueryPilotState(TypedDict, total=False):
    """In-memory LangGraph state passed between workflow nodes."""

    question: str
    retrieved_context: dict[str, Any]
    needs_clarification: bool
    clarification_question: str | None
    query_plan: dict[str, Any] | None
    generated_sql: str
    sanitized_sql: str
    validation_passed: bool
    validation_errors: list[str]
    execution_result: dict[str, Any] | None
    error_diagnosis: dict[str, Any] | None
    correction_attempts: int
    max_correction_attempts: int
    explanation: str
    status: str  # "running" | "clarification_needed" | "success" | "failed"
    error_message: str | None
    trace: list[str]
