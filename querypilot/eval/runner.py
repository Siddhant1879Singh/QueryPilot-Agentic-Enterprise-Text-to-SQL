"""Standalone evaluation runner for QueryPilot.

Computes:
- Schema retrieval Recall@K
- SQL validity rate
- Query execution accuracy
- Correction success rate
- Response latency (mean, p50, max)
- Categorized failure analysis
"""

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import statistics
import time
from typing import Any

from pydantic import BaseModel, Field

from querypilot.agent.graph import build_querypilot_graph
from querypilot.agent.llm import BaseLLMClient, create_llm_client
from querypilot.agent.nodes import AgentNodes
from querypilot.config import Settings, get_settings
from querypilot.db.connection import create_inspector_engine, create_readonly_engine
from querypilot.db.inspector import SchemaInspector
from querypilot.db.seed import DEFAULT_BUSINESS_DEFINITIONS
from querypilot.logging_config import setup_logging
from querypilot.retrieval.vector_store import SchemaVectorStore
from querypilot.sql.executor import QueryExecutor
from querypilot.sql.validator import SQLValidator

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path(__file__).parent / "dataset.json"


class EvalCase(BaseModel):
    """Single evaluation benchmark case."""

    id: str
    question: str
    category: str
    expected_tables: list[str] = Field(default_factory=list)
    expected_sql: str = ""
    expected_status: str = "success"


class EvalResult(BaseModel):
    """Per-case evaluation outcome."""

    id: str
    question: str
    category: str
    expected_status: str
    actual_status: str
    retrieval_recall: float
    sql_valid: bool
    execution_accurate: bool
    needed_correction: bool
    correction_succeeded: bool
    latency_ms: float
    failure_category: str | None = None
    generated_sql: str = ""
    error_detail: str | None = None


class EvalReport(BaseModel):
    """Aggregated evaluation metrics across the dataset."""

    total_cases: int
    execution_accuracy: float
    sql_validity_rate: float
    avg_retrieval_recall_at_k: float
    correction_success_rate: float | None
    mean_latency_ms: float
    p50_latency_ms: float
    max_latency_ms: float
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    results: list[EvalResult] = Field(default_factory=list)


def _normalize_rows(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Normalize result rows into sorted value tuples (order/alias-insensitive)."""
    normalized = []
    for row in rows:
        vals = tuple(
            round(v, 2) if isinstance(v, float) else v
            for v in row.values()
        )
        normalized.append(vals)
    return sorted(normalized, key=lambda t: str(t))


def _categorize_failure(case: EvalCase, state: dict[str, Any], recall: float) -> str:
    if case.expected_tables and recall < 1.0:
        return "retrieval_miss"
    if state.get("status") == "clarification_needed" and case.expected_status != "clarification_needed":
        return "planning_error"
    if not state.get("validation_passed", False):
        return "validation_error"
    exec_res = state.get("execution_result") or {}
    if not exec_res.get("success", False):
        return "execution_error"
    return "generation_error"


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    settings: Settings | None = None,
    llm: BaseLLMClient | None = None,
    vector_store: SchemaVectorStore | None = None,
    inspector_engine: Any = None,
    readonly_engine: Any = None,
) -> EvalReport:
    """Execute the full evaluation suite and return an EvalReport."""
    cfg = settings or get_settings()
    raw_cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw_cases]

    insp_eng = inspector_engine or create_inspector_engine(cfg)
    ro_eng = readonly_engine or create_readonly_engine(cfg)
    inspector = SchemaInspector(
        engine=insp_eng,
        approved_schemas=cfg.approved_schema_list,
        business_definitions=list(DEFAULT_BUSINESS_DEFINITIONS),
    )
    schema = inspector.inspect_schema()
    vstore = vector_store or SchemaVectorStore(settings=cfg)
    vstore.index_schema(schema)

    validator = SQLValidator(
        schema=schema,
        max_rows=cfg.sql_max_rows,
        approved_schemas=cfg.approved_schema_list,
    )
    executor = QueryExecutor(
        engine=ro_eng,
        max_rows=cfg.sql_max_rows,
        statement_timeout_ms=cfg.sql_statement_timeout_ms,
    )
    llm_client = llm or create_llm_client(cfg)
    nodes = AgentNodes(
        schema=schema,
        vector_store=vstore,
        validator=validator,
        executor=executor,
        llm=llm_client,
        settings=cfg,
    )
    graph = build_querypilot_graph(nodes)

    results: list[EvalResult] = []
    latencies: list[float] = []
    failure_counts: Counter[str] = Counter()

    for case in cases:
        t0 = time.perf_counter()
        state = graph.invoke(
            {
                "question": case.question,
                "correction_attempts": 0,
                "max_correction_attempts": cfg.max_correction_attempts,
                "trace": [],
            }
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(latency_ms)

        retrieved_tables = {
            t.lower()
            for t in (state.get("retrieved_context") or {}).get("tables", [])
        }
        if case.expected_tables:
            expected_set = {t.lower() for t in case.expected_tables}
            recall = len(expected_set & retrieved_tables) / len(expected_set)
        else:
            recall = 1.0

        actual_status = state.get("status", "failed")
        sql_valid = bool(state.get("validation_passed", False))
        attempts = int(state.get("correction_attempts", 0))
        needed_correction = attempts > 0
        correction_succeeded = needed_correction and actual_status == case.expected_status

        execution_accurate = False
        failure_category: str | None = None
        error_detail = state.get("error_message")

        if case.expected_status in ("clarification_needed", "failed"):
            execution_accurate = actual_status == case.expected_status
        else:
            if actual_status == "success" and case.expected_sql:
                expected_res = executor.execute(case.expected_sql)
                actual_rows = (state.get("execution_result") or {}).get("rows", [])
                if expected_res.success:
                    execution_accurate = (
                        _normalize_rows(actual_rows) == _normalize_rows(expected_res.rows)
                    )
                else:
                    execution_accurate = bool(actual_rows)

        if not execution_accurate:
            failure_category = _categorize_failure(case, state, recall)
            failure_counts[failure_category] += 1

        results.append(
            EvalResult(
                id=case.id,
                question=case.question,
                category=case.category,
                expected_status=case.expected_status,
                actual_status=actual_status,
                retrieval_recall=round(recall, 4),
                sql_valid=sql_valid,
                execution_accurate=execution_accurate,
                needed_correction=needed_correction,
                correction_succeeded=correction_succeeded,
                latency_ms=latency_ms,
                failure_category=failure_category,
                generated_sql=state.get("sanitized_sql") or state.get("generated_sql", ""),
                error_detail=error_detail,
            )
        )

    total = len(results) or 1
    sql_cases = [r for r in results if r.expected_status == "success"]
    sql_valid_rate = (
        sum(1 for r in sql_cases if r.sql_valid) / len(sql_cases)
        if sql_cases
        else 1.0
    )
    corr_cases = [r for r in results if r.needed_correction]
    corr_rate = (
        sum(1 for r in corr_cases if r.correction_succeeded) / len(corr_cases)
        if corr_cases
        else None
    )

    return EvalReport(
        total_cases=len(results),
        execution_accuracy=round(sum(1 for r in results if r.execution_accurate) / total, 4),
        sql_validity_rate=round(sql_valid_rate, 4),
        avg_retrieval_recall_at_k=round(
            sum(r.retrieval_recall for r in results) / total, 4
        ),
        correction_success_rate=round(corr_rate, 4) if corr_rate is not None else None,
        mean_latency_ms=round(statistics.mean(latencies), 2) if latencies else 0.0,
        p50_latency_ms=round(statistics.median(latencies), 2) if latencies else 0.0,
        max_latency_ms=round(max(latencies), 2) if latencies else 0.0,
        failure_breakdown=dict(failure_counts),
        results=results,
    )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run QueryPilot evaluation suite.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation JSON dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full JSON evaluation report.",
    )
    args = parser.parse_args()

    report = run_evaluation(dataset_path=args.dataset)
    print("\n=== QueryPilot Evaluation Report ===")
    print(f"Total Cases              : {report.total_cases}")
    print(f"Execution Accuracy       : {report.execution_accuracy:.2%}")
    print(f"SQL Validity Rate        : {report.sql_validity_rate:.2%}")
    print(f"Schema Retrieval Recall@K: {report.avg_retrieval_recall_at_k:.2%}")
    print(
        f"Correction Success Rate  : "
        f"{f'{report.correction_success_rate:.2%}' if report.correction_success_rate is not None else 'N/A (no retries triggered)'}"
    )
    print(
        f"Latency (mean/p50/max)   : "
        f"{report.mean_latency_ms} ms / {report.p50_latency_ms} ms / {report.max_latency_ms} ms"
    )
    if report.failure_breakdown:
        print(f"Failure Breakdown        : {report.failure_breakdown}")

    if args.output:
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved full report to {args.output}")


if __name__ == "__main__":
    main()
