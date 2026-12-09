"""LangGraph workflow nodes for schema retrieval, planning, SQL generation, validation, execution, correction, and explanation."""

import json
import logging
import re
from typing import Any

from querypilot.agent.llm import BaseLLMClient
from querypilot.agent.state import ErrorDiagnosis, QueryPilotState, QueryPlan
from querypilot.config import Settings, get_settings
from querypilot.db.inspector import DatabaseSchema
from querypilot.retrieval.vector_store import SchemaVectorStore
from querypilot.sql.executor import QueryExecutor
from querypilot.sql.validator import SQLValidator

logger = logging.getLogger(__name__)


def _strip_sql_fences(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"```(?:sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


class AgentNodes:
    """Implements all nodes in the QueryPilot LangGraph workflow."""

    def __init__(
        self,
        schema: DatabaseSchema,
        vector_store: SchemaVectorStore,
        validator: SQLValidator,
        executor: QueryExecutor,
        llm: BaseLLMClient,
        settings: Settings | None = None,
    ) -> None:
        self.schema = schema
        self.vector_store = vector_store
        self.validator = validator
        self.executor = executor
        self.llm = llm
        self.settings = settings or get_settings()

    def retrieve_schema(self, state: QueryPilotState) -> dict[str, Any]:
        """Retrieve relevant tables, columns, relationships, and business definitions."""
        question = state["question"]
        context = self.vector_store.retrieve(
            query=question,
            schema=self.schema,
            top_k=self.settings.retrieval_top_k,
        )
        trace = list(state.get("trace", []))
        trace.append(
            f"retrieve_schema: matched tables={context.tables}, "
            f"definitions={[d.term for d in context.business_definitions]}"
        )
        logger.info("Retrieved schema tables=%s", context.tables)
        return {
            "retrieved_context": context.model_dump(),
            "trace": trace,
            "status": "running",
        }

    def plan_query(self, state: QueryPilotState) -> dict[str, Any]:
        """Analyze question, check for ambiguity, and produce a structured QueryPlan."""
        question = state["question"]
        ctx = state.get("retrieved_context", {})
        formatted_schema = ctx.get("formatted_schema", "")
        formatted_defs = ctx.get("formatted_definitions", "")

        system_prompt = (
            "You are QueryPilot, an enterprise data planning agent. "
            "Analyze the user's natural-language question against the retrieved PostgreSQL schema and business definitions. "
            "Return ONLY a JSON object with keys:\n"
            "- needs_clarification (boolean): true ONLY if the question is genuinely ambiguous or missing critical information that cannot be inferred from the schema/definitions.\n"
            "- clarification_question (string or null): concise question for the user if needs_clarification is true.\n"
            "- intent_summary (string): brief summary of what the user wants.\n"
            "- tables (list of strings): tables needed.\n"
            "- joins (list of strings): join conditions.\n"
            "- filters (list of strings): WHERE conditions.\n"
            "- aggregations (list of strings): COUNT, SUM, AVG, GROUP BY.\n"
            "- sorting (list of strings): ORDER BY clauses.\n"
            "- limit (integer or null): row limit if implied."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Schema:\n{formatted_schema}\n\n"
            f"Business Definitions:\n{formatted_defs or 'None matched.'}"
        )

        raw_plan = self.llm.invoke_json(system_prompt, user_prompt)
        plan = QueryPlan.model_validate(raw_plan)
        trace = list(state.get("trace", []))

        if plan.needs_clarification:
            clarification = (
                plan.clarification_question
                or "Could you clarify which metric, time range, or entity you would like to query?"
            )
            trace.append(f"plan_query: clarification needed -> {clarification}")
            return {
                "needs_clarification": True,
                "clarification_question": clarification,
                "query_plan": plan.model_dump(),
                "status": "clarification_needed",
                "explanation": clarification,
                "trace": trace,
            }

        trace.append(f"plan_query: planned tables={plan.tables}")
        return {
            "needs_clarification": False,
            "clarification_question": None,
            "query_plan": plan.model_dump(),
            "trace": trace,
        }

    def generate_sql(self, state: QueryPilotState) -> dict[str, Any]:
        """Generate PostgreSQL SELECT SQL from the schema context, query plan, and any error diagnosis."""
        question = state["question"]
        ctx = state.get("retrieved_context", {})
        plan = state.get("query_plan") or {}
        diagnosis = state.get("error_diagnosis")
        prev_sql = state.get("generated_sql", "")

        system_prompt = (
            "You are an expert PostgreSQL SQL generator. "
            "Generate a single, valid, read-only PostgreSQL SELECT (or WITH ... SELECT) query. "
            "Rules:\n"
            "- Use ONLY tables and columns present in the provided schema.\n"
            "- Never generate INSERT, UPDATE, DELETE, DROP, ALTER, or TRUNCATE.\n"
            "- Return ONLY the raw SQL query with no markdown or commentary."
        )

        prompt_parts = [
            f"Question: {question}",
            f"Query Plan:\n{json.dumps(plan, indent=2)}",
            f"Schema:\n{ctx.get('formatted_schema', '')}",
        ]
        if ctx.get("formatted_definitions"):
            prompt_parts.append(f"Business Definitions:\n{ctx['formatted_definitions']}")

        if diagnosis and prev_sql:
            prompt_parts.append(
                f"Previous SQL failed:\n{prev_sql}\n"
                f"Diagnosis ({diagnosis.get('category', 'other')}): {diagnosis.get('root_cause', '')}\n"
                f"Correction Strategy: {diagnosis.get('correction_strategy', '')}\n"
                "Fix the SQL query based on this diagnosis."
            )

        raw_sql = self.llm.invoke_text(system_prompt, "\n\n".join(prompt_parts))
        sql = _strip_sql_fences(raw_sql)

        trace = list(state.get("trace", []))
        trace.append(f"generate_sql (attempt {state.get('correction_attempts', 0) + 1}): {sql}")
        return {
            "generated_sql": sql,
            "trace": trace,
        }

    def validate_sql(self, state: QueryPilotState) -> dict[str, Any]:
        """Run deterministic SQLGlot validation."""
        sql = state.get("generated_sql", "")
        result = self.validator.validate(sql)
        trace = list(state.get("trace", []))

        if result.is_valid:
            trace.append("validate_sql: PASSED")
            return {
                "validation_passed": True,
                "validation_errors": [],
                "sanitized_sql": result.sanitized_sql,
                "trace": trace,
            }

        trace.append(f"validate_sql: FAILED -> {result.errors}")
        return {
            "validation_passed": False,
            "validation_errors": result.errors,
            "sanitized_sql": "",
            "trace": trace,
        }

    def execute_sql(self, state: QueryPilotState) -> dict[str, Any]:
        """Execute validated SQL on the read-only database connection."""
        sanitized_sql = state.get("sanitized_sql", "")
        if not state.get("validation_passed") or not sanitized_sql:
            return {
                "execution_result": {
                    "success": False,
                    "error": "Refused to execute SQL that did not pass validation.",
                },
                "trace": [*state.get("trace", []), "execute_sql: BLOCKED (unvalidated)"],
            }

        exec_result = self.executor.execute(sanitized_sql)
        trace = list(state.get("trace", []))
        if exec_result.success:
            trace.append(
                f"execute_sql: SUCCESS ({exec_result.row_count} rows in {exec_result.execution_time_ms} ms)"
            )
        else:
            trace.append(f"execute_sql: FAILED -> {exec_result.error}")

        return {
            "execution_result": exec_result.model_dump(),
            "trace": trace,
        }

    def diagnose_and_correct(self, state: QueryPilotState) -> dict[str, Any]:
        """Diagnose validation or execution errors and prepare bounded self-correction."""
        attempts = state.get("correction_attempts", 0) + 1
        validation_errors = state.get("validation_errors", [])
        exec_error = (state.get("execution_result") or {}).get("error")
        error_text = "; ".join(validation_errors) if validation_errors else (exec_error or "Unknown error")
        failed_sql = state.get("generated_sql", "")
        formatted_schema = state.get("retrieved_context", {}).get("formatted_schema", "")

        system_prompt = (
            "You are a PostgreSQL error diagnosis specialist. "
            "Given a failed SQL query, its error message, and the schema, return ONLY a JSON object with:\n"
            "- category: one of ['incorrect_column', 'incorrect_join', 'data_type_mismatch', 'grouping_error', 'syntax_error', 'policy_violation', 'other']\n"
            "- root_cause: concise explanation of what went wrong\n"
            "- correction_strategy: exact fix to apply when regenerating the SQL"
        )
        user_prompt = (
            f"Failed SQL:\n{failed_sql}\n\n"
            f"Error:\n{error_text}\n\n"
            f"Schema:\n{formatted_schema}"
        )

        try:
            raw_diag = self.llm.invoke_json(system_prompt, user_prompt)
            diagnosis = ErrorDiagnosis.model_validate(raw_diag)
        except Exception:
            diagnosis = ErrorDiagnosis(
                category="other",
                root_cause=error_text,
                correction_strategy="Verify table names, column names, joins, and PostgreSQL syntax against the schema.",
            )

        trace = list(state.get("trace", []))
        trace.append(
            f"diagnose_and_correct (attempt {attempts}): [{diagnosis.category}] {diagnosis.root_cause}"
        )
        return {
            "correction_attempts": attempts,
            "error_diagnosis": diagnosis.model_dump(),
            "trace": trace,
        }

    def explain_results(self, state: QueryPilotState) -> dict[str, Any]:
        """Explain query results while clearly separating database facts from LLM interpretation."""
        question = state["question"]
        sql = state.get("sanitized_sql") or state.get("generated_sql", "")
        exec_result = state.get("execution_result") or {}
        rows = exec_result.get("rows", [])
        columns = exec_result.get("columns", [])
        row_count = exec_result.get("row_count", 0)

        sample_rows = rows[:20]
        system_prompt = (
            "You are QueryPilot's result explainer. "
            "Explain the SQL query results clearly and concisely in natural language. "
            "You MUST structure your response into two clear sections:\n"
            "1. **Database Results**: State only the exact facts, numbers, and rows returned by the database.\n"
            "2. **Interpretation**: Provide concise business context or takeaways based on those results without inventing unseen numbers."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Executed SQL:\n{sql}\n\n"
            f"Columns: {columns}\n"
            f"Row Count: {row_count}\n"
            f"Rows (up to 20):\n{json.dumps(sample_rows, indent=2)}"
        )

        explanation = self.llm.invoke_text(system_prompt, user_prompt)
        trace = list(state.get("trace", []))
        trace.append("explain_results: generated explanation")
        return {
            "explanation": explanation,
            "status": "success",
            "trace": trace,
        }

    def fail_query(self, state: QueryPilotState) -> dict[str, Any]:
        """Terminate gracefully when retries are exhausted or query cannot be corrected."""
        validation_errors = state.get("validation_errors", [])
        exec_error = (state.get("execution_result") or {}).get("error")
        diagnosis = (state.get("error_diagnosis") or {}).get("root_cause")
        reason = "; ".join(validation_errors) if validation_errors else (exec_error or diagnosis or "Query failed.")

        trace = list(state.get("trace", []))
        trace.append(f"fail_query: {reason}")
        return {
            "status": "failed",
            "error_message": f"Unable to complete query after {state.get('correction_attempts', 0)} correction attempt(s): {reason}",
            "explanation": f"Query could not be executed safely. Reason: {reason}",
            "trace": trace,
        }
