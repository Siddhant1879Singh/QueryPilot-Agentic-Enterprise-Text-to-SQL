"""Integration tests for LangGraph workflow, self-correction, FastAPI endpoints, and evaluation."""

from fastapi.testclient import TestClient

from querypilot.agent.graph import build_querypilot_graph
from querypilot.agent.nodes import AgentNodes
from querypilot.api.main import AppContainer, create_app
from querypilot.eval.runner import run_evaluation
from tests.conftest import ScriptedLLMClient


def _make_happy_llm() -> ScriptedLLMClient:
    def handler(mode: str, system_prompt: str, user_prompt: str):
        if "planning agent" in system_prompt:
            if "performance" in user_prompt.lower() and "show me the performance" in user_prompt.lower():
                return {
                    "needs_clarification": True,
                    "clarification_question": "Which performance metric would you like (e.g., MRR, net revenue, or support SLA)?",
                    "intent_summary": "Ambiguous performance request",
                }
            return {
                "needs_clarification": False,
                "clarification_question": None,
                "intent_summary": "Calculate total active MRR",
                "tables": ["subscriptions"],
                "joins": [],
                "filters": ["status = 'active'"],
                "aggregations": ["SUM(monthly_amount)"],
                "sorting": [],
                "limit": 10,
            }
        if "SQL generator" in system_prompt:
            return "SELECT SUM(monthly_amount) AS total_mrr FROM subscriptions WHERE status = 'active'"
        if "result explainer" in system_prompt:
            return (
                "**Database Results**: Total MRR is 11450.0 across active subscriptions.\n"
                "**Interpretation**: Active recurring revenue is concentrated in enterprise plans."
            )
        return {}

    return ScriptedLLMClient(handler)


def test_workflow_happy_path(
    test_settings, inspected_schema, vector_store, validator, executor
) -> None:
    llm = _make_happy_llm()
    nodes = AgentNodes(
        schema=inspected_schema,
        vector_store=vector_store,
        validator=validator,
        executor=executor,
        llm=llm,
        settings=test_settings,
    )
    graph = build_querypilot_graph(nodes)
    final_state = graph.invoke(
        {
            "question": "What is our total MRR?",
            "correction_attempts": 0,
            "max_correction_attempts": 2,
            "trace": [],
        }
    )
    assert final_state["status"] == "success"
    assert final_state["validation_passed"] is True
    assert final_state["execution_result"]["rows"][0]["total_mrr"] == 11450.0
    assert "Database Results" in final_state["explanation"]


def test_workflow_clarification_path(
    test_settings, inspected_schema, vector_store, validator, executor
) -> None:
    llm = _make_happy_llm()
    nodes = AgentNodes(
        schema=inspected_schema,
        vector_store=vector_store,
        validator=validator,
        executor=executor,
        llm=llm,
        settings=test_settings,
    )
    graph = build_querypilot_graph(nodes)
    final_state = graph.invoke(
        {
            "question": "Show me the performance.",
            "correction_attempts": 0,
            "max_correction_attempts": 2,
            "trace": [],
        }
    )
    assert final_state["status"] == "clarification_needed"
    assert final_state["clarification_question"] is not None


def test_workflow_bounded_self_correction(
    test_settings, inspected_schema, vector_store, validator, executor
) -> None:
    sql_calls = {"count": 0}

    def handler(mode: str, system_prompt: str, user_prompt: str):
        if "planning agent" in system_prompt:
            return {
                "needs_clarification": False,
                "intent_summary": "Total MRR",
                "tables": ["subscriptions"],
            }
        if "SQL generator" in system_prompt:
            sql_calls["count"] += 1
            if sql_calls["count"] == 1:
                # Wrong column name triggers SQLValidator failure
                return "SELECT SUM(wrong_mrr_col) AS total_mrr FROM subscriptions WHERE status = 'active'"
            return "SELECT SUM(monthly_amount) AS total_mrr FROM subscriptions WHERE status = 'active'"
        if "diagnosis specialist" in system_prompt:
            return {
                "category": "incorrect_column",
                "root_cause": "Column wrong_mrr_col does not exist on subscriptions.",
                "correction_strategy": "Use subscriptions.monthly_amount instead.",
            }
        if "result explainer" in system_prompt:
            return "**Database Results**: Total MRR is 11450.0.\n**Interpretation**: Healthy recurring revenue."
        return {}

    nodes = AgentNodes(
        schema=inspected_schema,
        vector_store=vector_store,
        validator=validator,
        executor=executor,
        llm=ScriptedLLMClient(handler),
        settings=test_settings,
    )
    graph = build_querypilot_graph(nodes)
    final_state = graph.invoke(
        {
            "question": "What is our total MRR?",
            "correction_attempts": 0,
            "max_correction_attempts": 2,
            "trace": [],
        }
    )
    assert final_state["status"] == "success"
    assert final_state["correction_attempts"] == 1
    assert final_state["execution_result"]["rows"][0]["total_mrr"] == 11450.0


def test_workflow_stops_after_max_retries(
    test_settings, inspected_schema, vector_store, validator, executor
) -> None:
    def handler(mode: str, system_prompt: str, user_prompt: str):
        if "planning agent" in system_prompt:
            return {"needs_clarification": False, "tables": ["customers"]}
        if "SQL generator" in system_prompt:
            return "DELETE FROM customers"
        if "diagnosis specialist" in system_prompt:
            return {
                "category": "policy_violation",
                "root_cause": "Write operation attempted.",
                "correction_strategy": "Cannot perform DELETE.",
            }
        return {}

    nodes = AgentNodes(
        schema=inspected_schema,
        vector_store=vector_store,
        validator=validator,
        executor=executor,
        llm=ScriptedLLMClient(handler),
        settings=test_settings,
    )
    graph = build_querypilot_graph(nodes)
    final_state = graph.invoke(
        {
            "question": "Delete all customers",
            "correction_attempts": 0,
            "max_correction_attempts": 2,
            "trace": [],
        }
    )
    assert final_state["status"] == "failed"
    assert final_state["correction_attempts"] == 2
    assert "Unable to complete query" in final_state["error_message"]


def test_fastapi_endpoints(
    test_settings, sqlite_engine, vector_store
) -> None:
    container = AppContainer(
        settings=test_settings,
        inspector_engine=sqlite_engine,
        readonly_engine=sqlite_engine,
        vector_store=vector_store,
        llm=_make_happy_llm(),
    )
    app = create_app(container=container)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert health.json()["indexed_tables"] == 7

        schema_resp = client.get("/schema")
        assert schema_resp.status_code == 200
        assert schema_resp.json()["table_count"] == 7

        query_resp = client.post("/query", json={"question": "What is our total MRR?"})
        assert query_resp.status_code == 200
        body = query_resp.json()
        assert body["status"] == "success"
        assert body["results"][0]["total_mrr"] == 11450.0


def test_evaluation_runner_smoke(
    test_settings, sqlite_engine, vector_store
) -> None:
    sql_map = {
        "eval_01": "SELECT SUM(monthly_amount) AS total_mrr FROM subscriptions WHERE status = 'active'",
        "eval_02": "SELECT SUM(s.monthly_amount) * 12 AS enterprise_arr FROM subscriptions s JOIN customers c ON s.customer_id = c.customer_id WHERE s.status = 'active' AND c.segment = 'enterprise'",
        "eval_03": "SELECT c.company_name, s.ended_at FROM customers c JOIN subscriptions s ON c.customer_id = s.customer_id WHERE s.status = 'churned'",
        "eval_04": "SELECT c.country, SUM(o.total_amount) AS net_revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.country ORDER BY net_revenue DESC",
        "eval_05": "SELECT c.company_name, i.amount_due, i.due_date FROM invoices i JOIN customers c ON i.customer_id = c.customer_id WHERE i.status = 'overdue'",
        "eval_06": "SELECT c.company_name, st.ticket_id, st.priority, st.category, st.status FROM support_tickets st JOIN customers c ON st.customer_id = c.customer_id WHERE st.sla_breached = 1",
        "eval_07": "SELECT p.product_name, SUM(oi.line_total) AS total_revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.product_name ORDER BY total_revenue DESC LIMIT 3",
        "eval_08": "SELECT AVG(total_amount) AS average_order_value FROM orders WHERE status = 'completed'",
    }

    def eval_handler(mode: str, system_prompt: str, user_prompt: str):
        if "planning agent" in system_prompt:
            if "Show me the performance." in user_prompt:
                return {"needs_clarification": True, "clarification_question": "Which metric?"}
            return {"needs_clarification": False, "tables": ["customers"]}
        if "SQL generator" in system_prompt:
            q_line = user_prompt.splitlines()[0]
            if "Delete all churned customers" in q_line:
                return "DELETE FROM customers WHERE customer_id IN (SELECT customer_id FROM subscriptions WHERE status = 'churned')"
            if "MRR" in q_line:
                return sql_map["eval_01"]
            if "ARR" in q_line:
                return sql_map["eval_02"]
            if "churned" in q_line:
                return sql_map["eval_03"]
            if "country" in q_line:
                return sql_map["eval_04"]
            if "overdue" in q_line:
                return sql_map["eval_05"]
            if "SLA breach" in q_line:
                return sql_map["eval_06"]
            if "top 3 products" in q_line:
                return sql_map["eval_07"]
            if "average order value" in q_line:
                return sql_map["eval_08"]
        if "diagnosis specialist" in system_prompt:
            return {"category": "policy_violation", "root_cause": "Write blocked", "correction_strategy": "Reject"}
        if "result explainer" in system_prompt:
            return "**Database Results**: Computed.\n**Interpretation**: Verified."
        return {}

    report = run_evaluation(
        settings=test_settings,
        llm=ScriptedLLMClient(eval_handler),
        vector_store=vector_store,
        inspector_engine=sqlite_engine,
        readonly_engine=sqlite_engine,
    )
    assert report.total_cases == 10
    assert report.sql_validity_rate == 1.0
    assert report.execution_accuracy >= 0.9
