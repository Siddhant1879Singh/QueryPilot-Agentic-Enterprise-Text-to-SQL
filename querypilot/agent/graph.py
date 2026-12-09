"""LangGraph StateGraph assembly for QueryPilot."""

from langgraph.graph import END, StateGraph

from querypilot.agent.nodes import AgentNodes
from querypilot.agent.state import QueryPilotState


def build_querypilot_graph(nodes: AgentNodes):
    """Build and compile the in-memory LangGraph workflow."""
    graph = StateGraph(QueryPilotState)

    graph.add_node("retrieve_schema", nodes.retrieve_schema)
    graph.add_node("plan_query", nodes.plan_query)
    graph.add_node("generate_sql", nodes.generate_sql)
    graph.add_node("validate_sql", nodes.validate_sql)
    graph.add_node("execute_sql", nodes.execute_sql)
    graph.add_node("diagnose_and_correct", nodes.diagnose_and_correct)
    graph.add_node("explain_results", nodes.explain_results)
    graph.add_node("fail_query", nodes.fail_query)

    graph.set_entry_point("retrieve_schema")
    graph.add_edge("retrieve_schema", "plan_query")

    def _route_after_plan(state: QueryPilotState) -> str:
        if state.get("needs_clarification"):
            return END
        return "generate_sql"

    graph.add_conditional_edges("plan_query", _route_after_plan)
    graph.add_edge("generate_sql", "validate_sql")

    def _route_after_validation(state: QueryPilotState) -> str:
        if state.get("validation_passed"):
            return "execute_sql"
        attempts = state.get("correction_attempts", 0)
        max_attempts = state.get("max_correction_attempts", 2)
        if attempts < max_attempts:
            return "diagnose_and_correct"
        return "fail_query"

    graph.add_conditional_edges("validate_sql", _route_after_validation)

    def _route_after_execution(state: QueryPilotState) -> str:
        exec_res = state.get("execution_result") or {}
        if exec_res.get("success"):
            return "explain_results"
        attempts = state.get("correction_attempts", 0)
        max_attempts = state.get("max_correction_attempts", 2)
        if attempts < max_attempts:
            return "diagnose_and_correct"
        return "fail_query"

    graph.add_conditional_edges("execute_sql", _route_after_execution)
    graph.add_edge("diagnose_and_correct", "generate_sql")
    graph.add_edge("explain_results", END)
    graph.add_edge("fail_query", END)

    return graph.compile()
