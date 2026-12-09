"""Shared test fixtures for QueryPilot."""

import json
from typing import Any

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from querypilot.config import Settings
from querypilot.db.inspector import DatabaseSchema, SchemaInspector
from querypilot.db.seed import DDL_STATEMENTS, DEFAULT_BUSINESS_DEFINITIONS
from querypilot.retrieval.embeddings import HashEmbeddingService
from querypilot.retrieval.vector_store import SchemaVectorStore
from querypilot.sql.executor import QueryExecutor
from querypilot.sql.validator import SQLValidator


SQLITE_SEED_STATEMENTS = [
    """
    INSERT INTO customers (customer_id, company_name, segment, country, account_manager, created_at) VALUES
        (1, 'Acme Corp', 'enterprise', 'USA', 'Alice Johnson', '2024-01-15'),
        (2, 'Globex Industries', 'enterprise', 'Germany', 'Bob Smith', '2024-02-20'),
        (3, 'Initech Solutions', 'mid_market', 'USA', 'Alice Johnson', '2024-03-10'),
        (4, 'Umbrella Health', 'enterprise', 'UK', 'Carol White', '2024-04-05'),
        (5, 'Stark Logistics', 'mid_market', 'Canada', 'Bob Smith', '2024-05-12'),
        (6, 'Wayne Analytics', 'smb', 'USA', 'David Lee', '2024-06-18'),
        (7, 'Soylent Foods', 'smb', 'France', 'Carol White', '2024-07-22'),
        (8, 'Cyberdyne Systems', 'enterprise', 'Japan', 'David Lee', '2024-08-30');
    """,
    """
    INSERT INTO products (product_id, product_name, category, unit_price, is_subscription) VALUES
        (1, 'QueryPilot Enterprise Cloud', 'Platform', 2500.00, 1),
        (2, 'QueryPilot Pro Team', 'Platform', 800.00, 1),
        (3, 'QueryPilot Starter', 'Platform', 200.00, 1),
        (4, 'Dedicated Onboarding Package', 'Services', 5000.00, 0),
        (5, 'Custom Connector Add-on', 'Add-on', 450.00, 1),
        (6, 'Enterprise Audit Pack', 'Compliance', 1200.00, 0);
    """,
    """
    INSERT INTO subscriptions (subscription_id, customer_id, product_id, plan_tier, monthly_amount, status, started_at, ended_at) VALUES
        (101, 1, 1, 'enterprise', 2500.00, 'active', '2024-01-15', NULL),
        (102, 2, 1, 'enterprise', 2500.00, 'active', '2024-02-20', NULL),
        (103, 3, 2, 'pro', 800.00, 'active', '2024-03-10', NULL),
        (104, 4, 1, 'enterprise', 2950.00, 'active', '2024-04-05', NULL),
        (105, 5, 2, 'pro', 800.00, 'churned', '2024-05-12', '2025-01-12'),
        (106, 6, 3, 'starter', 200.00, 'active', '2024-06-18', NULL),
        (107, 7, 3, 'starter', 200.00, 'churned', '2024-07-22', '2025-02-01'),
        (108, 8, 1, 'enterprise', 2500.00, 'active', '2024-08-30', NULL);
    """,
    """
    INSERT INTO orders (order_id, customer_id, order_date, status, total_amount) VALUES
        (1001, 1, '2025-01-10', 'completed', 7500.00),
        (1002, 2, '2025-01-18', 'completed', 5000.00),
        (1003, 3, '2025-02-02', 'completed', 1200.00),
        (1004, 4, '2025-02-14', 'completed', 6200.00),
        (1005, 5, '2025-02-20', 'refunded', 800.00),
        (1006, 6, '2025-03-01', 'completed', 450.00),
        (1007, 8, '2025-03-05', 'completed', 8700.00),
        (1008, 1, '2025-03-12', 'completed', 1200.00);
    """,
    """
    INSERT INTO order_items (order_item_id, order_id, product_id, quantity, line_total) VALUES
        (1, 1001, 1, 1, 2500.00),
        (2, 1001, 4, 1, 5000.00),
        (3, 1002, 4, 1, 5000.00),
        (4, 1003, 6, 1, 1200.00),
        (5, 1004, 4, 1, 5000.00),
        (6, 1004, 6, 1, 1200.00),
        (7, 1005, 2, 1, 800.00),
        (8, 1006, 5, 1, 450.00),
        (9, 1007, 1, 3, 7500.00),
        (10, 1007, 6, 1, 1200.00),
        (11, 1008, 6, 1, 1200.00);
    """,
    """
    INSERT INTO invoices (invoice_id, customer_id, amount_due, issued_date, due_date, paid_date, status) VALUES
        (201, 1, 2500.00, '2025-02-01', '2025-02-15', '2025-02-10', 'paid'),
        (202, 2, 2500.00, '2025-02-01', '2025-02-15', NULL, 'overdue'),
        (203, 3, 800.00, '2025-02-01', '2025-02-15', '2025-02-14', 'paid'),
        (204, 4, 2950.00, '2025-02-01', '2025-02-15', NULL, 'overdue'),
        (205, 8, 2500.00, '2025-03-01', '2025-03-15', '2025-03-08', 'paid');
    """,
    """
    INSERT INTO support_tickets (ticket_id, customer_id, priority, category, status, sla_breached, created_at, resolved_at) VALUES
        (301, 1, 'high', 'Performance', 'resolved', 0, '2025-02-05', '2025-02-06'),
        (302, 2, 'critical', 'Outage', 'open', 1, '2025-02-10', NULL),
        (303, 4, 'high', 'Security', 'resolved', 1, '2025-02-12', '2025-02-16'),
        (304, 3, 'medium', 'Billing', 'resolved', 0, '2025-02-20', '2025-02-21'),
        (305, 8, 'low', 'Feature Request', 'open', 0, '2025-03-02', NULL);
    """,
]


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        database_url="sqlite:///:memory:",
        qdrant_path=":memory:",
        max_correction_attempts=2,
        sql_max_rows=50,
        retrieval_top_k=8,
    )


@pytest.fixture()
def sqlite_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        for ddl in DDL_STATEMENTS:
            conn.execute(text(ddl))
        for stmt in SQLITE_SEED_STATEMENTS:
            conn.execute(text(stmt))
    return engine


@pytest.fixture()
def inspected_schema(sqlite_engine) -> DatabaseSchema:
    inspector = SchemaInspector(
        engine=sqlite_engine,
        business_definitions=list(DEFAULT_BUSINESS_DEFINITIONS),
    )
    return inspector.inspect_schema()


@pytest.fixture()
def vector_store(inspected_schema: DatabaseSchema) -> SchemaVectorStore:
    store = SchemaVectorStore(
        embedding_service=HashEmbeddingService(dimension=128),
        client=QdrantClient(":memory:"),
        collection_name="test_schema",
    )
    store.index_schema(inspected_schema)
    return store


@pytest.fixture()
def validator(inspected_schema: DatabaseSchema) -> SQLValidator:
    return SQLValidator(schema=inspected_schema, max_rows=50)


@pytest.fixture()
def executor(sqlite_engine) -> QueryExecutor:
    return QueryExecutor(engine=sqlite_engine, max_rows=50)


class ScriptedLLMClient:
    """Deterministic fake LLM client for unit & integration tests."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str]] = []

    def invoke_text(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.handler("text", system_prompt, user_prompt)

    def invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls.append((system_prompt, user_prompt))
        res = self.handler("json", system_prompt, user_prompt)
        if isinstance(res, str):
            return json.loads(res)
        return res
