"""Tests for schema inspection and Qdrant semantic retrieval."""

from querypilot.db.inspector import DatabaseSchema
from querypilot.retrieval.vector_store import SchemaVectorStore


def test_schema_inspection_captures_tables_and_fks(inspected_schema: DatabaseSchema) -> None:
    table_names = {t.name for t in inspected_schema.tables}
    assert {
        "customers",
        "products",
        "subscriptions",
        "orders",
        "order_items",
        "invoices",
        "support_tickets",
    }.issubset(table_names)

    subs = inspected_schema.get_table("subscriptions")
    assert subs is not None
    assert "subscription_id" in subs.primary_keys
    referred_tables = {fk.referred_table for fk in subs.foreign_keys}
    assert referred_tables == {"customers", "products"}


def test_qdrant_retrieval_matches_business_terms(
    inspected_schema: DatabaseSchema,
    vector_store: SchemaVectorStore,
) -> None:
    ctx = vector_store.retrieve(
        "What is our total MRR from active subscriptions?",
        schema=inspected_schema,
        top_k=6,
    )
    assert "subscriptions" in ctx.tables
    assert any("MRR" in d.term for d in ctx.business_definitions)

    sla_ctx = vector_store.retrieve(
        "Show support tickets with an SLA breach",
        schema=inspected_schema,
        top_k=6,
    )
    assert "support_tickets" in sla_ctx.tables
