"""Enterprise SaaS & B2B Commerce sample schema, seed data, and business glossary."""

import logging

from sqlalchemy import Engine, text

from querypilot.db.connection import create_inspector_engine
from querypilot.db.inspector import BusinessDefinition
from querypilot.logging_config import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_BUSINESS_DEFINITIONS: list[BusinessDefinition] = [
    BusinessDefinition(
        term="MRR (Monthly Recurring Revenue)",
        definition="Total monthly recurring revenue from active subscriptions.",
        related_tables=["subscriptions"],
        related_columns=["subscriptions.monthly_amount", "subscriptions.status"],
        sql_hint="SUM(monthly_amount) WHERE status = 'active'",
    ),
    BusinessDefinition(
        term="ARR (Annual Recurring Revenue)",
        definition="Annualized recurring revenue calculated as 12 times active MRR.",
        related_tables=["subscriptions"],
        related_columns=["subscriptions.monthly_amount", "subscriptions.status"],
        sql_hint="SUM(monthly_amount) * 12 WHERE status = 'active'",
    ),
    BusinessDefinition(
        term="Churned Customers",
        definition="Customers whose subscription status is 'churned' or 'cancelled'.",
        related_tables=["customers", "subscriptions"],
        related_columns=["subscriptions.status", "subscriptions.ended_at", "customers.customer_id"],
        sql_hint="subscriptions.status = 'churned'",
    ),
    BusinessDefinition(
        term="Enterprise Segment",
        definition="High-value B2B accounts classified under the 'enterprise' segment.",
        related_tables=["customers"],
        related_columns=["customers.segment", "customers.company_name"],
        sql_hint="customers.segment = 'enterprise'",
    ),
    BusinessDefinition(
        term="Net Revenue",
        definition="Total completed order revenue excluding refunded or cancelled orders.",
        related_tables=["orders"],
        related_columns=["orders.total_amount", "orders.status"],
        sql_hint="SUM(orders.total_amount) WHERE orders.status = 'completed'",
    ),
    BusinessDefinition(
        term="Overdue Invoices",
        definition="Invoices that have not been paid and whose status is 'overdue'.",
        related_tables=["invoices", "customers"],
        related_columns=["invoices.status", "invoices.amount_due", "invoices.due_date"],
        sql_hint="invoices.status = 'overdue'",
    ),
    BusinessDefinition(
        term="SLA Breach",
        definition="Support tickets marked with sla_breached = true or high/critical priority unresolved.",
        related_tables=["support_tickets", "customers"],
        related_columns=["support_tickets.sla_breached", "support_tickets.priority", "support_tickets.status"],
        sql_hint="support_tickets.sla_breached = TRUE",
    ),
    BusinessDefinition(
        term="Average Order Value (AOV)",
        definition="Mean total_amount across completed orders.",
        related_tables=["orders"],
        related_columns=["orders.total_amount", "orders.status"],
        sql_hint="AVG(orders.total_amount) WHERE orders.status = 'completed'",
    ),
]


DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id INTEGER PRIMARY KEY,
        company_name VARCHAR(150) NOT NULL,
        segment VARCHAR(50) NOT NULL,
        country VARCHAR(80) NOT NULL,
        account_manager VARCHAR(100) NOT NULL,
        created_at DATE NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id INTEGER PRIMARY KEY,
        product_name VARCHAR(150) NOT NULL,
        category VARCHAR(80) NOT NULL,
        unit_price NUMERIC(10, 2) NOT NULL,
        is_subscription BOOLEAN NOT NULL DEFAULT FALSE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS subscriptions (
        subscription_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
        product_id INTEGER NOT NULL REFERENCES products(product_id),
        plan_tier VARCHAR(50) NOT NULL,
        monthly_amount NUMERIC(10, 2) NOT NULL,
        status VARCHAR(30) NOT NULL,
        started_at DATE NOT NULL,
        ended_at DATE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
        order_date DATE NOT NULL,
        status VARCHAR(30) NOT NULL,
        total_amount NUMERIC(12, 2) NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL REFERENCES orders(order_id),
        product_id INTEGER NOT NULL REFERENCES products(product_id),
        quantity INTEGER NOT NULL,
        line_total NUMERIC(12, 2) NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS invoices (
        invoice_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
        amount_due NUMERIC(12, 2) NOT NULL,
        issued_date DATE NOT NULL,
        due_date DATE NOT NULL,
        paid_date DATE,
        status VARCHAR(30) NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
        priority VARCHAR(20) NOT NULL,
        category VARCHAR(60) NOT NULL,
        status VARCHAR(30) NOT NULL,
        sla_breached BOOLEAN NOT NULL DEFAULT FALSE,
        created_at DATE NOT NULL,
        resolved_at DATE
    );
    """,
]


SEED_STATEMENTS = [
    """
    INSERT INTO customers (customer_id, company_name, segment, country, account_manager, created_at) VALUES
        (1, 'Acme Corp', 'enterprise', 'USA', 'Alice Johnson', '2024-01-15'),
        (2, 'Globex Industries', 'enterprise', 'Germany', 'Bob Smith', '2024-02-20'),
        (3, 'Initech Solutions', 'mid_market', 'USA', 'Alice Johnson', '2024-03-10'),
        (4, 'Umbrella Health', 'enterprise', 'UK', 'Carol White', '2024-04-05'),
        (5, 'Stark Logistics', 'mid_market', 'Canada', 'Bob Smith', '2024-05-12'),
        (6, 'Wayne Analytics', 'smb', 'USA', 'David Lee', '2024-06-18'),
        (7, 'Soylent Foods', 'smb', 'France', 'Carol White', '2024-07-22'),
        (8, 'Cyberdyne Systems', 'enterprise', 'Japan', 'David Lee', '2024-08-30')
    ON CONFLICT (customer_id) DO NOTHING;
    """,
    """
    INSERT INTO products (product_id, product_name, category, unit_price, is_subscription) VALUES
        (1, 'QueryPilot Enterprise Cloud', 'Platform', 2500.00, TRUE),
        (2, 'QueryPilot Pro Team', 'Platform', 800.00, TRUE),
        (3, 'QueryPilot Starter', 'Platform', 200.00, TRUE),
        (4, 'Dedicated Onboarding Package', 'Services', 5000.00, FALSE),
        (5, 'Custom Connector Add-on', 'Add-on', 450.00, TRUE),
        (6, 'Enterprise Audit Pack', 'Compliance', 1200.00, FALSE)
    ON CONFLICT (product_id) DO NOTHING;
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
        (108, 8, 1, 'enterprise', 2500.00, 'active', '2024-08-30', NULL)
    ON CONFLICT (subscription_id) DO NOTHING;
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
        (1008, 1, '2025-03-12', 'completed', 1200.00)
    ON CONFLICT (order_id) DO NOTHING;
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
        (11, 1008, 6, 1, 1200.00)
    ON CONFLICT (order_item_id) DO NOTHING;
    """,
    """
    INSERT INTO invoices (invoice_id, customer_id, amount_due, issued_date, due_date, paid_date, status) VALUES
        (201, 1, 2500.00, '2025-02-01', '2025-02-15', '2025-02-10', 'paid'),
        (202, 2, 2500.00, '2025-02-01', '2025-02-15', NULL, 'overdue'),
        (203, 3, 800.00, '2025-02-01', '2025-02-15', '2025-02-14', 'paid'),
        (204, 4, 2950.00, '2025-02-01', '2025-02-15', NULL, 'overdue'),
        (205, 8, 2500.00, '2025-03-01', '2025-03-15', '2025-03-08', 'paid')
    ON CONFLICT (invoice_id) DO NOTHING;
    """,
    """
    INSERT INTO support_tickets (ticket_id, customer_id, priority, category, status, sla_breached, created_at, resolved_at) VALUES
        (301, 1, 'high', 'Performance', 'resolved', FALSE, '2025-02-05', '2025-02-06'),
        (302, 2, 'critical', 'Outage', 'open', TRUE, '2025-02-10', NULL),
        (303, 4, 'high', 'Security', 'resolved', TRUE, '2025-02-12', '2025-02-16'),
        (304, 3, 'medium', 'Billing', 'resolved', FALSE, '2025-02-20', '2025-02-21'),
        (305, 8, 'low', 'Feature Request', 'open', FALSE, '2025-03-02', NULL)
    ON CONFLICT (ticket_id) DO NOTHING;
    """,
]


def seed_database(engine: Engine) -> None:
    """Create enterprise tables and populate sample data idempotently."""
    with engine.begin() as conn:
        for ddl in DDL_STATEMENTS:
            conn.execute(text(ddl))
        for stmt in SEED_STATEMENTS:
            conn.execute(text(stmt))
    logger.info("Seeded QueryPilot sample database successfully.")


if __name__ == "__main__":
    setup_logging()
    engine = create_inspector_engine()
    seed_database(engine)
