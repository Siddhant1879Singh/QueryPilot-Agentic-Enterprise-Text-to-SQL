"""Unit tests for deterministic SQLGlot validation."""

from querypilot.sql.validator import SQLValidator


def test_valid_select_injects_limit(validator: SQLValidator) -> None:
    res = validator.validate(
        "SELECT c.company_name, SUM(o.total_amount) AS rev "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
        "GROUP BY c.company_name ORDER BY rev DESC"
    )
    assert res.is_valid is True
    assert "LIMIT 50" in res.sanitized_sql.upper()
    assert set(res.referenced_tables) == {"customers", "orders"}


def test_caps_excessive_limit(validator: SQLValidator) -> None:
    res = validator.validate("SELECT company_name FROM customers LIMIT 5000")
    assert res.is_valid is True
    assert "LIMIT 50" in res.sanitized_sql.upper()


def test_allows_cte_queries(validator: SQLValidator) -> None:
    res = validator.validate(
        "WITH active_subs AS ("
        "  SELECT customer_id, monthly_amount FROM subscriptions WHERE status = 'active'"
        ") "
        "SELECT c.company_name, a.monthly_amount "
        "FROM customers c JOIN active_subs a ON c.customer_id = a.customer_id"
    )
    assert res.is_valid is True
    assert "customers" in res.referenced_tables
    assert "subscriptions" in res.referenced_tables


def test_blocks_write_and_ddl_operations(validator: SQLValidator) -> None:
    dangerous_queries = [
        "DELETE FROM customers WHERE customer_id = 1",
        "UPDATE customers SET segment = 'smb'",
        "INSERT INTO customers (customer_id, company_name) VALUES (99, 'Evil')",
        "DROP TABLE customers",
        "ALTER TABLE customers ADD COLUMN hacked TEXT",
        "TRUNCATE TABLE orders",
        "SELECT * FROM customers; DROP TABLE orders;",
        "SELECT pg_sleep(10)",
    ]
    for sql in dangerous_queries:
        res = validator.validate(sql)
        assert res.is_valid is False, f"Expected failure for: {sql}"
        assert res.errors


def test_blocks_unapproved_table_and_unknown_column(validator: SQLValidator) -> None:
    bad_table = validator.validate("SELECT * FROM pg_shadow")
    assert bad_table.is_valid is False

    bad_col = validator.validate("SELECT nonexistent_col FROM customers")
    assert bad_col.is_valid is False
    assert any("nonexistent_col" in err for err in bad_col.errors)
