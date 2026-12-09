"""Deterministic SQLGlot-based SQL parser, security validator, and schema allowlist checker."""

import logging
import re

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from querypilot.db.inspector import DatabaseSchema

logger = logging.getLogger(__name__)

FORBIDDEN_STATEMENT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Merge,
    exp.Command,
    exp.Set,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Into,
)

# Extra node types that may vary across sqlglot versions
for _attr in ("TruncateTable", "Grant", "Revoke", "Copy", "Analyze", "Vacuum"):
    _cls = getattr(exp, _attr, None)
    if _cls is not None and issubclass(_cls, exp.Expression):
        FORBIDDEN_STATEMENT_TYPES = (*FORBIDDEN_STATEMENT_TYPES, _cls)

FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|CALL|DO|VACUUM|ANALYZE|MERGE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)

FORBIDDEN_FUNCTIONS = {
    "pg_sleep",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "dblink",
    "dblink_exec",
    "lo_import",
    "lo_export",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "query_to_xml",
}


class ValidationResult(BaseModel):
    """Result of deterministic SQLGlot validation."""

    is_valid: bool
    sanitized_sql: str = ""
    errors: list[str] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)


class SQLValidator:
    """Validates generated SQL against read-only rules, approved schema, and row limits."""

    def __init__(
        self,
        schema: DatabaseSchema,
        max_rows: int = 100,
        approved_schemas: list[str] | None = None,
    ) -> None:
        self.schema = schema
        self.max_rows = max_rows
        self.approved_schemas = {s.lower() for s in (approved_schemas or ["public"])}
        self._allowed_tables = schema.allowed_tables()
        self._allowed_columns = schema.allowed_columns_by_table()
        self._all_known_columns = {
            col for cols in self._allowed_columns.values() for col in cols
        }

    def validate(self, sql: str) -> ValidationResult:
        """Parse and deterministically validate SQL. Never raises on bad SQL."""
        raw_sql = (sql or "").strip()
        if not raw_sql:
            return ValidationResult(is_valid=False, errors=["Generated SQL is empty."])

        # Fast keyword guard for non-read-only commands
        if FORBIDDEN_KEYWORDS_PATTERN.match(raw_sql):
            return ValidationResult(
                is_valid=False,
                errors=["Only read-only SELECT queries are permitted."],
            )

        try:
            statements = sqlglot.parse(raw_sql, read="postgres")
        except sqlglot.errors.ParseError as exc:
            return ValidationResult(
                is_valid=False,
                errors=[f"SQL syntax parse error: {exc}"],
            )

        statements = [s for s in statements if s is not None]
        if len(statements) != 1:
            return ValidationResult(
                is_valid=False,
                errors=[
                    f"Expected exactly 1 SQL statement, but found {len(statements)}."
                ],
            )

        ast = statements[0]
        errors: list[str] = []

        # 1. Enforce read-only root statement
        if not isinstance(ast, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
            errors.append(
                f"Disallowed statement type '{type(ast).__name__}'. Only SELECT queries are allowed."
            )

        # 2. Walk AST for any nested forbidden operations or dangerous functions
        for node in ast.walk():
            if isinstance(node, FORBIDDEN_STATEMENT_TYPES):
                errors.append(
                    f"Disallowed SQL operation '{type(node).__name__}' detected."
                )
            elif isinstance(node, exp.Anonymous):
                func_name = (node.name or "").lower()
                if func_name in FORBIDDEN_FUNCTIONS:
                    errors.append(f"Disallowed function '{func_name}' detected.")
            elif isinstance(node, exp.Func):
                func_name = node.sql_name().lower() if hasattr(node, "sql_name") else ""
                if func_name in FORBIDDEN_FUNCTIONS:
                    errors.append(f"Disallowed function '{func_name}' detected.")

        if errors:
            return ValidationResult(is_valid=False, errors=errors)

        # 3. Collect CTE names so they aren't treated as missing physical tables
        cte_names: set[str] = set()
        for cte in ast.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias:
                cte_names.add(alias.lower())

        # 4. Validate physical tables and build alias -> table map
        alias_to_table: dict[str, str] = {}
        referenced_tables: list[str] = []

        for tbl in ast.find_all(exp.Table):
            tbl_name = (tbl.name or "").lower()
            tbl_schema = (tbl.db or "").lower()
            if not tbl_name:
                continue

            if tbl_name in cte_names and not tbl_schema:
                alias = (tbl.alias or tbl_name).lower()
                alias_to_table[alias] = tbl_name
                continue

            if tbl_schema and tbl_schema not in self.approved_schemas:
                errors.append(
                    f"Schema '{tbl.db}' is not in approved schemas: {sorted(self.approved_schemas)}."
                )
                continue

            if tbl_name not in self._allowed_tables:
                errors.append(f"Table '{tbl.name}' is not an approved table.")
                continue

            if tbl_name not in referenced_tables:
                referenced_tables.append(tbl_name)

            alias_to_table[tbl_name] = tbl_name
            if tbl.alias:
                alias_to_table[tbl.alias.lower()] = tbl_name

        # 5. Collect SELECT output aliases (e.g. SUM(x) AS total_mrr)
        select_aliases: set[str] = set()
        for alias_node in ast.find_all(exp.Alias):
            if alias_node.alias:
                select_aliases.add(alias_node.alias.lower())

        # 6. Validate referenced columns against approved schema
        referenced_columns: list[str] = []
        for col in ast.find_all(exp.Column):
            col_name = (col.name or "").lower()
            if not col_name or col_name == "*":
                continue

            qualifier = (col.table or "").lower()
            if qualifier:
                resolved_table = alias_to_table.get(qualifier, qualifier)
                if resolved_table in cte_names:
                    continue
                if resolved_table not in self._allowed_tables:
                    errors.append(
                        f"Column '{col.sql(dialect='postgres')}' references unknown or unapproved table '{qualifier}'."
                    )
                    continue
                if col_name not in self._allowed_columns.get(resolved_table, set()):
                    errors.append(
                        f"Column '{col_name}' does not exist on approved table '{resolved_table}'."
                    )
                    continue
                fq_col = f"{resolved_table}.{col_name}"
                if fq_col not in referenced_columns:
                    referenced_columns.append(fq_col)
            else:
                if col_name in select_aliases:
                    continue
                # Unqualified column: must exist in at least one referenced table (or CTE)
                if cte_names:
                    # If query uses CTEs, unqualified columns may come from CTE output
                    if col_name in self._all_known_columns or any(
                        col_name in self._allowed_columns.get(t, set())
                        for t in referenced_tables
                    ):
                        if col_name not in referenced_columns:
                            referenced_columns.append(col_name)
                    continue

                if referenced_tables:
                    matching_tables = [
                        t
                        for t in referenced_tables
                        if col_name in self._allowed_columns.get(t, set())
                    ]
                    if not matching_tables:
                        errors.append(
                            f"Column '{col_name}' does not exist in referenced tables {referenced_tables}."
                        )
                        continue
                    fq_col = f"{matching_tables[0]}.{col_name}"
                    if fq_col not in referenced_columns:
                        referenced_columns.append(fq_col)

        if errors:
            return ValidationResult(
                is_valid=False,
                errors=errors,
                referenced_tables=referenced_tables,
                referenced_columns=referenced_columns,
            )

        # 7. Enforce LIMIT on the outer query
        sanitized_ast = self._enforce_limit(ast)
        sanitized_sql = sanitized_ast.sql(dialect="postgres")

        return ValidationResult(
            is_valid=True,
            sanitized_sql=sanitized_sql,
            errors=[],
            referenced_tables=referenced_tables,
            referenced_columns=referenced_columns,
        )

    def _enforce_limit(self, ast: exp.Expression) -> exp.Expression:
        """Inject or cap LIMIT to `self.max_rows` on the outer query."""
        limit_node = ast.args.get("limit")
        if limit_node is None:
            return ast.limit(self.max_rows)  # type: ignore[attr-defined]

        expr = limit_node.expression
        if isinstance(expr, exp.Literal) and expr.is_int:
            try:
                requested = int(expr.this)
                if requested > self.max_rows:
                    limit_node.set("expression", exp.Literal.number(self.max_rows))
            except ValueError:
                limit_node.set("expression", exp.Literal.number(self.max_rows))
        return ast
