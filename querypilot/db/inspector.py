"""PostgreSQL schema inspection and searchable metadata generation."""

import logging
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import Engine, inspect

logger = logging.getLogger(__name__)


class ColumnInfo(BaseModel):
    """Metadata for a single database column."""

    name: str
    data_type: str
    nullable: bool = True
    is_primary_key: bool = False
    default: str | None = None
    comment: str | None = None
    description: str = ""


class ForeignKeyInfo(BaseModel):
    """Foreign key relationship between two tables."""

    constrained_columns: list[str]
    referred_schema: str | None = None
    referred_table: str
    referred_columns: list[str]


class TableInfo(BaseModel):
    """Metadata for a database table including columns and relationships."""

    schema_name: str = "public"
    name: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)
    comment: str | None = None
    description: str = ""

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


class BusinessDefinition(BaseModel):
    """Domain/business glossary entry mapped to schema concepts."""

    term: str
    definition: str
    related_tables: list[str] = Field(default_factory=list)
    related_columns: list[str] = Field(default_factory=list)
    sql_hint: str | None = None


class DatabaseSchema(BaseModel):
    """Complete inspected schema + business glossary."""

    tables: list[TableInfo] = Field(default_factory=list)
    business_definitions: list[BusinessDefinition] = Field(default_factory=list)

    def get_table(self, table_name: str) -> TableInfo | None:
        """Look up a table by name (case-insensitive)."""
        target = table_name.lower()
        for table in self.tables:
            if table.name.lower() == target:
                return table
        return None

    def allowed_tables(self) -> set[str]:
        """Return set of lowercase approved table names."""
        return {t.name.lower() for t in self.tables}

    def allowed_columns_by_table(self) -> dict[str, set[str]]:
        """Return mapping of lowercase table name -> set of lowercase column names."""
        return {
            t.name.lower(): {c.name.lower() for c in t.columns}
            for t in self.tables
        }

    def format_for_prompt(self, table_names: list[str] | None = None) -> str:
        """Render selected (or all) tables as a concise DDL-like prompt context."""
        selected = (
            [t for t in self.tables if t.name.lower() in {n.lower() for n in table_names}]
            if table_names
            else self.tables
        )
        blocks: list[str] = []
        for table in selected:
            lines = [f"TABLE {table.name} ({table.description or 'database table'}):"]
            for col in table.columns:
                flags = []
                if col.is_primary_key:
                    flags.append("PK")
                if not col.nullable:
                    flags.append("NOT NULL")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                desc = f" -- {col.comment}" if col.comment else ""
                lines.append(f"  - {col.name} ({col.data_type}){flag_str}{desc}")
            for fk in table.foreign_keys:
                src = ", ".join(fk.constrained_columns)
                dst = ", ".join(fk.referred_columns)
                lines.append(f"  FK: ({src}) -> {fk.referred_table}({dst})")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)


class SchemaInspector:
    """Inspects a SQL database and builds searchable schema metadata."""

    def __init__(
        self,
        engine: Engine,
        approved_schemas: list[str] | None = None,
        business_definitions: list[BusinessDefinition] | None = None,
    ) -> None:
        self.engine = engine
        self.approved_schemas = approved_schemas or ["public"]
        self.business_definitions = business_definitions or []

    def inspect_schema(self) -> DatabaseSchema:
        """Inspect tables, columns, PKs, and FKs across approved schemas."""
        inspector = inspect(self.engine)
        tables: list[TableInfo] = []

        # SQLite uses 'main' or None; PostgreSQL uses 'public' etc.
        dialect_name = self.engine.dialect.name
        schemas_to_inspect: list[str | None] = (
            [None] if dialect_name == "sqlite" else list(self.approved_schemas)
        )

        for schema_name in schemas_to_inspect:
            table_names = inspector.get_table_names(schema=schema_name)
            for table_name in sorted(table_names):
                pk_constraint = inspector.get_pk_constraint(table_name, schema=schema_name)
                pk_cols = set(pk_constraint.get("constrained_columns") or [])

                fk_infos: list[ForeignKeyInfo] = []
                fk_map: dict[str, str] = {}
                for fk in inspector.get_foreign_keys(table_name, schema=schema_name):
                    constrained = fk.get("constrained_columns") or []
                    referred_table = fk.get("referred_table") or ""
                    referred_cols = fk.get("referred_columns") or []
                    fk_infos.append(
                        ForeignKeyInfo(
                            constrained_columns=constrained,
                            referred_schema=fk.get("referred_schema"),
                            referred_table=referred_table,
                            referred_columns=referred_cols,
                        )
                    )
                    for src_col, dst_col in zip(constrained, referred_cols):
                        fk_map[src_col] = f"{referred_table}.{dst_col}"

                table_comment = self._safe_table_comment(inspector, table_name, schema_name)
                raw_columns = inspector.get_columns(table_name, schema=schema_name)
                columns: list[ColumnInfo] = []
                for col in raw_columns:
                    col_name = col["name"]
                    col_type = str(col["type"])
                    is_pk = col_name in pk_cols
                    comment = col.get("comment")
                    col_desc = self._build_column_description(
                        table_name=table_name,
                        col_name=col_name,
                        col_type=col_type,
                        is_pk=is_pk,
                        fk_target=fk_map.get(col_name),
                        comment=comment,
                    )
                    columns.append(
                        ColumnInfo(
                            name=col_name,
                            data_type=col_type,
                            nullable=bool(col.get("nullable", True)),
                            is_primary_key=is_pk,
                            default=str(col["default"]) if col.get("default") is not None else None,
                            comment=comment,
                            description=col_desc,
                        )
                    )

                table_desc = self._build_table_description(
                    table_name=table_name,
                    columns=columns,
                    foreign_keys=fk_infos,
                    comment=table_comment,
                )

                tables.append(
                    TableInfo(
                        schema_name=schema_name or "public",
                        name=table_name,
                        columns=columns,
                        primary_keys=sorted(pk_cols),
                        foreign_keys=fk_infos,
                        comment=table_comment,
                        description=table_desc,
                    )
                )

        logger.info("Inspected %d tables from %s database", len(tables), dialect_name)
        return DatabaseSchema(
            tables=tables,
            business_definitions=list(self.business_definitions),
        )

    @staticmethod
    def _safe_table_comment(
        inspector: Any, table_name: str, schema_name: str | None
    ) -> str | None:
        try:
            info = inspector.get_table_comment(table_name, schema=schema_name)
            return info.get("text") if isinstance(info, dict) else None
        except NotImplementedError:
            return None

    @staticmethod
    def _build_table_description(
        table_name: str,
        columns: list[ColumnInfo],
        foreign_keys: list[ForeignKeyInfo],
        comment: str | None,
    ) -> str:
        col_list = ", ".join(c.name for c in columns)
        fk_parts = [
            f"{','.join(fk.constrained_columns)} -> {fk.referred_table}.{','.join(fk.referred_columns)}"
            for fk in foreign_keys
        ]
        parts = [f"Table '{table_name}'"]
        if comment:
            parts.append(f"({comment})")
        parts.append(f"with columns: {col_list}.")
        if fk_parts:
            parts.append(f"Relationships: {'; '.join(fk_parts)}.")
        return " ".join(parts)

    @staticmethod
    def _build_column_description(
        table_name: str,
        col_name: str,
        col_type: str,
        is_pk: bool,
        fk_target: str | None,
        comment: str | None,
    ) -> str:
        parts = [f"Column '{table_name}.{col_name}' of type {col_type}"]
        if is_pk:
            parts.append("(primary key)")
        if fk_target:
            parts.append(f"(foreign key referencing {fk_target})")
        if comment:
            parts.append(f"- {comment}")
        return " ".join(parts)
