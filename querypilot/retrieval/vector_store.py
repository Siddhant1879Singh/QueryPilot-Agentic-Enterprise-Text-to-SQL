"""Qdrant vector store for indexing and retrieving schema metadata & business definitions."""

import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from querypilot.config import Settings, get_settings
from querypilot.db.inspector import BusinessDefinition, DatabaseSchema
from querypilot.retrieval.embeddings import (
    EmbeddingService,
    SentenceTransformerEmbeddingService,
)

logger = logging.getLogger(__name__)


class RetrievedSchemaItem(BaseModel):
    """Single semantic search hit from Qdrant."""

    kind: str  # "table" | "column" | "business_definition"
    score: float
    text: str
    table_name: str | None = None
    column_name: str | None = None
    term: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedContext(BaseModel):
    """Aggregated schema & glossary context retrieved for a user question."""

    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    business_definitions: list[BusinessDefinition] = Field(default_factory=list)
    items: list[RetrievedSchemaItem] = Field(default_factory=list)
    formatted_schema: str = ""
    formatted_definitions: str = ""


class SchemaVectorStore:
    """Manages schema & business glossary embeddings in Qdrant."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        client: QdrantClient | None = None,
        collection_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.collection_name = collection_name or cfg.qdrant_collection
        self.embedding_service: EmbeddingService = (
            embedding_service
            or SentenceTransformerEmbeddingService(model_name=cfg.embedding_model)
        )
        self.client = client or self._create_client(cfg)
        self._indexed = False

    @staticmethod
    def _create_client(cfg: Settings) -> QdrantClient:
        if cfg.qdrant_url.strip():
            logger.info("Connecting to Qdrant server at %s", cfg.qdrant_url)
            return QdrantClient(
                url=cfg.qdrant_url.strip(),
                api_key=cfg.qdrant_api_key.strip() or None,
            )
        logger.info("Using local Qdrant storage: %s", cfg.qdrant_path)
        return QdrantClient(path=cfg.qdrant_path)

    def check_health(self) -> bool:
        """Verify Qdrant client responsiveness."""
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.warning("Qdrant health check failed: %s", exc)
            return False

    def index_schema(self, schema: DatabaseSchema) -> int:
        """Embed and index tables, columns, and business definitions into Qdrant."""
        docs: list[tuple[str, str, dict[str, Any]]] = []

        for table in schema.tables:
            fk_text = "; ".join(
                f"{','.join(fk.constrained_columns)} -> {fk.referred_table}.{','.join(fk.referred_columns)}"
                for fk in table.foreign_keys
            )
            table_text = (
                f"Table {table.name}: {table.description} "
                f"Columns: {', '.join(table.column_names)}."
            )
            if fk_text:
                table_text += f" Foreign keys: {fk_text}."
            docs.append(
                (
                    f"table:{table.schema_name}.{table.name}",
                    table_text,
                    {
                        "kind": "table",
                        "table_name": table.name,
                        "schema_name": table.schema_name,
                        "text": table_text,
                    },
                )
            )

            for col in table.columns:
                col_text = f"{table.name}.{col.name} ({col.data_type}): {col.description}"
                docs.append(
                    (
                        f"column:{table.schema_name}.{table.name}.{col.name}",
                        col_text,
                        {
                            "kind": "column",
                            "table_name": table.name,
                            "column_name": f"{table.name}.{col.name}",
                            "text": col_text,
                        },
                    )
                )

        for biz in schema.business_definitions:
            biz_text = (
                f"Business term {biz.term}: {biz.definition} "
                f"Tables: {', '.join(biz.related_tables)}. "
                f"Columns: {', '.join(biz.related_columns)}."
            )
            if biz.sql_hint:
                biz_text += f" SQL hint: {biz.sql_hint}."
            docs.append(
                (
                    f"biz:{biz.term}",
                    biz_text,
                    {
                        "kind": "business_definition",
                        "term": biz.term,
                        "definition": biz.definition,
                        "related_tables": biz.related_tables,
                        "related_columns": biz.related_columns,
                        "sql_hint": biz.sql_hint,
                        "text": biz_text,
                    },
                )
            )

        if not docs:
            logger.warning("No schema documents found to index.")
            return 0

        vectors = self.embedding_service.embed_texts([d[1] for d in docs])
        dim = self.embedding_service.dimension

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id)),
                vector=vec,
                payload=payload,
            )
            for (doc_id, _, payload), vec in zip(docs, vectors)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        self._indexed = True
        logger.info(
            "Indexed %d schema/glossary documents into Qdrant collection '%s'",
            len(points),
            self.collection_name,
        )
        return len(points)

    def retrieve(
        self,
        query: str,
        schema: DatabaseSchema,
        top_k: int = 8,
    ) -> RetrievedContext:
        """Retrieve top-K relevant tables, columns, and business definitions."""
        if not self._indexed and not self.client.collection_exists(self.collection_name):
            self.index_schema(schema)

        query_vector = self.embedding_service.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        items: list[RetrievedSchemaItem] = []
        matched_tables: list[str] = []
        matched_columns: list[str] = []
        matched_defs: dict[str, BusinessDefinition] = {}

        def _add_table(name: str | None) -> None:
            if name and name not in matched_tables and schema.get_table(name) is not None:
                matched_tables.append(name)

        for hit in response.points:
            payload = hit.payload or {}
            kind = str(payload.get("kind", ""))
            text = str(payload.get("text", ""))
            table_name = payload.get("table_name")
            col_name = payload.get("column_name")
            term = payload.get("term")

            items.append(
                RetrievedSchemaItem(
                    kind=kind,
                    score=float(hit.score),
                    text=text,
                    table_name=table_name,
                    column_name=col_name,
                    term=term,
                    metadata=payload,
                )
            )

            if kind == "table":
                _add_table(table_name)
            elif kind == "column":
                _add_table(table_name)
                if col_name and col_name not in matched_columns:
                    matched_columns.append(col_name)
            elif kind == "business_definition" and term:
                for rel_tbl in payload.get("related_tables", []):
                    _add_table(rel_tbl)
                for rel_col in payload.get("related_columns", []):
                    if rel_col not in matched_columns:
                        matched_columns.append(rel_col)
                if term not in matched_defs:
                    matched_defs[term] = BusinessDefinition(
                        term=term,
                        definition=str(payload.get("definition", "")),
                        related_tables=list(payload.get("related_tables", [])),
                        related_columns=list(payload.get("related_columns", [])),
                        sql_hint=payload.get("sql_hint"),
                    )

        # Fallback: if retrieval returned no tables (e.g., empty), include all schema tables
        if not matched_tables and schema.tables:
            matched_tables = [t.name for t in schema.tables]

        formatted_schema = schema.format_for_prompt(table_names=matched_tables)
        formatted_defs = "\n".join(
            f"- {d.term}: {d.definition}"
            + (f" (SQL hint: {d.sql_hint})" if d.sql_hint else "")
            for d in matched_defs.values()
        )

        return RetrievedContext(
            tables=matched_tables,
            columns=matched_columns,
            business_definitions=list(matched_defs.values()),
            items=items,
            formatted_schema=formatted_schema,
            formatted_definitions=formatted_defs,
        )
