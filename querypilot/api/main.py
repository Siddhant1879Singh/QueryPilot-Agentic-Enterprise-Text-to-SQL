"""FastAPI application factory and dependency container."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from sqlalchemy import Engine

from querypilot.agent.graph import build_querypilot_graph
from querypilot.agent.llm import BaseLLMClient, create_llm_client
from querypilot.agent.nodes import AgentNodes
from querypilot.api.routes import router
from querypilot.config import Settings, get_settings
from querypilot.db.connection import create_inspector_engine, create_readonly_engine
from querypilot.db.inspector import BusinessDefinition, DatabaseSchema, SchemaInspector
from querypilot.db.seed import DEFAULT_BUSINESS_DEFINITIONS
from querypilot.logging_config import setup_logging
from querypilot.retrieval.vector_store import SchemaVectorStore
from querypilot.sql.executor import QueryExecutor
from querypilot.sql.validator import SQLValidator

logger = logging.getLogger(__name__)


class AppContainer:
    """Holds initialized QueryPilot components for the FastAPI application."""

    def __init__(
        self,
        settings: Settings | None = None,
        inspector_engine: Engine | None = None,
        readonly_engine: Engine | None = None,
        vector_store: SchemaVectorStore | None = None,
        llm: BaseLLMClient | None = None,
        business_definitions: list[BusinessDefinition] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.inspector_engine = inspector_engine or create_inspector_engine(self.settings)
        self.readonly_engine = readonly_engine or create_readonly_engine(self.settings)
        self.business_definitions = (
            business_definitions
            if business_definitions is not None
            else list(DEFAULT_BUSINESS_DEFINITIONS)
        )
        self.vector_store = vector_store or SchemaVectorStore(settings=self.settings)
        self.llm = llm or create_llm_client(self.settings)

        self.schema: DatabaseSchema = DatabaseSchema()
        self.validator: SQLValidator | None = None
        self.executor = QueryExecutor(
            engine=self.readonly_engine,
            max_rows=self.settings.sql_max_rows,
            statement_timeout_ms=self.settings.sql_statement_timeout_ms,
        )
        self.graph = None

    def initialize(self) -> None:
        """Inspect schema, index embeddings in Qdrant, and compile LangGraph workflow."""
        self.refresh_schema()

    def refresh_schema(self) -> None:
        """Re-inspect DB schema, re-index Qdrant, and rebuild validator + graph."""
        inspector = SchemaInspector(
            engine=self.inspector_engine,
            approved_schemas=self.settings.approved_schema_list,
            business_definitions=self.business_definitions,
        )
        self.schema = inspector.inspect_schema()
        self.vector_store.index_schema(self.schema)
        self.validator = SQLValidator(
            schema=self.schema,
            max_rows=self.settings.sql_max_rows,
            approved_schemas=self.settings.approved_schema_list,
        )
        nodes = AgentNodes(
            schema=self.schema,
            vector_store=self.vector_store,
            validator=self.validator,
            executor=self.executor,
            llm=self.llm,
            settings=self.settings,
        )
        self.graph = build_querypilot_graph(nodes)
        logger.info("QueryPilot container initialized with %d tables.", len(self.schema.tables))


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = container.settings if container else get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_container = container or AppContainer(settings=settings)
        active_container.initialize()
        app.state.container = active_container
        yield

    app = FastAPI(
        title="QueryPilot",
        description="Agentic Enterprise Text-to-SQL Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
