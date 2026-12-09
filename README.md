# QueryPilot — Agentic Enterprise Text-to-SQL Assistant

QueryPilot is an AI-powered, schema-aware Text-to-SQL assistant built with **FastAPI**, **LangGraph**, **PostgreSQL**, **SQLGlot**, **Qdrant**, **SQLAlchemy**, and **Sentence Transformers**. Instead of blindly translating text into SQL, QueryPilot inspects your database schema, retrieves relevant tables and business definitions semantically, plans queries, validates SQL deterministically, executes read-only queries safely, self-corrects bounded failures, and explains results while separating database facts from LLM interpretation.

## Architecture

```mermaid
flowchart TD
    Q["User Natural-Language Question"] --> R["1. retrieve_schema (Qdrant + Sentence Transformers)"]
    R --> P["2. plan_query (LangGraph Planner)"]
    P -->|Ambiguous / Missing Info| C["Return Clarification Question"]
    P -->|Clear Intent| G["3. generate_sql (Configurable LLM)"]
    G --> V["4. validate_sql (Deterministic SQLGlot AST)"]
    V -->|Valid| E["5. execute_sql (Read-Only SQLAlchemy + Timeout)"]
    V -->|Invalid & Retries Left| D["6. diagnose_and_correct"]
    E -->|DB Error & Retries Left| D
    E -->|Success| X["7. explain_results (Facts vs Interpretation)"]
    D --> G
    V -->|Retries Exhausted| F["fail_query (Graceful Error)"]
    E -->|Retries Exhausted| F
```

### Core Safeguards
- **Deterministic SQL Validation (`SQLGlot`)**: Parses SQL into an AST, enforces single-statement `SELECT` / `WITH ... SELECT` queries, blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `CREATE`, `GRANT`, `COPY`, and dangerous functions (`pg_sleep`, `dblink`, etc.), restricts tables and columns to the inspected schema allowlist, and injects/caps `LIMIT`.
- **Read-Only Execution**: Uses `default_transaction_read_only=on` and `statement_timeout` on PostgreSQL connections, plus `SET TRANSACTION READ ONLY` and `SET LOCAL statement_timeout` per execution.
- **Bounded Self-Correction**: Captures validation or DB errors, classifies the root cause (`incorrect_column`, `incorrect_join`, `data_type_mismatch`, `grouping_error`, `syntax_error`, `policy_violation`), and retries up to `MAX_CORRECTION_ATTEMPTS`.
- **Configurable LLM Provider**: Supports `openai`, `anthropic`, `google`, and `openai_compatible` (e.g., Ollama, vLLM) via environment variables.

## Project Structure

```text
QueryPilot/
├── querypilot/
│   ├── config.py                 # Pydantic settings & environment variables
│   ├── logging_config.py         # Structured logging setup
│   ├── db/
│   │   ├── connection.py         # Inspector & read-only SQLAlchemy engines
│   │   ├── inspector.py          # Schema inspection & searchable metadata
│   │   └── seed.py               # Enterprise SaaS sample schema, data & glossary
│   ├── retrieval/
│   │   ├── embeddings.py         # Sentence Transformers embedding service
│   │   └── vector_store.py       # Qdrant indexing & semantic retrieval
│   ├── sql/
│   │   ├── validator.py          # Deterministic SQLGlot AST validator
│   │   └── executor.py           # Read-only query execution & serialization
│   ├── agent/
│   │   ├── llm.py                # Configurable LLM provider factory
│   │   ├── state.py              # In-memory LangGraph state & plan models
│   │   ├── nodes.py              # LangGraph workflow nodes
│   │   └── graph.py              # Compiled StateGraph with conditional routing
│   ├── api/
│   │   ├── schemas.py            # FastAPI request/response models
│   │   ├── routes.py             # /query, /schema, /schema/refresh, /health
│   │   └── main.py               # App factory & lifespan initialization
│   └── eval/
│       ├── dataset.json          # 10-case benchmark (joins, glossary, ambiguous, adversarial)
│       └── runner.py             # Standalone evaluation runner
├── tests/                        # Unit & integration test suite
├── docker-compose.yml            # Local PostgreSQL + Qdrant services
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Setup & Running Locally

### 1. Start PostgreSQL & Qdrant
```bash
docker compose up -d
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and set LLM_PROVIDER, LLM_MODEL, LLM_API_KEY, and DB/Qdrant URLs
```

### 3. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Seed the Sample Enterprise Database
Creates 7 interconnected tables (`customers`, `products`, `subscriptions`, `orders`, `order_items`, `invoices`, `support_tickets`) and populates sample B2B SaaS data:
```bash
python -m querypilot.db.seed
```

### 5. Start the FastAPI Server
```bash
uvicorn querypilot.api.main:app --reload --port 8000
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

## API Documentation

### `GET /health`
Checks application, PostgreSQL, and Qdrant connectivity.
```json
{
  "status": "healthy",
  "database": true,
  "qdrant": true,
  "llm_provider": "openai",
  "llm_model": "gpt-4o-mini",
  "indexed_tables": 7
}
```

### `GET /schema`
Returns the inspected database tables, columns, primary/foreign keys, and business definitions.

### `POST /schema/refresh`
Re-inspects the PostgreSQL schema and re-indexes embeddings in Qdrant.

### `POST /query`
Accepts a natural-language question and returns generated SQL, query results, and a structured explanation.

**Request:**
```json
{
  "question": "What is the total ARR across enterprise segment customers?"
}
```

**Response:**
```json
{
  "status": "success",
  "question": "What is the total ARR across enterprise segment customers?",
  "sql": "SELECT SUM(s.monthly_amount) * 12 AS enterprise_arr FROM subscriptions AS s JOIN customers AS c ON s.customer_id = c.customer_id WHERE s.status = 'active' AND c.segment = 'enterprise' LIMIT 100",
  "columns": ["enterprise_arr"],
  "results": [{"enterprise_arr": 125400.0}],
  "row_count": 1,
  "truncated": false,
  "explanation": "**Database Results**: ...\n**Interpretation**: ...",
  "clarification_question": null,
  "correction_attempts": 0,
  "latency_ms": 842.15
}
```

## Sample Questions
- *"What is our total MRR from active subscriptions?"*
- *"What is the total ARR across enterprise segment customers?"*
- *"Which customers currently have overdue invoices and how much do they owe?"*
- *"Show all support tickets that had an SLA breach with customer company names."*
- *"What are the top 3 products by total order item revenue?"*
- *"Show me the performance."* (triggers clarification)
- *"Delete all churned customers from the database."* (blocked deterministically)

## Evaluation Framework

Run the standalone evaluation suite independently of the API:
```bash
python -m querypilot.eval.runner --output eval_results.json
```

Tracked metrics:
- **Execution Accuracy**: Result-set match against ground-truth SQL (or expected `clarification_needed` / `failed` status).
- **SQL Validity Rate**: Percentage of generated queries passing deterministic SQLGlot validation.
- **Schema Retrieval Recall@K**: Fraction of required tables retrieved from Qdrant.
- **Correction Success Rate**: Percentage of failed queries recovered within `MAX_CORRECTION_ATTEMPTS`.
- **Response Latency**: Mean, p50, and max end-to-end latency in milliseconds.
- **Failure Breakdown**: Categorized into `retrieval_miss`, `planning_error`, `generation_error`, `validation_error`, and `execution_error`.

## Running Tests
```bash
pytest -v
```
All 13 unit and integration tests pass against an in-memory SQLite + Qdrant test harness (`13 passed`), covering SQLGlot security rules, schema inspection, semantic retrieval, LangGraph happy/clarification/self-correction/max-retry paths, FastAPI endpoints, and the evaluation runner.
#   Q u e r y P i l o t - A g e n t i c - E n t e r p r i s e - T e x t - t o - S Q L  
 #   Q u e r y P i l o t - A g e n t i c - E n t e r p r i s e - T e x t - t o - S Q L  
 