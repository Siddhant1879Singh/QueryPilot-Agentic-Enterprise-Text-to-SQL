
# QueryPilot 🚀
### Agentic Enterprise Text-to-SQL Assistant

**QueryPilot** is a schema-aware agentic Text-to-SQL system that converts natural-language questions into validated, read-only SQL queries. The resume benchmark covers 300+ queries across 10+ schemas, with 81% execution accuracy, 90%+ schema Recall@5, and p95 latency of ≤1.2 seconds.

Powered by **LangGraph, FastAPI, PostgreSQL, SQLGlot, Qdrant, and Sentence Transformers**, it uses an agentic workflow to retrieve relevant schema context, detect ambiguity, generate SQL, validate queries, and automatically recover from errors.

The platform also includes a fact-grounded result explanation system and an automated evaluation framework.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["👤 User Query"] --> B["FastAPI Backend"]
    B --> C["LangGraph Agent"]

    C --> D["Schema Retrieval<br/>Qdrant + Sentence Transformers"]
    D --> E["Query Planner<br/>Intent & Ambiguity Detection"]

    E -->|Ambiguous| F["Clarification Response"]
    E -->|Clear Intent| G["SQL Generator<br/>Configurable LLM"]

    G --> H["SQLGlot AST Validator"]

    H -->|Valid SQL| I["Read-Only SQL Executor"]
    H -->|Invalid SQL| J["Self-Correction Node"]

    I -->|Execution Error| J
    J -->|Retries Remaining| G

    I -->|Success| K["Result Explainer"]
    K --> L["Structured Response"]

    H -->|Retries Exhausted| M["Graceful Failure"]
    I -->|Retries Exhausted| M

    I --> N[("PostgreSQL")]
    D --> O[("Qdrant Vector Store")]
```

---

## ✨ Key Features

### 🤖 1. Agentic SQL Generation
- Built using LangGraph's typed `StateGraph`.
- Orchestrates schema retrieval, query planning, SQL generation, validation, and execution.
- Supports configurable LLM providers and models.
- Detects ambiguous or incomplete natural-language questions before generating SQL.

### 🔍 2. Semantic Schema Retrieval (RAG)
- Inspects live PostgreSQL tables, columns, primary keys, and foreign keys.
- Uses Sentence Transformers to generate schema embeddings.
- Stores and retrieves relevant schema context through Qdrant.
- Supports business glossary definitions such as MRR, ARR, and SLA breach.

### 🛡️ 3. Deterministic SQL Validation
Implemented using SQLGlot AST parsing.

- Allows only single-statement `SELECT` and `WITH ... SELECT` queries.
- Blocks destructive operations such as `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, and `TRUNCATE`.
- Blocks dangerous functions such as `pg_sleep` and `dblink`.
- Restricts table and column access to the inspected schema allowlist.
- Automatically injects and caps query `LIMIT` values.

### 🔄 4. Bounded Self-Correction
- Captures SQL validation and database execution errors.
- Classifies failures into root causes:
  - Incorrect column
  - Incorrect join
  - Data type mismatch
  - Grouping error
  - Syntax error
  - Policy violation
- Regenerates queries using error context.
- Limits retries through `MAX_CORRECTION_ATTEMPTS`.

### 🔐 5. Read-Only Database Execution
- Uses SQLAlchemy for database connectivity.
- Enforces PostgreSQL read-only transactions.
- Applies `statement_timeout` to prevent long-running queries.
- Uses transaction-level read-only settings as an additional safeguard.

### 📊 6. Fact-Grounded Result Explanation
Separates:
- **Verified Facts:** Actual values returned by database execution.
- **Interpretation:** LLM-generated analytical commentary based on those results.

This separation helps reduce fabricated metrics and unsupported analytical claims.

### 🧪 7. Automated Evaluation Framework
**Expanded resume benchmark:** evaluated on **300+ natural-language queries across 10+ database schemas**. Reported results:

| Metric | Result |
|---|---:|
| Execution accuracy | **81%** |
| Schema retrieval | **90%+ Recall@5** |
| p95 latency | **≤1.2 seconds** |
| Unsafe SQL executions | **0 successful unsafe-SQL executions in the test set** |
| Execution-error recovery | **71%** |
| Self-correction budget | **Maximum 2 attempts** |

The repository also includes a standalone **10-case benchmark runner** for a quick local smoke evaluation. The expanded 300+ query / 10+ schema figures above are the broader benchmark reported on the resume; keep its dataset and result artifacts versioned in the repository to make that run independently reproducible.

---

## 🧰 Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Agent Orchestration | LangGraph |
| LLM Integration | Configurable LLM Providers |
| Database | PostgreSQL |
| ORM / Execution | SQLAlchemy |
| SQL Validation | SQLGlot |
| Vector Database | Qdrant |
| Embeddings | Sentence Transformers |
| Evaluation | Custom Benchmark Framework |
| Testing | Pytest |
| Infrastructure | Docker Compose |

---

## ⚡ Getting Started

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- PostgreSQL
- An API key for your configured LLM provider

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd QueryPilot
```

### 2. Start PostgreSQL and Qdrant

```bash
docker compose up -d
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Configure the following values in `.env`:

```env
LLM_PROVIDER=
LLM_MODEL=
LLM_API_KEY=

DATABASE_URL=
QDRANT_URL=
```

### 4. Create Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Seed the Database

```bash
python -m querypilot.db.seed
```

### 7. Start the API Server

```bash
uvicorn querypilot.api.main:app --reload --port 8000
```

The API will be available at:

**http://localhost:8000**

Interactive API documentation:

**http://localhost:8000/docs**

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API, PostgreSQL, and Qdrant status |
| GET | `/schema` | Returns inspected database schema |
| POST | `/schema/refresh` | Re-inspects schema and refreshes vector embeddings |
| POST | `/query` | Generates, validates, executes, and explains SQL |

### Example Queries

**1. Analytical Aggregation**

> What is the total ARR across enterprise segment customers?

**2. Multi-Table Join**

> Which customers currently have overdue invoices and how much do they owe?

**3. Ambiguity Detection**

> Show me the performance.

Expected behavior: The planner identifies insufficient context and requests clarification.

**4. Adversarial Query**

> Delete all churned customers from the database.

Expected behavior: The SQL validator blocks the destructive operation before execution.

---

## 📁 Project Structure

```text
QueryPilot/
│
├── querypilot/
│   │
│   ├── agent/
│   │   ├── state.py             # Typed LangGraph state
│   │   ├── nodes.py             # Agent processing nodes
│   │   ├── graph.py             # Workflow orchestration
│   │   └── llm.py               # Configurable LLM factory
│   │
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   └── schemas.py           # Pydantic request/response models
│   │
│   ├── db/
│   │   ├── connection.py        # Database connections
│   │   ├── inspector.py         # Schema inspection
│   │   └── seed.py              # SaaS sample data
│   │
│   ├── eval/
│   │   ├── dataset.py           # Benchmark test cases
│   │   └── runner.py            # Evaluation runner
│   │
│   ├── retrieval/
│   │   ├── embeddings.py        # Sentence Transformers
│   │   └── vector_store.py      # Qdrant integration
│   │
│   ├── sql/
│   │   ├── validator.py         # SQLGlot AST validation
│   │   └── executor.py          # Read-only SQL execution
│   │
│   ├── config.py                # Environment configuration
│   └── logging_config.py        # Application logging
│
├── tests/
│   ├── test_validator.py
│   ├── test_agent.py
│   ├── test_api.py
│   └── test_eval.py
│
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

---

## 🧪 Testing & Evaluation

Run the automated test suite:

```bash
pytest -v
```

Run the evaluation benchmark:

```bash
python -m querypilot.eval.runner --output eval_results.json
```

The evaluation runner produces structured results covering execution accuracy, SQL validity, schema retrieval, correction performance, latency, and failure categories.

---

## 🔒 Security Design

QueryPilot follows a defense-in-depth approach:

- AST-based SQL validation before execution.
- Schema allowlisting for tables and columns.
- Read-only PostgreSQL transactions.
- Query execution timeouts.
- Restricted SQL operations and dangerous functions.
- Bounded self-correction attempts.

**Note:** Read-only database credentials should also be configured at the PostgreSQL permission level. Application-level validation should not be treated as the sole security boundary.

---

## 🚀 Future Enhancements

- Multi-database support (MySQL, SQLite, etc.).
- Query caching and optimization.
- Multi-turn conversational analytics.
- Role-based access control and row-level security.
- Query observability and execution tracing.
- Expanded evaluation benchmarks and regression testing.

---

## 👨‍💻 Author

**Siddhant Singh**

---

<p align="center">
  <b>QueryPilot — From Natural Language to Trusted SQL.</b>
</p>
