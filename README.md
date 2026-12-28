# AgentFlow — Multi-Agent Orchestration Framework

[![CI](https://github.com/sachinrawat6264384464/Multi-agent_orchestration_framework/actions/workflows/ci.yml/badge.svg)](https://github.com/sachinrawat6264384464/Multi-agent_orchestration_framework/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AgentFlow** is a production-ready, open-source Python multi-agent orchestration framework built with **LangGraph**, **LangChain Core**, **FastAPI**, **Pydantic v2**, and **PostgreSQL**.

> **Backend & Python Framework Only** — AgentFlow is packaged as a reusable Python library and FastAPI REST service with zero frontend or UI components.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Architecture & Workflow](#architecture--workflow)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Step-by-Step Installation & Local Setup](#step-by-step-installation--local-setup)
- [Configuration Reference](#configuration-reference)
- [Agent Access & Credentials Setup](#agent-access--credentials-setup)
- [Running Without Any API Key (Offline Demo)](#running-without-any-api-key-offline-demo)
- [Python Library Usage](#python-library-usage)
- [Running the FastAPI Server & Database Migrations](#running-the-fastapi-server--database-migrations)
- [REST API Reference & Walkthrough](#rest-api-reference--walkthrough)
- [Custom Agents & Custom Tools](#custom-agents--custom-tools)
- [Memory Architecture](#memory-architecture)
- [Error Handling & Reliability](#error-handling--reliability)
- [Security Controls](#security-controls)
- [Testing & Quality Checks](#testing--quality-checks)
- [Docker & Production Deployment](#docker--production-deployment)
- [Troubleshooting](#troubleshooting)
- [Contributing & License](#contributing--license)

---

## Problem Statement

Building reliable multi-agent AI systems in production requires more than looping over a single LLM prompt:
- Complex tasks must be decomposed into dependency-aware subtasks and executed in parallel where dependencies allow.
- Agent outputs must be schema-validated, evaluated against explicit quality criteria, and revised automatically when incomplete.
- Long-running workflows need durable PostgreSQL checkpoints so interrupted or failed runs survive process restarts.
- Untrusted documents, code generation, and multi-tenant API access require strict security boundaries and human-in-the-loop approvals.

AgentFlow combines a typed LangGraph orchestration engine, specialized agents, PostgreSQL persistence, layered memory, permissioned tools, and an authenticated FastAPI backend into one modular framework.

---

## Key Features

- **4 Core Specialized Agents + 3 Communication Automation Agents + Extensible Base**:
  - `PlannerAgent`: Intent analysis, task decomposition, dependency DAG validation, priority assignment.
  - `ResearcherAgent`: Tool-assisted retrieval, document analysis, evidence-grounded reports (no fabricated citations).
  - `DeveloperAgent`: Architecture analysis, implementation planning, code generation with explicit approval gates (never auto-executes generated code).
  - `ReviewerAgent`: Configurable `EvaluationCriteria`, scoring, issue detection, and revision/approval decisions.
  - `GmailAgent`, `WhatsAppAgent`, and `AutomationDispatcherAgent`: Automated multi-channel routing, parallel drafting, human approval gate, and pluggable delivery inside a dedicated LangGraph Subgraph (`build_communication_subgraph`).
- **LangGraph Orchestration Engine**: Typed `AgentState` with parallel-safe reducers, dependency-wave `Send` fan-out, conditional routing, review loops, bounded failure recovery, and human-in-the-loop `interrupt` / `Command(resume=...)`.
- **PostgreSQL Persistence & Checkpointing**: Async SQLAlchemy 2.0, Alembic migrations, repository layer, and `DatabaseCheckpointer` implementing LangGraph `BaseCheckpointSaver`.
- **Layered Memory Architecture**: Short-term workflow context, long-term reusable knowledge, agent-namespaced memory (`planner_memory`, `researcher_memory`, `developer_memory`, `reviewer_memory`), and approved shared memory with automatic secret redaction.
- **Extensible Tool Registry & MCP Adapter**: Permissioned `ToolRegistry`, input/output validation, timeouts, retries, 5 built-in tools (`CalculatorTool`, `WebSearchTool`, `DocumentReaderTool`, `FileReaderTool`, `PythonAnalysisTool`), and `MCPToolAdapter`.
- **Deterministic Agent Communication**: Validated `AgentMessage` protocol routed without unnecessary LLM calls and persisted to PostgreSQL.
- **Production FastAPI Backend**: Versioned `/api/v1` endpoints, JWT + Argon2 auth, RBAC, IDOR ownership checks, pagination, rate limiting, and request body size limits.
- **Reliability & Observability**: `ExecutionEngine` (sync/async execution, exponential backoff, idempotency, in-memory or Redis locks, graceful cancellation, optional ARQ worker), `structlog` JSON logging with correlation IDs, `MetricsRegistry`, and optional LangSmith tracing.

---

## Architecture & Workflow

```mermaid
flowchart TB
    Client["Python SDK / REST Client"] --> API["FastAPI Backend (/api/v1)"]
    Client --> Facade["AgentFlow Python Facade"]
    API --> Service["WorkflowService"]
    Service --> Facade

    Facade --> Engine["ExecutionEngine (Locks, Retries, Timeouts)"]
    Facade --> Graph["LangGraph StateGraph"]

    Graph --> Planner["PlannerAgent"]
    Graph --> Researcher["ResearcherAgent"]
    Graph --> Developer["DeveloperAgent"]
    Graph --> Reviewer["ReviewerAgent"]

    Planner & Researcher & Developer & Reviewer --> LLM["LangChain BaseChatModel (Provider-Independent)"]
    Researcher & Developer & Reviewer --> Tools["ToolRegistry + Built-ins + MCPToolAdapter"]
    Facade --> Memory["MemoryManager (Short/Long/Agent/Shared)"]
    Facade --> Comms["CommunicationManager"]

    Graph --> CP["DatabaseCheckpointer"]
    Service --> Repos["SQLAlchemy 2.0 Repositories"]
    Memory --> DB[("PostgreSQL")]
    CP --> DB
    Repos --> DB
    Engine -. "Optional" .-> Redis[("Redis / ARQ")]
```

### Orchestration State Graph

```mermaid
flowchart TD
    A["OBSERVE"] --> B["UNDERSTAND"]
    B --> C["PLAN"]
    C --> D["VALIDATE PLAN"]
    D -- "Valid" --> E["SELECT AGENTS"]
    D -- "Invalid" --> R["RECOVERY"]
    E --> F["DELEGATE TASKS"]
    F -- "Parallel Send" --> G["EXECUTE AGENTS"]
    G --> H["COLLECT RESULTS"]
    H -- "Next Dependency Wave" --> E
    H -- "Approval Needed" --> W["WAIT FOR HUMAN"]
    H -- "Error" --> R
    H -- "All Subtasks Done" --> I["REVIEW RESULTS"]
    I -- "Approved" --> Z["FINALIZE"]
    I -- "Rejected (Within Budget)" --> C
    I -- "Approval Needed" --> W
    I -- "Error" --> R
    W -- "Approved" --> E
    W -- "Rejected" --> Z
    R -- "Retryable" --> C
    R -- "Exhausted" --> Z
```

### Communication Automation Subgraph (Gmail + WhatsApp + Dispatcher)

Subtasks assigned to `"dispatcher"` or `"communication_automation"` are routed automatically by the parent `StateGraph` into a nested LangGraph Subgraph ([subgraphs.py](file:///d:/Multi-agent_orchestration/src/agentflow/orchestration/subgraphs.py)):

```mermaid
flowchart TD
    S["START"] --> DA["dispatch_analyze (AutomationDispatcherAgent)"]
    DA -- "Parallel Send" --> PG["prepare_gmail (GmailAgent)"]
    DA -- "Parallel Send" --> PW["prepare_whatsapp (WhatsAppAgent)"]
    PG --> AG["aggregate_drafts"]
    PW --> AG
    AG -- "Drafts Ready" --> AP["approve_dispatch (Human Interrupt)"]
    AP -- "Approved" --> SC["send_channels (gmail_send + whatsapp_send)"]
    AP -- "Rejected" --> FC["finalize_communication"]
    SC --> FC --> E["END"]
```

Try the offline communication subgraph example directly:

```bash
python examples/communication_subgraph.py
```

---

## Project Structure

```text
Multi-agent_orchestration_framework/
├── src/agentflow/
│   ├── agents/             # BaseAgent, Planner, Researcher, Developer, Reviewer, schemas
│   ├── api/                # FastAPI app, dependencies, middleware, routes, schemas, services
│   ├── communication/      # AgentMessage protocol & CommunicationManager
│   ├── config/             # Environment-driven AgentFlowSettings
│   ├── database/           # Async SQLAlchemy 2.0 models, repositories, DatabaseCheckpointer
│   ├── exceptions/         # ErrorCode enum & AgentFlowError hierarchy
│   ├── integrations/       # Provider-independent LLM, LangSmith, MCP adapter, ARQ worker
│   ├── memory/             # Short-term, long-term, agent, shared memory & MemoryManager
│   ├── observability/      # structlog secret-redacting logging, contextvars, MetricsRegistry
│   ├── orchestration/      # AgentState, nodes, routing, graph, execution engine, AgentFlow
│   ├── security/           # Argon2 + JWT auth, RBAC/IDOR checks, prompt-injection fencing
│   └── tools/              # BaseTool, ToolRegistry, and 5 built-in tools
├── alembic/                # Alembic async migration environment & initial schema migration
├── tests/
│   ├── unit/               # Isolated unit tests for all layers
│   ├── integration/        # DB persistence, checkpoint recovery, memory, tools, comms
│   ├── api/                # FastAPI HTTP, JWT, RBAC, IDOR, approval, cancel tests
│   └── e2e/                # Full multi-agent orchestration end-to-end tests
├── examples/               # Runnable offline/online quickstart & custom agent/tool examples
├── docs/                   # Architectural decision documentation
├── scripts/                # Container entrypoint script
├── .github/workflows/      # GitHub Actions CI pipeline
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── alembic.ini
```

---

## Technology Stack

- **Core**: Python 3.11+, LangGraph, LangChain Core, FastAPI, Pydantic v2, PostgreSQL, SQLAlchemy 2.0 (async), Alembic, Psycopg 3
- **Reliability & Security**: Tenacity, Argon2 (`argon2-cffi`), PyJWT, optional Redis + ARQ
- **Observability**: Structlog, optional LangSmith
- **Quality & Packaging**: Pytest, pytest-asyncio, HTTPX, Ruff, MyPy, Hatchling (`pyproject.toml`)

---

## Prerequisites

- **Python**: `3.11` or newer (tested on Python `3.12`)
- **Git**: For cloning the repository
- **PostgreSQL 14+**: Required for persistent API/production runs (or use Docker Compose)
- **Docker & Docker Compose** *(optional)*: Easiest way to run PostgreSQL, API, and optional Redis together
- **LLM Provider API Key** *(optional for tests/demos, required for live LLM inference)*: e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, or a local `Ollama` server

---

## Step-by-Step Installation & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sachinrawat6264384464/Multi-agent_orchestration_framework.git
cd Multi-agent_orchestration_framework
```

### 2. Create & Activate a Virtual Environment

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install AgentFlow

```bash
# Core library + FastAPI backend
pip install -e .

# Recommended for development (adds pytest, ruff, mypy, httpx, aiosqlite, redis, arq)
pip install -e ".[dev,redis]"

# Install LLM provider integrations you plan to use (OpenAI, Anthropic, Ollama)
pip install -e ".[providers]"
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and edit values for your environment:

**Linux / macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Update `.env` with your provider key (example for OpenAI) and a strong JWT secret:
```env
AGENTFLOW_MODEL_PROVIDER=openai
AGENTFLOW_MODEL_NAME=gpt-4o-mini
OPENAI_API_KEY=your-openai-api-key-here
AGENTFLOW_DATABASE_URL=postgresql+psycopg://agentflow:agentflow@localhost:5432/agentflow
AGENTFLOW_JWT_SECRET_KEY=replace-with-a-random-secret-at-least-32-characters-long
```

---

## Configuration Reference

All settings use the `AGENTFLOW_` prefix via `pydantic-settings` ([settings.py](file:///d:/Multi-agent_orchestration/src/agentflow/config/settings.py)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AGENTFLOW_ENV` | `development` | `development`, `testing`, `staging`, or `production` |
| `AGENTFLOW_APP_NAME` | `AgentFlow` | Application title |
| `AGENTFLOW_API_PREFIX` | `/api/v1` | REST API route prefix |
| `AGENTFLOW_MODEL_PROVIDER` | `openai` | `openai`, `anthropic`, `ollama`, `google_genai` |
| `AGENTFLOW_MODEL_NAME` | `gpt-4o-mini` | Model identifier for the chosen provider |
| `AGENTFLOW_MODEL_TEMPERATURE` | `0.2` | Sampling temperature (`0.0` to `2.0`) |
| `AGENTFLOW_MODEL_MAX_TOKENS` | `2048` | Max completion tokens |
| `AGENTFLOW_MODEL_TIMEOUT_SECONDS` | `60.0` | Timeout per LLM request |
| `AGENTFLOW_DATABASE_URL` | `postgresql+psycopg://...` | Async SQLAlchemy DSN |
| `AGENTFLOW_DB_POOL_SIZE` | `10` | SQLAlchemy connection pool size |
| `AGENTFLOW_DB_MAX_OVERFLOW` | `20` | Max overflow connections |
| `AGENTFLOW_REDIS_URL` | *(unset)* | Optional Redis DSN for distributed locks / ARQ |
| `AGENTFLOW_ENABLE_REDIS_WORKER` | `false` | Enable optional Redis/ARQ background worker |
| `AGENTFLOW_MAX_ITERATIONS` | `15` | Max review-revision loop iterations |
| `AGENTFLOW_RECURSION_LIMIT` | `40` | LangGraph recursion guard |
| `AGENTFLOW_MAX_RETRIES` | `3` | Max transient retry attempts |
| `AGENTFLOW_TASK_TIMEOUT_SECONDS` | `300.0` | Workflow execution timeout |
| `AGENTFLOW_AGENT_TIMEOUT_SECONDS` | `90.0` | Per-agent execution timeout |
| `AGENTFLOW_JWT_SECRET_KEY` | *(dev placeholder)* | Signing secret (enforced `>= 32` chars in `production`) |
| `AGENTFLOW_RATE_LIMIT_PER_MINUTE` | `120` | Per-IP sliding-window API rate limit |
| `AGENTFLOW_MAX_REQUEST_BODY_BYTES` | `1048576` | Max request payload size (1 MiB) |
| `AGENTFLOW_ALLOW_CODE_EXECUTION` | `false` | Keeps `PythonAnalysisTool` execution disabled by default |
| `AGENTFLOW_REQUIRE_APPROVAL_FOR_CODE_EXECUTION` | `true` | Pauses for human approval on code proposals |
| `AGENTFLOW_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `AGENTFLOW_LOG_FORMAT` | `json` | `json` or `console` |
| `AGENTFLOW_LANGSMITH_ENABLED` | `false` | Enable optional LangSmith tracing |
| `AGENTFLOW_LANGSMITH_API_KEY` | *(unset)* | Optional LangSmith API key |
| `AGENTFLOW_GMAIL_ADDRESS` | *(unset)* | Gmail sender email for `GmailAgent` (`dry_run` if unset) |
| `AGENTFLOW_GMAIL_APP_PASSWORD` | *(unset)* | 16-char Google App Password for Gmail SMTP |
| `AGENTFLOW_GMAIL_SMTP_HOST` | `smtp.gmail.com` | SMTP server host |
| `AGENTFLOW_GMAIL_SMTP_PORT` | `465` | SMTP SSL port |
| `AGENTFLOW_WHATSAPP_TOKEN` | *(unset)* | Meta WhatsApp Cloud API Bearer token (`dry_run` if unset) |
| `AGENTFLOW_WHATSAPP_PHONE_ID` | *(unset)* | Meta WhatsApp Business Phone Number ID |

> Provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OLLAMA_BASE_URL`) and channel credentials (`AGENTFLOW_GMAIL_APP_PASSWORD`, `AGENTFLOW_WHATSAPP_TOKEN`) are read from environment variables and are never hardcoded, logged, or saved in memory.

---

## Agent Access & Credentials Setup

Each agent in AgentFlow needs specific environment variables or tool backends to access live external services. Without them, offline tests and `dry_run` modes still work safely.

### 1. LLM Access (Required for All Agents)
`PlannerAgent`, `ResearcherAgent`, `DeveloperAgent`, `ReviewerAgent`, `GmailAgent`, `WhatsAppAgent`, and `AutomationDispatcherAgent` all share the configured LangChain model:

```bash
pip install -e ".[providers]"
```

Set one provider in `.env`:
- **OpenAI**: `AGENTFLOW_MODEL_PROVIDER=openai`, `AGENTFLOW_MODEL_NAME=gpt-4o-mini`, `OPENAI_API_KEY=sk-...`
- **Anthropic**: `AGENTFLOW_MODEL_PROVIDER=anthropic`, `AGENTFLOW_MODEL_NAME=claude-3-5-sonnet-latest`, `ANTHROPIC_API_KEY=sk-ant-...`
- **Local Ollama**: `AGENTFLOW_MODEL_PROVIDER=ollama`, `AGENTFLOW_MODEL_NAME=llama3.1`, `OLLAMA_BASE_URL=http://localhost:11434`

### 2. Gmail Agent Access (`GmailAgent` / `gmail_send`)
1. Turn on **2-Step Verification** in your Google Account security settings.
2. Generate a **16-character App Password** at `https://myaccount.google.com/apppasswords`.
3. Add these to `.env`:
   ```env
   AGENTFLOW_GMAIL_ADDRESS=yourname@gmail.com
   AGENTFLOW_GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
   AGENTFLOW_GMAIL_SMTP_HOST=smtp.gmail.com
   AGENTFLOW_GMAIL_SMTP_PORT=465
   ```
4. Even with credentials set, `GmailTool` (`requires_approval=True`) pauses inside the Communication Subgraph for human approval before sending.

### 3. WhatsApp Agent Access (`WhatsAppAgent` / `whatsapp_send`)
1. Create an app on `https://developers.facebook.com/` and enable the **WhatsApp** product.
2. In **WhatsApp > API Setup**, copy your **Phone Number ID** and generate an **Access Token** (use a permanent System User token in production).
3. Add these to `.env`:
   ```env
   AGENTFLOW_WHATSAPP_TOKEN=EAA...
   AGENTFLOW_WHATSAPP_PHONE_ID=123456789012345
   ```
4. Like Gmail, `WhatsAppTool` (`requires_approval=True`) requires human approval in the subgraph before sending live messages.

### 4. Researcher Web Search Access (`ResearcherAgent` / `web_search`)
By default, `WebSearchTool` uses `NullSearchBackend` so it never fabricates search results. To give `ResearcherAgent` live search access, pass a custom `SearchBackend` implementation (e.g., Tavily, Serper, or internal search API):

```python
from agentflow.tools import WebSearchTool

framework.register_tool(WebSearchTool(backend=YourLiveSearchBackend()), overwrite=True)
```

### 5. Developer & File Access (`DeveloperAgent` / `FileReaderTool` / `PythonAnalysisTool`)
- `FileReaderTool` only reads files inside its configured `allowed_root` directory (path traversal outside root is blocked).
- `PythonAnalysisTool` runs static AST inspection only (`AGENTFLOW_ALLOW_CODE_EXECUTION=false` by default).
- `AGENTFLOW_REQUIRE_APPROVAL_FOR_CODE_EXECUTION=true` ensures code proposals pause for human review before downstream actions.

---

## Running Without Any API Key (Offline Demo)

You can run all three example scripts immediately after installation—they automatically use a deterministic local model and dry-run channel adapters if no API keys are set:

```bash
python examples/quickstart.py
python examples/custom_agent_and_tool.py
python examples/communication_subgraph.py
```

---

## Python Library Usage

### Asynchronous Execution (Recommended)

```python
import asyncio
from agentflow import AgentFlow, ExecutionStatus

async def main() -> None:
    framework = AgentFlow(
        model_provider="openai",
        model_name="gpt-4o-mini",
        database_url="postgresql+psycopg://agentflow:agentflow@localhost:5432/agentflow",
    )

    result = await framework.run(
        "Research LangGraph checkpointing and prepare a technical implementation report"
    )
    print("Status:", result.status)
    print("Output:", result.final_response)

    # If paused for human approval:
    if result.status == ExecutionStatus.WAITING_FOR_APPROVAL:
        resumed = await framework.resume(
            result.workflow_id,
            resume_payload={"approved": True},
        )
        print("Resumed Status:", resumed.status)

asyncio.run(main())
```

### Synchronous Execution

```python
from agentflow import AgentFlow

framework = AgentFlow(model_provider="openai", model_name="gpt-4o-mini")
result = framework.run_sync("Summarize the CAP theorem for distributed databases")
print(result.final_response)
```

### With Persistent PostgreSQL Checkpointing

```python
from agentflow import AgentFlow
from agentflow.database import DatabaseCheckpointer, DatabaseManager

db = DatabaseManager("postgresql+psycopg://agentflow:agentflow@localhost:5432/agentflow")
framework = AgentFlow(
    model_provider="openai",
    model_name="gpt-4o-mini",
    checkpointer=DatabaseCheckpointer(db),
)
```

---

## Running the FastAPI Server & Database Migrations

### Option A: Local Python + PostgreSQL

1. Start a PostgreSQL database (for example, using Docker just for Postgres):
   ```bash
   docker compose up -d postgres
   ```
2. Run Alembic database migrations:
   ```bash
   alembic upgrade head
   ```
3. Start the FastAPI server:
   ```bash
   uvicorn agentflow.api.main:create_app --factory --host 0.0.0.0 --port 8000 --reload
   ```
4. Open the interactive OpenAPI docs at `http://localhost:8000/docs`.

### Option B: Full Docker Stack

See [Docker & Production Deployment](#docker--production-deployment) below to start PostgreSQL + migrations + API in one command.

---

## REST API Reference & Walkthrough

### Endpoint Reference (`/api/v1`)

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/auth/register` | Public | Register a new user (Argon2 password hash) |
| `POST` | `/api/v1/auth/login` | Public | Authenticate and receive JWT bearer token |
| `GET` | `/api/v1/auth/me` | Bearer | Return authenticated user profile |
| `POST` | `/api/v1/workflows` | Bearer | Create and execute a workflow (`idempotency_key` supported) |
| `GET` | `/api/v1/workflows` | Bearer | List workflows (`page`, `page_size`, `status` filters) |
| `GET` | `/api/v1/workflows/{workflow_id}` | Bearer | Get workflow details (ownership verified) |
| `POST` | `/api/v1/workflows/{workflow_id}/resume` | Bearer | Resume an interrupted workflow |
| `POST` | `/api/v1/workflows/{workflow_id}/cancel` | Bearer | Safely cancel an active workflow |
| `GET` | `/api/v1/workflows/{workflow_id}/events` | Bearer | Retrieve ordered workflow lifecycle events |
| `GET` | `/api/v1/agents` | Bearer | List registered agents |
| `GET` | `/api/v1/agents/{agent_id}` | Bearer | Get metadata for a specific agent |
| `POST` | `/api/v1/approvals/{approval_id}` | Bearer | Approve or reject a pending human approval request |
| `GET` | `/api/v1/health` | Public | Liveness check |
| `GET` | `/api/v1/ready` | Public | Readiness check (verifies PostgreSQL connectivity) |

### Step-by-Step API Walkthrough (`curl`)

```bash
# 1. Check health & DB readiness
curl http://localhost:8000/api/v1/health
curl http://localhost:8000/api/v1/ready

# 2. Register a user and log in to obtain a JWT token
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","email":"alice@example.com","password":"StrongPassword123!"}'

TOKEN=$(curl -s -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"StrongPassword123!"}' | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# 3. Create and run a workflow
curl -X POST http://localhost:8000/api/v1/workflows \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user_input":"Research FastAPI async patterns and design an API","idempotency_key":"req-001"}'

# 4. If status is "waiting_for_approval", approve using the returned pending_approval_id
curl -X POST http://localhost:8000/api/v1/approvals/<APPROVAL_ID> \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"approved":true,"note":"Reviewed and approved"}'

# 5. Inspect workflow events
curl -H "Authorization: Bearer $TOKEN" \
  http://localhost:8000/api/v1/workflows/<WORKFLOW_ID>/events
```

---

## Custom Agents & Custom Tools

### Creating & Registering a Custom Agent

```python
from pydantic import BaseModel
from agentflow.agents import AgentExecutionContext, AgentRole, BaseAgent

class SummaryOutput(BaseModel):
    summary: str

class SummaryAgent(BaseAgent):
    name = "summarizer"
    role = AgentRole.CUSTOM
    description = "Summarizes multi-agent deliverables."
    allowed_tools = ("calculator",)

    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        return SummaryOutput(summary=f"Synthesized output for: {context.instruction}")

framework.register_agent(SummaryAgent())
```

### Creating & Registering a Custom Tool

```python
from pydantic import BaseModel, Field
from agentflow.tools import BaseTool

class WordCountInput(BaseModel):
    text: str = Field(min_length=1)

class WordCountOutput(BaseModel):
    word_count: int

class WordCountTool(BaseTool[WordCountInput, WordCountOutput]):
    name = "word_count"
    description = "Counts words in supplied text."
    input_schema = WordCountInput
    output_schema = WordCountOutput
    allowed_roles = ("researcher", "custom")

    async def run(self, validated_input: WordCountInput) -> WordCountOutput:
        return WordCountOutput(word_count=len(validated_input.text.split()))

framework.register_tool(WordCountTool())
```

Built-in tools automatically registered on `AgentFlow`:
- `calculator`: Safe AST-based math evaluator (no `eval()`).
- `web_search`: Pluggable `SearchBackend` protocol (`NullSearchBackend` by default; never fabricates results).
- `document_reader`: Sanitizes and chunks supplied documents.
- `file_reader`: Sandboxed file reader enforcing `allowed_root` path confinement.
- `python_analysis`: Static AST inspection (`imports`, `functions`, `classes`, risky calls); code execution is disabled by default.

---

## Memory Architecture

AgentFlow separates memory into 4 explicit layers ([memory/](file:///d:/Multi-agent_orchestration/src/agentflow/memory/__init__.py)), backed by either `InMemoryStore` or PostgreSQL (`PostgresMemoryStore`):

- **Short-Term Memory**: Workflow-scoped context, messages, and intermediate results (`workflow_id` isolated).
- **Long-Term Memory**: Cross-workflow reusable knowledge and user-approved preferences.
- **Agent-Specific Memory**: Dedicated namespaces (`planner_memory`, `researcher_memory`, `developer_memory`, `reviewer_memory`).
- **Shared Memory**: Approved cross-agent entries (`approved=True` enforced).
- **Automatic Secret Redaction**: Sensitive keys (`api_key`, `password`, `token`, `secret`, `dsn`) and inline credential patterns are masked before persistence.

---

## Error Handling & Reliability

- **Typed Exceptions**: Every domain and infrastructure failure maps to an `AgentFlowError` subclass with a structured `ErrorCode` (`AF_LLM_PROVIDER_ERROR`, `AF_INVALID_PLAN`, `AF_TOOL_PERMISSION_DENIED`, `AF_PERSISTENCE_ERROR`, `AF_AGENT_TIMEOUT`, `AF_WORKFLOW_TIMEOUT`, etc.) and `retryable: bool`.
- **Bounded Retries & Recovery**: `ExecutionEngine` and the graph `recover` node retry only retryable errors using exponential backoff up to `AGENTFLOW_MAX_RETRIES`.
- **Concurrency & Idempotency**: Duplicate workflow requests with the same `idempotency_key` return the existing workflow; concurrent execution is guarded by `WorkflowRepository.acquire_execution_lock` and `InMemoryTaskLock` / `RedisTaskLock`.
- **Sanitized API Errors**: Internal tracebacks and database/provider details are logged internally and masked in HTTP error responses.

---

## Security Controls

- **Authentication & Passwords**: JWT bearer tokens (`PyJWT`) and Argon2id password hashing (`argon2-cffi`).
- **Authorization & IDOR Prevention**: RBAC role dependencies (`admin`, `operator`, `user`, `viewer`) and strict workflow ownership verification (`ensure_workflow_access`).
- **Prompt Injection Defense**: Untrusted inputs, documents, and tool outputs are wrapped in `<untrusted_data>` delimiters with control-tag sanitization ([prompt_guard.py](file:///d:/Multi-agent_orchestration/src/agentflow/security/prompt_guard.py)).
- **Safe Defaults**: `AGENTFLOW_ALLOW_CODE_EXECUTION=false`, `AGENTFLOW_REQUIRE_APPROVAL_FOR_CODE_EXECUTION=true`, CORS origins allowlist, sliding-window rate limiting, and `1 MiB` request body size limit.
- **Production Secret Guard**: Booting with `AGENTFLOW_ENV=production` rejects weak or default `AGENTFLOW_JWT_SECRET_KEY` values.

---

## Testing & Quality Checks

All automated tests run with mocked `BaseChatModel` doubles and local SQLite/SQLAlchemy—no paid API keys are required.

```bash
# Run full test suite (unit, integration, API, E2E)
pytest

# Run with coverage report
pytest --cov=agentflow --cov-report=term-missing

# Run specific test suites by marker
pytest -m unit
pytest -m integration
pytest -m api
pytest -m e2e

# Linting & static type checking
ruff check src tests alembic examples
mypy src

# Build Python wheel & source distribution
python -m build
```

---

## Docker & Production Deployment

### 1. Start Core Stack (PostgreSQL + FastAPI API)

```bash
docker compose up --build
```

This automatically:
1. Starts `postgres:16-alpine` and waits until `pg_isready` passes.
2. Builds the `agentflow` runtime image.
3. Executes `alembic upgrade head` via [scripts/entrypoint.sh](file:///d:/Multi-agent_orchestration/scripts/entrypoint.sh).
4. Starts `uvicorn agentflow.api.main:create_app --factory` on port `8000` with `/api/v1/health` and `/api/v1/ready` healthchecks.

### 2. Start Optional Redis + ARQ Background Worker

```bash
docker compose --profile redis up --build
```

### 3. Production Checklist

Before deploying to production:
- Set `AGENTFLOW_ENV=production`.
- Set a cryptographically random `AGENTFLOW_JWT_SECRET_KEY` (at least 32 characters).
- Configure `AGENTFLOW_DATABASE_URL` with dedicated PostgreSQL credentials and TLS if external.
- Restrict `AGENTFLOW_CORS_ORIGINS` to trusted origins.
- Set your LLM provider API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) via environment/secret manager.

---

## Troubleshooting

- **`Missing required environment variable OPENAI_API_KEY`**: Set the API key matching `AGENTFLOW_MODEL_PROVIDER` in `.env`, or inject a custom/local `BaseChatModel` in Python.
- **`Provider package 'langchain_openai' is not installed`**: Run `pip install -e ".[providers]"` or install the specific provider package (`pip install langchain-openai`).
- **`AGENTFLOW_JWT_SECRET_KEY must be set to a strong >=32-char secret in production`**: Replace the default placeholder secret in `.env` when `AGENTFLOW_ENV=production`.
- **`/api/v1/ready` returns `503 Service Unavailable`**: Verify PostgreSQL is running, `AGENTFLOW_DATABASE_URL` is reachable, and `alembic upgrade head` has been applied.

---

## Contributing & License

- Architecture details: [docs/architecture.md](file:///d:/Multi-agent_orchestration/docs/architecture.md)
- Contribution guidelines: [CONTRIBUTING.md](file:///d:/Multi-agent_orchestration/CONTRIBUTING.md)
- Security policy: [SECURITY.md](file:///d:/Multi-agent_orchestration/SECURITY.md)
- Release history: [CHANGELOG.md](file:///d:/Multi-agent_orchestration/CHANGELOG.md)
- License: **MIT License** — see [LICENSE](file:///d:/Multi-agent_orchestration/LICENSE)

---

## Roadmap

- Server-Sent Events (SSE) streaming endpoint for real-time workflow token and node events.
- Built-in Tavily / Serper `SearchBackend` adapters for `WebSearchTool`.
- OpenTelemetry OTLP trace exporter integration.
