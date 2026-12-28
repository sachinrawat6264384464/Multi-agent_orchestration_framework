# AgentFlow

**AgentFlow** is a production-ready, open-source Python multi-agent orchestration framework built with **LangGraph**, **LangChain Core**, **FastAPI**, **Pydantic v2**, and **PostgreSQL**.

> **Backend & Python Framework Only** — AgentFlow is packaged as a reusable Python library and REST API service with zero frontend/UI dependencies.

---

## Problem Statement

Building reliable multi-agent AI systems in production requires far more than prompting a single LLM loop:
- Complex tasks must be decomposed into dependency-aware subtasks and executed in parallel when safe.
- Agent outputs must be schema-validated, reviewed against explicit criteria, and revised when incomplete.
- Long-running workflows need durable PostgreSQL checkpoints so interrupted or failed runs survive restarts.
- Untrusted documents, tool execution, and multi-tenant API access require strict security boundaries and human-in-the-loop approvals.

AgentFlow solves this by combining a typed LangGraph orchestration engine, specialized agents, PostgreSQL persistence, layered memory, permissioned tools, and an authenticated FastAPI backend into one extensible framework.

---

## Key Features

- **Specialized Multi-Agent System**: `PlannerAgent`, `ResearcherAgent`, `DeveloperAgent`, and `ReviewerAgent`, plus `BaseAgent` for custom agents.
- **LangGraph Orchestration**: Typed `AgentState`, dependency-aware parallel `Send` execution, conditional routing, review-revision loops, bounded failure recovery, and human-in-the-loop `interrupt` / `Command(resume=...)`.
- **PostgreSQL Persistence & Checkpointing**: Async SQLAlchemy 2.0, Alembic migrations, repository layer, and `DatabaseCheckpointer` implementing LangGraph `BaseCheckpointSaver`.
- **Layered Memory Architecture**: Short-term workflow context, long-term knowledge, agent-namespaced memory (`planner_memory`, `researcher_memory`, `developer_memory`, `reviewer_memory`), and approved shared memory with automatic secret redaction.
- **Extensible Tool Registry & MCP Adapter**: Permissioned `ToolRegistry`, timeouts, retries, built-ins (`CalculatorTool`, `WebSearchTool`, `DocumentReaderTool`, `FileReaderTool`, `PythonAnalysisTool`), and `MCPToolAdapter`.
- **Deterministic Agent Communication**: Validated `AgentMessage` protocol routed without unnecessary LLM calls and persisted to PostgreSQL.
- **Production FastAPI Backend**: Versioned `/api/v1` endpoints, JWT + Argon2 auth, RBAC, IDOR workflow ownership verification, pagination, rate limiting, and request size limits.
- **Reliability & Observability**: `ExecutionEngine` (sync/async, exponential backoff, idempotency, distributed locks, graceful cancellation, optional Redis/ARQ), `structlog` JSON logging with correlation IDs, `MetricsRegistry`, and optional LangSmith tracing.

---

## Architecture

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

### Orchestration Workflow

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
    H -- "Next Wave" --> E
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

---

## Technology Stack

- **Core**: Python 3.11+, LangGraph, LangChain Core, FastAPI, Pydantic v2, PostgreSQL, SQLAlchemy 2.0 (async), Alembic, Psycopg 3
- **Reliability & Security**: Tenacity, Argon2 (`argon2-cffi`), PyJWT, optional Redis + ARQ
- **Observability**: Structlog, optional LangSmith
- **Quality & Packaging**: Pytest, pytest-asyncio, HTTPX, Ruff, MyPy, Hatchling (`pyproject.toml`)

---

## Installation

```bash
# Core library + API
pip install -e .

# With optional Redis / ARQ worker and development tools
pip install -e ".[dev,redis]"

# Optional LLM provider integrations (install the provider you use)
pip install langchain-openai langchain-anthropic langchain-ollama
```

---

## Configuration

AgentFlow uses environment-based configuration via `AGENTFLOW_`-prefixed environment variables (see `.env.example`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AGENTFLOW_ENV` | `development` | `development`, `testing`, `staging`, or `production` |
| `AGENTFLOW_MODEL_PROVIDER` | `openai` | `openai`, `anthropic`, `ollama`, `google_genai` |
| `AGENTFLOW_MODEL_NAME` | `gpt-4o-mini` | Target model identifier |
| `AGENTFLOW_DATABASE_URL` | `postgresql+psycopg://...` | Async SQLAlchemy connection string |
| `AGENTFLOW_REDIS_URL` | *(unset)* | Optional Redis DSN for distributed locks / ARQ |
| `AGENTFLOW_JWT_SECRET_KEY` | *(dev placeholder)* | Signing secret (enforced >=32 chars in `production`) |
| `AGENTFLOW_ALLOW_CODE_EXECUTION` | `false` | Enables/disables code execution adapter |
| `AGENTFLOW_LANGSMITH_ENABLED` | `false` | Enables optional LangSmith tracing |

Provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`) are read directly from the environment and are never hardcoded or logged.

---

## Quick-Start Example

```python
import asyncio
from agentflow import AgentFlow

async def main() -> None:
    framework = AgentFlow(
        model_provider="openai",
        model_name="gpt-4o-mini",
        database_url="postgresql+psycopg://agentflow:agentflow@localhost:5432/agentflow",
    )
    result = await framework.run(
        "Research a technology and prepare a technical report"
    )
    print(result.status, result.final_response)

asyncio.run(main())
```

Run the included offline-capable example scripts directly without any paid API keys:

```bash
python examples/quickstart.py
python examples/custom_agent_and_tool.py
```

---

## REST API Reference (`/api/v1`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/auth/register` | Register a user (Argon2 password hash) |
| `POST` | `/api/v1/auth/login` | Authenticate and obtain JWT bearer token |
| `GET` | `/api/v1/auth/me` | Return authenticated user profile |
| `POST` | `/api/v1/workflows` | Create and execute a workflow (`idempotency_key` supported) |
| `GET` | `/api/v1/workflows` | List workflows with `page`, `page_size`, and `status` filters |
| `GET` | `/api/v1/workflows/{workflow_id}` | Get workflow details (ownership verified) |
| `POST` | `/api/v1/workflows/{workflow_id}/resume` | Resume an interrupted workflow |
| `POST` | `/api/v1/workflows/{workflow_id}/cancel` | Safely cancel an active workflow |
| `GET` | `/api/v1/workflows/{workflow_id}/events` | Retrieve workflow execution events |
| `GET` | `/api/v1/agents` | List registered agents |
| `GET` | `/api/v1/agents/{agent_id}` | Get agent metadata |
| `POST` | `/api/v1/approvals/{approval_id}` | Approve or reject a pending human approval request |
| `GET` | `/api/v1/health` | Liveness probe |
| `GET` | `/api/v1/ready` | Readiness probe (verifies DB connectivity) |

---

## Custom Agent Creation

```python
from pydantic import BaseModel
from agentflow.agents import AgentExecutionContext, AgentRole, BaseAgent

class SummaryOutput(BaseModel):
    summary: str

class SummaryAgent(BaseAgent):
    name = "summarizer"
    role = AgentRole.CUSTOM
    description = "Summarizes deliverables."
    allowed_tools = ()

    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        return SummaryOutput(summary=f"Done: {context.instruction}")

framework.register_agent(SummaryAgent())
```

## Custom Tool Creation

```python
from pydantic import BaseModel
from agentflow.tools import BaseTool

class EchoIn(BaseModel):
    text: str

class EchoOut(BaseModel):
    echoed: str

class EchoTool(BaseTool[EchoIn, EchoOut]):
    name = "echo"
    description = "Echo input text."
    input_schema = EchoIn
    output_schema = EchoOut
    allowed_roles = ("researcher", "custom")

    async def run(self, validated_input: EchoIn) -> EchoOut:
        return EchoOut(echoed=validated_input.text)

framework.register_tool(EchoTool())
```

---

## Memory Architecture

- **Short-Term Memory**: Workflow-scoped context and intermediate state (`workflow_id` isolated).
- **Long-Term Memory**: Cross-workflow reusable knowledge and approved user preferences.
- **Agent-Specific Memory**: Dedicated namespaces (`planner_memory`, `researcher_memory`, `developer_memory`, `reviewer_memory`).
- **Shared Memory**: Approved cross-agent facts (`approved=True` enforced).
- **Secret Protection**: `MemoryManager` automatically redacts sensitive keys and inline credential patterns before storage.

---

## Error Handling

All domain and infrastructure failures inherit from `AgentFlowError` with structured `ErrorCode` values (`AF_LLM_PROVIDER_ERROR`, `AF_INVALID_PLAN`, `AF_TOOL_PERMISSION_DENIED`, `AF_PERSISTENCE_ERROR`, etc.), explicit `retryable` classification, bounded `tenacity` backoff retries, and sanitized API error responses that never leak internal stack traces or secrets.

---

## Testing

```bash
# Run full suite (unit, integration, API, E2E)
pytest

# With coverage
pytest --cov=agentflow --cov-report=term-missing

# Lint and static type check
ruff check src tests alembic examples
mypy src
```

All automated tests run with mocked `BaseChatModel` doubles and local SQLite/PostgreSQL adapters—no paid API keys are required.

---

## Docker Deployment

```bash
# Start PostgreSQL + AgentFlow API (runs Alembic migrations automatically)
docker compose up --build

# Optional: include Redis + ARQ background worker
docker compose --profile redis up --build
```

See [docs/architecture.md](docs/architecture.md) for detailed architectural decisions, [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines, and [SECURITY.md](SECURITY.md) for security controls.

---

## Roadmap

- Native LangGraph streaming SSE endpoint for real-time token/event updates.
- Built-in Tavily/Serper `SearchBackend` adapters.
- OpenTelemetry OTLP trace exporter integration.

## License

MIT License — see [LICENSE](LICENSE).
