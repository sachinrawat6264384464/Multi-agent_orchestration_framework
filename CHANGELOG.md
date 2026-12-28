# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-28

### Added
- Initial release of the **AgentFlow** multi-agent orchestration framework.
- Specialized agents: `PlannerAgent`, `ResearcherAgent`, `DeveloperAgent`, `ReviewerAgent`.
- LangGraph orchestration engine (`StateGraph`, parallel `Send` fan-out, conditional routing, review loops, error recovery, human-in-the-loop `interrupt`/`Command(resume=...)`).
- PostgreSQL persistence with SQLAlchemy 2.0, Alembic migrations, repositories, and `DatabaseCheckpointer`.
- Multi-layer memory system (`ShortTermMemory`, `LongTermMemory`, `AgentMemory`, `SharedMemory`, `MemoryManager`) with secret redaction.
- Extensible `ToolRegistry`, built-in tools (`CalculatorTool`, `WebSearchTool`, `DocumentReaderTool`, `FileReaderTool`, `PythonAnalysisTool`), and `MCPToolAdapter`.
- Deterministic `CommunicationManager` with persistent message history.
- FastAPI v1 backend with JWT + Argon2 auth, RBAC, IDOR checks, rate limiting, request size limits, and health/readiness probes.
- `ExecutionEngine` with timeouts, exponential backoff retries, idempotency, cancellation, and optional Redis/ARQ worker integration.
- Structured `structlog` logging, `MetricsRegistry`, and optional LangSmith tracing.
- Docker / Docker Compose deployment and GitHub Actions CI pipeline.
