# Contributing to AgentFlow

Thank you for contributing to **AgentFlow**!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,redis]"
```

## Quality Gates

Before opening a pull request, verify all checks pass locally:

```bash
ruff check src tests alembic examples
mypy src
pytest --cov=agentflow
```

## Coding Guidelines

- Maintain strict separation between API routes, service orchestration, and repository persistence.
- Use Pydantic v2 models for all public schemas and tool/agent I/O.
- Never hardcode credentials or require paid LLM API keys in standard tests (use mocked `BaseChatModel` doubles).
- Write unit, integration, or API tests alongside every new feature or bug fix.
