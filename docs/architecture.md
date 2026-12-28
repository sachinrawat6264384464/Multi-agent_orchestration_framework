# AgentFlow Architecture Decisions

## 1. Layered Dependency Direction

AgentFlow enforces a strict acyclic module dependency graph:

```
config / exceptions
        │
        ▼
observability / security / database
        │
        ▼
memory / tools / communication / integrations
        │
        ▼
      agents
        │
        ▼
   orchestration
        │
        ▼
       api
```

## 2. Parallel Execution & State Reducers

When `PlannerAgent` emits subtasks with satisfied dependencies, `fan_out_delegate_tasks` dispatches concurrent LangGraph `Send("execute_agents", ...)` branches. To eliminate concurrent superstep state write conflicts:

- Map-like outputs (`agent_outputs`, `timestamps`) use non-mutating merge reducers (`_merge_dicts`).
- Append-only audit logs (`intermediate_messages`, `execution_history`, `tool_results`, `review_results`, `subtask_errors`, `pending_approvals`) use list concatenation reducers (`operator.add`).
- `completed_subtasks` and `approved_subtasks` use deduplicating order-preserving reducers (`_merge_unique_list`).
- `collect_results` acts as a sequential fan-in barrier inspecting wave errors and human approval gates before advancing to the next wave or `review_results`.

## 3. PostgreSQL Checkpointing & Short Transactions

- `DatabaseCheckpointer` implements LangGraph's `BaseCheckpointSaver[int]` backed by `workflow_checkpoints` using `JsonPlusSerializer` typed serialization and `writes_sort_key` ordering.
- FastAPI services (`WorkflowService`) intentionally execute `AgentFlow.run` and `AgentFlow.resume` **outside** open request transactions so LLM network latency never holds PostgreSQL connection pool slots idle-in-transaction.

## 4. Security & Prompt-Injection Isolation

- All external inputs, retrieved documents, and tool outputs passed to LLM prompts are wrapped via `fence_untrusted_data` inside `<untrusted_data>` tags with control-tag neutralization.
- `PythonAnalysisTool` performs static AST inspection only; code execution is disabled by default (`allow_code_execution=false`).
- `DeveloperAgent` sets `requires_execution_approval=True` on code proposals when `require_approval_for_code_execution=true`, triggering a LangGraph `interrupt()` until a human decision arrives via `POST /api/v1/approvals/{approval_id}` or `AgentFlow.resume(...)`.
