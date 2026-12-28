# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately to the maintainers rather than opening a public GitHub issue. Include reproduction steps, affected version, and potential impact.

## Built-in Security Controls

- **Secret Management**: Environment-based configuration via `pydantic-settings` (`SecretStr`); production mode rejects insecure default JWT secrets.
- **Authentication & Authorization**: Argon2id password hashing (`argon2-cffi`), JWT access tokens, RBAC roles, and workflow ownership checks (IDOR prevention).
- **Prompt Injection Defense**: Untrusted user inputs, documents, and tool responses are sanitized and fenced in `<untrusted_data>` blocks separated from system instructions.
- **Restricted Tool Execution**: `FileReaderTool` enforces root-directory confinement; `CalculatorTool` uses safe AST evaluation; `PythonAnalysisTool` disables execution by default; high-impact actions require human approval.
- **Redaction**: Structured logs and memory stores redact sensitive keys (`api_key`, `password`, `token`, `secret`, `dsn`) and inline credential patterns automatically.
