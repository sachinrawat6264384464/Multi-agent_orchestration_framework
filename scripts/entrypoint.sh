#!/bin/sh
set -eu

echo "Running AgentFlow Alembic migrations..."
alembic upgrade head

echo "Starting AgentFlow FastAPI server..."
exec uvicorn agentflow.api.main:create_app --factory --host 0.0.0.0 --port 8000
