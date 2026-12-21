FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WORKSPACE_BASE_PATH=/workspaces
COPY pyproject.toml poetry.lock LICENSE README.md ./
COPY src/harness/ ./src/harness/
COPY configs/ ./configs/
RUN pip install --no-cache-dir ".[api,workers,openai,vector,ingestion,mcp,sql,observe]" && useradd -m -u 1001 harness && mkdir /workspaces && chown -R harness:harness /app /workspaces
USER harness
FROM base AS worker
CMD ["python","-m","harness.workers.agent_worker"]
FROM base AS api
EXPOSE 8000
CMD ["uvicorn","harness.api.main:create_app","--factory","--host","0.0.0.0","--port","8000","--no-access-log"]
