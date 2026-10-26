# One image for the MCP server, the API and the UI (the compose file picks the command).
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 AML_HOME=/app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve]"
# data/artifacts (labels-free model outputs), data/app (SQLite) and logs are mounted at run time, not baked in
