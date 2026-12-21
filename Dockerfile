FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra vector
ENV PORT=8080
# SEC_EDGAR_USER_AGENT must be set at deploy time.
CMD ["sh", "-c", "uv run --no-sync sec-edgar-mcp --transport streamable-http --host 0.0.0.0 --port $PORT"]
