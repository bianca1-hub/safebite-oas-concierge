# syntax=docker/dockerfile:1.7
# SafeBite OAS Concierge — Non-root production container (Python 3.12 + uv)
# Zero secrets or personal profiles are ever copied into this image.

FROM python:3.12-slim AS runtime

ARG INSTALL_GCP_EXTRAS=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=8080

# Copy uv binary from official distroless image (Apache-2.0 / MIT)
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /usr/local/bin/

# Create unprivileged application user (UID 10001)
RUN groupadd --gid 10001 safebite \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin safebite

WORKDIR /app

# Install locked runtime dependencies before copying application code for layer caching
COPY pyproject.toml uv.lock ./
RUN if [ "$INSTALL_GCP_EXTRAS" = "true" ]; then \
        uv sync --frozen --no-dev --extra gcp --no-install-project; \
    else \
        uv sync --frozen --no-dev --no-install-project; \
    fi

# Copy application source and ONLY synthetic public data fixtures
COPY src/ ./src/
COPY data/catalog/ ./data/catalog/
COPY data/pantry/ ./data/pantry/
COPY data/profiles/sample_*.json ./data/profiles/

RUN if [ "$INSTALL_GCP_EXTRAS" = "true" ]; then \
        uv sync --frozen --no-dev --extra gcp --no-editable; \
    else \
        uv sync --frozen --no-dev --no-editable; \
    fi \
    && chown -R safebite:safebite /app

USER safebite

EXPOSE 8080

CMD ["sh", "-c", "exec uv run --no-sync adk api_server --host 0.0.0.0 --port ${PORT:-8080} --no-reload --no_use_local_storage src"]
