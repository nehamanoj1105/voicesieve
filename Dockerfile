# CPU image (CI / cloud workers). For GPU, build FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04
# and set TORCH_EXTRA=cu128.
FROM python:3.12-slim AS base
ARG TORCH_EXTRA=cpu
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH HF_HOME=/cache/hf PYTHONUNBUFFERED=1
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# dependency layer (cached unless the lockfile changes)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project --no-dev --extra ${TORCH_EXTRA} --extra ray
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra ${TORCH_EXTRA} --extra ray
RUN useradd -m app && mkdir -p /cache /app/data /app/runs && chown -R app /cache /app
USER app
VOLUME ["/app/data", "/app/runs", "/cache"]
ENTRYPOINT ["voicesieve"]
CMD ["run", "--config", "configs/default.yaml"]
