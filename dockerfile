FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/models/hf \
    PIPER_VOICE=/models/voices/en_US-lessac-medium.onnx

RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core libatomic1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

WORKDIR /app

# dependencies first, so code changes don't reinstall everything
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY evals ./evals
RUN uv sync --locked --no-dev

# headless Chromium for crawling, the Piper voice, and the embedding/CLIP models, all baked into the image
RUN uv run --no-sync playwright install --with-deps chromium
RUN mkdir -p /models/voices && cd /models/voices && /app/.venv/bin/python -m piper.download_voices en_US-lessac-medium
RUN uv run --no-sync python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5'); S('clip-ViT-B-32')"

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "brandads.api:app", "--host", "0.0.0.0", "--port", "8000"]