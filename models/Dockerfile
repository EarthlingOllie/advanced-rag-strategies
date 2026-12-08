FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && uv pip install --system --no-cache 'infinity-emb[server,torch]'


ENV HF_HOME=/app/.cache \
    INFINITY_MODEL_ID='BAAI/bge-small-en-v1.5;cross-encoder/ms-marco-MiniLM-L-6-v2;' \
    INFINITY_ENGINE='torch' \
    INFINITY_PORT=7997

RUN infinity_emb v2 --preload-only --no-model-warmup

EXPOSE 7997
ENTRYPOINT ["infinity_emb", "v2"]