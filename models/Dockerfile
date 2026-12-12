# Infinity models service: embeddings (bge-small) and reranking (ms-marco cross-encoder) on :7997.
# Published to GHCR by .github/workflows/models-image.yml, tagged with a hash of this directory,
# so pin versions here: an unpinned dependency would change the image without changing its tag.
FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/earthlingollie/advanced-rag-strategies" \
      org.opencontainers.image.description="Infinity models service (bge-small-en-v1.5 embeddings, ms-marco-MiniLM-L-6-v2 reranker)"

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && uv pip install --system --no-cache 'infinity-emb[server,torch]==0.0.80'


ENV HF_HOME=/app/.cache \
    INFINITY_MODEL_ID='BAAI/bge-small-en-v1.5;cross-encoder/ms-marco-MiniLM-L-6-v2;' \
    INFINITY_ENGINE='torch' \
    INFINITY_PORT=7997

RUN infinity_emb v2 --preload-only --no-model-warmup

EXPOSE 7997
ENTRYPOINT ["infinity_emb", "v2"]
