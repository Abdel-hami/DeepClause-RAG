FROM ghcr.io/astral-sh/uv:0.12.10-python3.12-trixie
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4 PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/root/.cache/fastembed \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra eval
COPY api/ ./api/
COPY generation/ ./generation/
COPY ingestion/ ./ingestion/
COPY retrieval/ ./retrieval/
COPY frontend/ ./frontend/
COPY evals/ ./evals/
COPY tests/ ./tests/
COPY pipeline.py fastapiMain.py ingestionPipeline.py main.py ./
EXPOSE 8000 7860
CMD ["uvicorn", "fastapiMain:app", "--host", "0.0.0.0", "--port", "8000"]
