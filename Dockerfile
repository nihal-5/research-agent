# Single-stage build keyed on Playwright's base image since Chromium + its
# system deps are the largest install we'd otherwise have to assemble ourselves.
FROM mcr.microsoft.com/playwright/python:v1.60.0-noble

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    # Where fastembed stores ONNX models — baked at build time so first run
    # is offline.
    FASTEMBED_CACHE_DIR=/opt/fastembed-cache

WORKDIR /app

# Deps first so source edits don't bust the layer cache.
COPY pyproject.toml ./
COPY research_agent/__init__.py research_agent/__init__.py
RUN pip install --upgrade pip && pip install -e ".[dev]"

# Pre-download the BGE-small embedding model into the image (~33 MB).
# Without this, the first MCP call would block on a HuggingFace download.
RUN mkdir -p "$FASTEMBED_CACHE_DIR" && \
    python -c "from fastembed import TextEmbedding; \
TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='$FASTEMBED_CACHE_DIR')"

# Full source last.
COPY research_agent/ research_agent/
COPY tests/ tests/
COPY pytest.ini ./

# HTTP transport for the containerized server. Override MCP_TRANSPORT=stdio
# if you want to run via `docker run -i` from an MCP client instead.
ENV MCP_TRANSPORT=http \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=7100 \
    SEARXNG_URL=http://searxng:8080

EXPOSE 7100

CMD ["python", "-m", "research_agent.mcp_server"]
