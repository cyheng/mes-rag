# Stage 1: Build Vue 3 SPA
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Pure-CPU Python 3.12 runtime (FastAPI + ARQ Workers + Docling CPU + LibreOffice + CJK fonts)
FROM python:3.12-slim AS runtime

ARG TARGETARCH
ARG PIP_INDEX_URL=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/hf \
    LIBREOFFICE_BIN=soffice \
    STORAGE_ROOT=/app/storage \
    MODELS_CONFIG_PATH=/app/config/models.yaml \
    ARQ_DISPATCH_MODE=always

# Install LibreOffice (Office->PDF preview) + CJK fonts (prevent garbled Chinese glyphs on Linux)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    fontconfig \
    fonts-noto-cjk \
    fonts-wqy-zenhei \
    libgl1 \
    libglib2.0-0 \
    libreoffice-common \
    libreoffice-impress \
    libreoffice-writer \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch cleanly across both amd64 (x86_64 servers) and arm64 (Apple Silicon / ARM64 servers):
# - amd64 uses PyTorch's official CPU wheel index to avoid multi-GB CUDA bloat
# - arm64 uses standard PyPI wheels (native Linux aarch64 CPU wheels, avoids missing /whl/cpu matches)
RUN if [ "${TARGETARCH}" = "amd64" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
            torch torchvision; \
    else \
        pip install --no-cache-dir ${PIP_INDEX_URL:+-i "${PIP_INDEX_URL}"} \
            torch torchvision; \
    fi

# Install remaining backend dependencies
COPY backend/pyproject.toml /app/backend/pyproject.toml
RUN pip install --no-cache-dir ${PIP_INDEX_URL:+-i "${PIP_INDEX_URL}"} \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "python-multipart>=0.0.12" \
    "pydantic>=2.9.0" \
    "pydantic-settings>=2.6.0" \
    "pyyaml>=6.0.2" \
    "httpx>=0.27.2" \
    "openai>=1.55.0" \
    "psycopg[binary,pool]>=3.2.3" \
    "pgvector>=0.3.6" \
    "redis>=5.2.0" \
    "arq>=0.26.1" \
    "python-dotenv>=1.0.1" \
    "tenacity>=9.0.0" \
    "psutil>=6.0.0" \
    "docling>=2.0.0" \
    "pymupdf>=1.24.0" \
    "python-pptx>=1.0.2" \
    "python-docx>=1.1.2" \
    "pillow>=10.4.0" \
    "lark-oapi==1.9.0"

# Copy backend code, migrations, scripts, config, and built Vue SPA
COPY backend/app /app/backend/app
COPY backend/migrations /app/backend/migrations
COPY backend/scripts /app/backend/scripts
COPY config/models.yaml /app/config/models.yaml
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

RUN mkdir -p /app/storage /cache/hf

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
