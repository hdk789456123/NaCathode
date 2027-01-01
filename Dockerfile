# ── Stage 1: builder ────────────────────────────────────────
FROM python:3.11-slim AS builder

ARG PROJECT_DIR="/workspace/nacathode"

WORKDIR ${PROJECT_DIR}

# 安装系统依赖（EasyOCR / PyMuPDF 需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 仅复制稳定化后的 Python manifest，利用 Docker 层缓存
COPY requirements.txt pyproject.toml ./
# CPU-only PyTorch keeps CUDA packages out of the local Linux image.
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade pip \
 && pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt \
    chromadb==1.5.8 numpy==2.4.4 scipy==1.17.1 transformers==5.6.2 \
 && pip check

# ── Stage 2: runtime ────────────────────────────────────────
FROM python:3.11-slim

ARG PROJECT_DIR="/workspace/nacathode"

WORKDIR ${PROJECT_DIR}

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 从 builder 复制已安装的包
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# 复制运行所需文件
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY run_api.py ./
COPY mcp_servers.json ./
COPY .env.example ./.env.example
COPY README.md ./
COPY ARCHITECTURE.md ./
# Owner-only files in a local checkout must remain importable by the runtime UID.
RUN chmod -R a+rX backend scripts config && chmod a+r run_api.py mcp_servers.json

# 把工作区根目录加入 Python 路径，兼容当前 backend 源码按工作区路径运行
ENV PYTHONPATH=${PROJECT_DIR}
ENV PYTHONUNBUFFERED=1
# Bind-mounted host UIDs may not have an entry in the container password file.
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/nacathode-torch

EXPOSE 8000

CMD ["uvicorn", "backend.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
