# OwnAlpha API, CPU-only: runs on any x86-64 or Apple Silicon machine, no GPU needed.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# 1) PyTorch, CPU build (about a quarter the size of the default CUDA build).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
 || pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) Serving dependencies (pinned).
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3) Bake the open-weight base model into the image, so the container starts offline.
ARG BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct
ENV BASE_MODEL=${BASE_MODEL} \
    MODEL_DIR=/opt/models/base
RUN python -c "import os; from huggingface_hub import snapshot_download; \
snapshot_download(repo_id=os.environ['BASE_MODEL'], local_dir=os.environ['MODEL_DIR'], \
allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])"

# 4) Code, the trained LoRA adapter (adapters/), evaluation results and the labeled archive.
COPY . .
RUN python scripts/prepare_data.py --if-missing && mkdir -p /app/runtime

# Analyst feedback lives here; docker-compose mounts a volume so it survives restarts.
ENV DB_PATH=/app/runtime/feedback.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=8)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
