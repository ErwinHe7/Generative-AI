"""Runtime settings, read from environment variables with sensible defaults."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Hugging Face id of the open-weight base model, or a local folder holding it.
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
# If set, load the base model from this local folder (the Docker image bakes it in).
MODEL_DIR = os.getenv("MODEL_DIR") or None
# LoRA adapter produced by scripts/train_lora.py. Optional: without it the API
# still serves the zero-shot, retrieval few-shot and kNN modes.
ADAPTER_DIR = os.getenv("ADAPTER_DIR", str(ROOT / "adapters" / "ownalpha-lora"))

# The desk's labeled archive, used for retrieval (precedents) and the kNN baseline.
ARCHIVE_PATH = os.getenv("ARCHIVE_PATH", str(ROOT / "data" / "processed" / "train.jsonl"))
# Where analyst feedback and prediction logs are kept.
DB_PATH = os.getenv("DB_PATH", str(ROOT / "data" / "feedback.db"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", str(ROOT / "results" / "metrics.json")))

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "6"))
MAX_HEADLINE_CHARS = 500
MAX_BATCH = 32
# "1" serves a tiny rule-based stand-in instead of the LLM (tests, or a machine
# that cannot load the model). /health always reports which engine is live.
STUB = os.getenv("OWNALPHA_STUB", "0") == "1"
# Live headlines from public RSS feeds (Yahoo Finance, Google News). Set to 0 to keep the service fully offline.
LIVE_NEWS = os.getenv("OWNALPHA_LIVE_NEWS", "1") == "1"
DEVICE = os.getenv("DEVICE") or None
