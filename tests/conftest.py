"""Shared fixtures: synthetic headlines + a tiny offline model, trained once per test session.

The synthetic headlines below are made up for tests only; real training uses
data/processed/*.jsonl produced by scripts/prepare_data.py.
"""
from __future__ import annotations

import csv
import itertools
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COMPANIES = ["$AAPL", "$TSLA", "$NVDA", "$AMZN", "$JPM", "$XOM", "$PFE", "$META"]
TEMPLATES = {
    0: ["{c} shares plunge after earnings miss", "{c} cut to sell at broker, stock falls",
        "{c} recalls products, shares slump"],
    1: ["{c} beats estimates and raises guidance", "{c} upgraded to buy, shares surge",
        "{c} stock jumps to record high"],
    2: ["{c} to present at industry conference next week", "{c} schedules quarterly earnings call",
        "{c} names new board member"],
}


def _rows() -> list[tuple[str, int]]:
    rows = [(t.format(c=c), label) for label, ts in TEMPLATES.items() for t, c in itertools.product(ts, COMPANIES)]
    return rows


def _write_csv(path: Path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        w.writerows(rows)


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("ownalpha")
    rows = _rows()
    valid = rows[::4]
    train = [r for i, r in enumerate(rows) if i % 4]
    _write_csv(tmp / "train.csv", train)
    _write_csv(tmp / "valid.csv", valid)

    from tests.make_tiny_model import build
    model_dir = build(tmp / "tiny-model", [t for t, _ in rows])

    processed = tmp / "processed"
    _run("scripts/prepare_data.py", "--train-csv", str(tmp / "train.csv"), "--valid-csv", str(tmp / "valid.csv"),
         "--out-dir", str(processed), "--dev-frac", "0.2")
    adapter = tmp / "adapter"
    _run("scripts/train_lora.py", "--base-model", str(model_dir), "--train-file", str(processed / "train.jsonl"),
         "--dev-file", str(processed / "dev.jsonl"), "--output-dir", str(adapter), "--epochs", "1",
         "--batch-size", "8", "--lora-r", "4", "--lora-alpha", "8", "--device", "cpu")
    results = tmp / "results"
    _run("scripts/evaluate.py", "--base-model", str(model_dir), "--adapter-dir", str(adapter),
         "--test-file", str(processed / "test.jsonl"), "--archive-file", str(processed / "train.jsonl"),
         "--out-dir", str(results), "--device", "cpu")
    return {"tmp": tmp, "model": model_dir, "processed": processed, "adapter": adapter, "results": results}
