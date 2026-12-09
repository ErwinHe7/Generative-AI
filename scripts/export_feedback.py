"""Turn analyst corrections stored by the API into a training file.

Usage (then re-train with the corrections taking priority over the archive):
  python scripts/export_feedback.py --out data/feedback.jsonl
  python scripts/train_lora.py --extra-file data/feedback.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402
from app.store import Store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=config.DB_PATH)
    ap.add_argument("--out", default=str(ROOT / "data" / "feedback.jsonl"))
    args = ap.parse_args()
    latest: dict[str, dict] = {}
    for fb in Store(args.db).feedback_records():  # later corrections override earlier ones
        latest[fb["headline"].lower()] = {"text": fb["headline"], "label": fb["expert_label"], "source": "analyst_feedback"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in latest.values():
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(latest)} analyst-labeled headlines to {args.out}")


if __name__ == "__main__":
    main()
