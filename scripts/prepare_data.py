"""Download and clean the labeled headline archive.

Source: "Twitter Financial News Sentiment" (zeroshot on Hugging Face, MIT licence):
finance-news posts labeled Bearish / Bullish / Neutral. In the project story this
public set stands in for a trading desk's own archive of labeled headlines.

Outputs (data/processed/):
  train.jsonl  - the desk archive: fine-tuning data and retrieval index
  dev.jsonl    - held out from train, for checking training progress
  test.jsonl   - the dataset's official validation split, never used for training
  stats.json   - counts per split and label
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/main/"
FILES = {"train": "sent_train.csv", "valid": "sent_valid.csv"}
LABEL_MAP = {"0": "bearish", "1": "bullish", "2": "neutral"}
URL_RE = re.compile(r"https?://\S+")


def clean(text: str) -> str:
    text = URL_RE.sub("", text)           # t.co links carry no meaning for the model
    text = text.replace("&amp;", "&")
    return re.sub(r"\s+", " ", text).strip()


def download(name: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(BASE_URL + name, dest)
    return dest


def read_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not {"text", "label"} <= set(reader.fieldnames or []):
            sys.exit(f"{path} must have 'text' and 'label' columns, found {reader.fieldnames}")
        for row in reader:
            label = LABEL_MAP.get(str(row["label"]).strip())
            text = clean(row["text"] or "")
            if label and len(text) >= 8:
                rows.append({"text": text, "label": label})
    return rows


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = r["text"].lower()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def stratified_split(rows: list[dict], dev_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train, dev = [], []
    for label in sorted({r["label"] for r in rows}):
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        cut = int(round(len(group) * dev_frac))
        dev += group[:cut]
        train += group[cut:]
    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--train-csv", help="use a local CSV instead of downloading")
    ap.add_argument("--valid-csv", help="use a local CSV instead of downloading")
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--if-missing", action="store_true", help="do nothing if processed files already exist")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if args.if_missing and all((out / f"{s}.jsonl").exists() for s in ("train", "dev", "test")):
        print(f"Processed data already in {out}; skipping.")
        return
    raw = Path(args.raw_dir)
    train_csv = Path(args.train_csv) if args.train_csv else download(FILES["train"], raw / FILES["train"])
    valid_csv = Path(args.valid_csv) if args.valid_csv else download(FILES["valid"], raw / FILES["valid"])

    test = dedupe(read_csv(valid_csv))
    test_keys = {r["text"].lower() for r in test}
    pool = [r for r in dedupe(read_csv(train_csv)) if r["text"].lower() not in test_keys]  # no leakage
    train, dev = stratified_split(pool, args.dev_frac, args.seed)

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("dev", dev), ("test", test)):
        write_jsonl(out / f"{name}.jsonl", rows)
    stats = {name: dict(Counter(r["label"] for r in rows)) | {"total": len(rows)}
             for name, rows in (("train", train), ("dev", dev), ("test", test))}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
