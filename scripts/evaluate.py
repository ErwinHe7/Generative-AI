"""Compare the four methods on the held-out test set.

Writes results/metrics.json (served by GET /metrics), results/summary.md,
per-mode predictions, the fine-tuned model's most confident mistakes (the
candidates an analyst should re-check first), and two charts.

Examples:
  python scripts/evaluate.py                          # all available modes, full test set
  python scripts/evaluate.py --limit 300 --modes knn_baseline zero_shot
  ANTHROPIC_API_KEY=... python scripts/evaluate.py --claude-limit 500   # also compare with Claude on 500 headlines
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

from app.prompts import LABELS  # noqa: E402
from app.retrieval import Archive  # noqa: E402
from app.service import MODES, AnalystService  # noqa: E402


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    if not n or n >= len(rows):
        return rows
    rng = random.Random(seed)
    out = []
    for label in LABELS:
        group = [r for r in rows if r["label"] == label]
        take = max(1, round(n * len(group) / len(rows)))
        out += rng.sample(group, min(take, len(group)))
    rng.shuffle(out)
    return out


def metrics_for(gold: list[str], pred: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=list(LABELS), zero_division=0)
    return {
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(f1_score(gold, pred, labels=list(LABELS), average="macro", zero_division=0), 4),
        "per_class": {lab: {"precision": round(p[i], 4), "recall": round(r[i], 4), "f1": round(f[i], 4), "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
        "confusion": {"labels": list(LABELS), "matrix": confusion_matrix(gold, pred, labels=list(LABELS)).tolist()},
    }


def claude_comparison(test: list[dict], preds_by_mode: dict[str, list[str]], n: int, seed: int, classify,
                      workers: int = 6) -> tuple[dict, list[dict]]:
    """Score a stratified sample with Claude and every local method on the SAME headlines.

    classify(text) -> {"label", "reason", "latency_ms", "model"}. Rate-limit and server errors are retried;
    a headline that still fails is left out of the comparison (and counted in "failed").
    """
    sample = stratified_sample([dict(r, _i=i) for i, r in enumerate(test)], n, seed)

    def ask(row):
        for attempt in range(4):
            try:
                return classify(row["text"])
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                retry = any(code in msg for code in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 529", "reach"))
                if not retry or attempt == 3:
                    return {"error": msg[:200]}
                time.sleep(2 ** attempt)
        return {"error": "gave up"}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(ask, sample))
    ok = [(r, a) for r, a in zip(sample, answers) if "label" in a]
    if not ok:
        raise SystemExit(f"Claude comparison failed for every headline, e.g.: {answers[0].get('error') if answers else 'no sample'}")
    gold = [r["label"] for r, _ in ok]
    modes = {m: metrics_for(gold, [preds[r["_i"]] for r, _ in ok]) for m, preds in preds_by_mode.items()}
    lat = [a["latency_ms"] for _, a in ok if a.get("latency_ms") is not None]
    modes["claude_api"] = metrics_for(gold, [a["label"] for _, a in ok]) | {
        "ms_per_item": round(sum(lat) / len(lat), 1) if lat else None}
    rows = [{"text": r["text"], "gold": r["label"], "claude": a.get("label"), "reason": a.get("reason"),
             "error": a.get("error")} for r, a in zip(sample, answers)]
    info = {"model": next((a.get("model") for _, a in ok if a.get("model")), None), "n": len(ok),
            "failed": len(sample) - len(ok), "modes": modes}
    return info, rows


def charts(results: dict, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return
    modes = list(results)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vals = [results[m]["macro_f1"] for m in modes]
    bars = ax.barh(modes, vals, color=["#9aa3b5"] * (len(modes) - 1) + ["#1d3b8f"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 on held-out test set (higher is better)")
    for b, v in zip(bars, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "macro_f1_by_method.png", dpi=180)
    plt.close(fig)
    for mode in modes:
        m = results[mode]["confusion"]["matrix"]
        fig, ax = plt.subplots(figsize=(3.8, 3.4))
        ax.imshow(m, cmap="Blues")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("analyst label")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i][j], ha="center", va="center", color="black")
        ax.set_title(mode)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{mode}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter-dir", default=str(ROOT / "adapters" / "ownalpha-lora"))
    ap.add_argument("--test-file", default=str(ROOT / "data" / "processed" / "test.jsonl"))
    ap.add_argument("--archive-file", default=str(ROOT / "data" / "processed" / "train.jsonl"))
    ap.add_argument("--modes", nargs="*", default=None, choices=MODES)
    ap.add_argument("--limit", type=int, default=0, help="stratified sample of the test set (0 = all)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--stub", action="store_true", help="use the keyword stand-in (tests only)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--claude-limit", type=int, default=0,
                    help="also score this many test headlines with Claude (needs ANTHROPIC_API_KEY; 0 = skip)")
    args = ap.parse_args()

    if args.stub:
        from app.model import StubModel
        model = StubModel()
    else:
        from app.model import AlphaModel
        model = AlphaModel(args.base_model, args.adapter_dir, args.device)
    service = AnalystService(model, Archive.from_jsonl(args.archive_file), store=None, k=args.k)
    test = stratified_sample(load_jsonl(args.test_file), args.limit, args.seed)
    gold = [r["label"] for r in test]
    texts = [r["text"] for r in test]
    modes = args.modes or service.available_modes()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    preds_by_mode: dict[str, list[str]] = {}
    for mode in modes:
        if mode not in service.available_modes():
            print(f"skipping {mode}: not available (no adapter or archive)")
            continue
        t0 = time.perf_counter()
        probs = service.predict(texts, mode, batch_size=args.batch_size)
        elapsed = time.perf_counter() - t0
        pred = [max(p, key=p.get) for p in probs]
        preds_by_mode[mode] = pred
        results[mode] = metrics_for(gold, pred) | {"ms_per_item": round(1000 * elapsed / max(1, len(texts)), 1)}
        print(f"{mode:13s} acc {results[mode]['accuracy']:.3f}  macro-F1 {results[mode]['macro_f1']:.3f}  "
              f"{results[mode]['ms_per_item']} ms/item")
        with (out / f"predictions_{mode}.jsonl").open("w", encoding="utf-8") as fh:
            for r, p in zip(test, probs):
                fh.write(json.dumps({"text": r["text"], "gold": r["label"], "pred": max(p, key=p.get),
                                     "probabilities": {k: round(v, 4) for k, v in p.items()}}) + "\n")
        if mode == "fine_tuned":  # confident disagreements: label errors or real model blind spots
            wrong = [(max(p.values()), r, max(p, key=p.get)) for r, p in zip(test, probs) if max(p, key=p.get) != r["label"]]
            wrong.sort(key=lambda x: -x[0])
            with (out / "review_first.jsonl").open("w", encoding="utf-8") as fh:
                for conf, r, pr in wrong[:40]:
                    fh.write(json.dumps({"text": r["text"], "archive_label": r["label"], "model_label": pr,
                                         "model_confidence": round(conf, 4)}) + "\n")

    comparison = None
    if args.claude_limit:
        from app import claude
        if not claude.configured():
            print("skipping the Claude comparison: ANTHROPIC_API_KEY is not set")
        else:
            print(f"asking {claude.model_name()} about {args.claude_limit} test headlines…")
            comparison, rows = claude_comparison(test, preds_by_mode, args.claude_limit, args.seed, claude.classify)
            with (out / "predictions_claude_api.jsonl").open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            for mode, m in comparison["modes"].items():
                print(f"[same {comparison['n']} headlines] {mode:13s} macro-F1 {m['macro_f1']:.3f}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": model.name,
        "adapter_loaded": model.adapter_loaded,
        "test_file": str(args.test_file),
        "test_size": len(test),
        "label_counts": {lab: gold.count(lab) for lab in LABELS},
        "device": model.device,
        "modes": results,
    }
    if comparison:
        report["claude_comparison"] = comparison
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    lines = ["| Method | Accuracy | Macro-F1 | Bearish F1 | Bullish F1 | Neutral F1 | ms / headline |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, m in results.items():
        pc = m["per_class"]
        lines.append(f"| {mode} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {pc['bearish']['f1']:.3f} | "
                     f"{pc['bullish']['f1']:.3f} | {pc['neutral']['f1']:.3f} | {m['ms_per_item']} |")
    extra = ""
    if comparison:
        extra = (f"\n\nSame {comparison['n']} headlines, owned models vs. Claude ({comparison['model']}):\n\n"
                 "| Method | Accuracy | Macro-F1 |\n|---|---:|---:|\n"
                 + "\n".join(f"| {m} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for m, v in comparison["modes"].items()))
    (out / "summary.md").write_text(f"Test set: {len(test)} headlines ({report['label_counts']}), device: {model.device}\n\n"
                                    + "\n".join(lines) + extra + "\n")
    print("\n".join(lines))
    charts(results, out)


if __name__ == "__main__":
    main()
