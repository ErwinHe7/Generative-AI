"""Query every endpoint of a running OwnAlpha server and print a short report.

Usage:  python scripts/smoke_test.py                 (defaults to http://localhost:8000)
        python scripts/smoke_test.py http://host:port
Uses only the Python standard library, so it runs anywhere.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")


def call(method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read())
    return payload, (time.perf_counter() - t0) * 1000


def main() -> None:
    health, _ = call("GET", "/health")
    print(f"health: {health['status']} | engine {health['engine']} | adapter {health['adapter_loaded']} | "
          f"modes {health['available_modes']}")
    head = "$NVDA beats on revenue and raises full-year guidance"
    res, ms = call("POST", "/analyze", {"headline": head, "explain": True})
    print(f"analyze ({ms:.0f} ms): {res['label']} {res['confidence']:.0%} via {res['mode']}\n  reason: {res['explanation']}")
    print("  closest precedent:", res["evidence"][0] if res["evidence"] else None)
    cmp, ms = call("POST", "/compare", {"headline": "Regional bank shares tumble after surprise loss"})
    print(f"compare ({ms:.0f} ms):", {m: f"{r['label']} {r['confidence']:.0%}" for m, r in cmp["results"].items()})
    batch, ms = call("POST", "/analyze/batch", {"headlines": [head, "Apple to hold product event on September 9"]})
    print(f"batch ({ms:.0f} ms):", [b["label"] for b in batch])
    brief, ms = call("POST", "/brief", {"headlines": [head, "Oil slides 4% as OPEC+ agrees to lift output"],
                                        "audience": "non_technical"})
    print(f"brief ({ms:.0f} ms): {brief['brief']}")
    fb, _ = call("POST", "/feedback", {"headline": head, "expert_label": "bullish", "prediction_id": res["prediction_id"],
                                       "analyst": "smoke-test"})
    print("feedback:", fb)
    queue, _ = call("GET", "/review-queue?limit=3")
    print("review queue:", [(q["headline"][:40], q["confidence"]) for q in queue])
    export, _ = call("GET", "/export/training-data")
    print("export: records =", export["count"])
    metrics, _ = call("GET", "/metrics")
    ev = metrics["evaluation"]
    print("metrics:", {m: v["macro_f1"] for m, v in ev["modes"].items()} if ev else metrics["note"])
    if health.get("live_news"):
        live, ms = call("GET", "/live?q=NVDA&limit=5")
        print(f"live ({ms:.0f} ms): mood {live['mood']}; feeds {[(s['name'], s['ok']) for s in live['sources']]}")
        for it in live["items"][:3]:
            print(f"   {it['label']:8s} {it['confidence']:.0%}  {it['headline'][:90]}")
    if health.get("claude_second_opinion"):
        so, ms = call("POST", "/second-opinion", {"headline": head})
        print(f"second-opinion ({ms:.0f} ms): Claude {so['claude']['label']} vs local {so['local']['label']}")
    print("All endpoints answered.")


if __name__ == "__main__":
    main()
