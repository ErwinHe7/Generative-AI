"""Business logic shared by the API and the evaluation script.

Four ways to label a headline, from cheapest to most "owned":
  knn_baseline  - vote of the most similar labeled headlines (no LLM)
  zero_shot     - the off-the-shelf open model, prompt only
  few_shot_rag  - the same model, shown retrieved precedents from the archive
  fine_tuned    - the model plus a LoRA adapter trained on the desk's own labels
"""
from __future__ import annotations

import threading
import time

from .prompts import LABELS, brief_messages, classify_messages, explain_messages
from .retrieval import Archive
from .store import Store

MODES = ("knn_baseline", "zero_shot", "few_shot_rag", "fine_tuned")


class ModeUnavailable(ValueError):
    pass


class AnalystService:
    def __init__(self, model, archive: Archive, store: Store | None = None, k: int = 6):
        self.model = model
        self.archive = archive
        self.store = store
        self.k = k
        self._lock = threading.Lock()  # one inference at a time; CPU threads are shared anyway

    # ---- modes -------------------------------------------------------------
    def available_modes(self) -> list[str]:
        modes = ["zero_shot"]
        if len(self.archive):
            modes = ["knn_baseline", "zero_shot", "few_shot_rag"]
        if self.model.adapter_loaded:
            modes.append("fine_tuned")
        return modes

    def default_mode(self) -> str:
        if self.model.adapter_loaded:
            return "fine_tuned"
        return "few_shot_rag" if len(self.archive) else "zero_shot"

    def resolve_mode(self, mode: str | None) -> str:
        if not mode or mode == "auto":
            return self.default_mode()
        if mode not in self.available_modes():
            raise ModeUnavailable(
                f"Mode '{mode}' is not available here. Available: {', '.join(self.available_modes())}."
            )
        return mode

    # ---- core --------------------------------------------------------------
    def predict(self, headlines: list[str], mode: str, k: int | None = None, batch_size: int = 8) -> list[dict]:
        """Label probabilities for each headline (no logging, no explanations)."""
        k = self.k if k is None else k
        if mode == "knn_baseline":
            return [self.archive.knn_vote(h, k=max(k, 15)) for h in headlines]
        if mode == "few_shot_rag":
            convs = [classify_messages(h, self.archive.search(h, k)) for h in headlines]
            use_adapter = False
        elif mode == "zero_shot":
            convs = [classify_messages(h) for h in headlines]
            use_adapter = False
        elif mode == "fine_tuned":
            convs = [classify_messages(h) for h in headlines]
            use_adapter = True
        else:
            raise ModeUnavailable(mode)
        with self._lock:
            return self.model.score(convs, use_adapter=use_adapter, batch_size=batch_size)

    def analyze(self, headlines: list[str], mode: str | None = "auto", explain: bool = False,
                k: int | None = None, log: bool = True) -> list[dict]:
        mode = self.resolve_mode(mode)
        k = self.k if k is None else k
        t0 = time.perf_counter()
        probs = self.predict(headlines, mode, k)
        per_item_ms = (time.perf_counter() - t0) * 1000 / max(1, len(headlines))
        results = []
        for headline, p in zip(headlines, probs):
            label = max(p, key=p.get)
            evidence = self.archive.search(headline, k)
            item = {
                "headline": headline,
                "label": label,
                "confidence": round(p[label], 4),
                "probabilities": {lab: round(p[lab], 4) for lab in LABELS},
                "mode": mode,
                "evidence": evidence,
                "explanation": None,
                "latency_ms": round(per_item_ms, 1),
                "prediction_id": None,
            }
            if explain:
                with self._lock:
                    item["explanation"] = self.model.generate(
                        explain_messages(headline, label, evidence), max_new_tokens=60
                    )
            if log and self.store is not None:
                item["prediction_id"] = self.store.log_prediction(headline, label, item["confidence"], mode, item["probabilities"])
            results.append(item)
        return results

    def compare(self, headline: str) -> dict:
        out = {}
        for mode in self.available_modes():
            item = self.analyze([headline], mode=mode, log=False)[0]
            out[mode] = {"label": item["label"], "confidence": item["confidence"], "probabilities": item["probabilities"]}
        return out

    def brief(self, headlines: list[str], audience: str = "trader") -> dict:
        items = self.analyze(headlines, mode="auto")
        with self._lock:
            text = self.model.generate(brief_messages(items, audience), max_new_tokens=180)
        counts = {lab: sum(1 for it in items if it["label"] == lab) for lab in LABELS}
        return {"brief": text, "counts": counts, "items": items}
