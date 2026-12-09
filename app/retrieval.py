"""The desk's labeled archive: precedent search and a kNN baseline.

TF-IDF is deliberately simple. It runs anywhere in milliseconds, needs no extra
model download, and gives the LLM precedents that analysts can read and check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .prompts import LABELS


class Archive:
    def __init__(self, records: list[dict]):
        self.records = [r for r in records if r.get("text") and r.get("label") in LABELS]
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        if self.records:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self.matrix = self.vectorizer.fit_transform([r["text"] for r in self.records])

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Archive":
        path = Path(path)
        if not path.exists():
            return cls([])
        with path.open(encoding="utf-8") as fh:
            return cls([json.loads(line) for line in fh if line.strip()])

    def __len__(self) -> int:
        return len(self.records)

    def _similarities(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        # TF-IDF rows are L2-normalised, so the dot product is cosine similarity.
        return (self.matrix @ q.T).toarray().ravel()

    def search(self, query: str, k: int = 6) -> list[dict]:
        """Return the k most similar labeled headlines, best first."""
        if not self.records or k <= 0:
            return []
        sims = self._similarities(query)
        out: list[dict] = []
        needle = query.strip().lower()
        for idx in np.argsort(-sims):
            rec = self.records[int(idx)]
            if rec["text"].strip().lower() == needle:
                continue  # never show the model the exact item it is judging
            out.append({"text": rec["text"], "label": rec["label"], "similarity": round(float(sims[idx]), 4)})
            if len(out) >= k:
                break
        return out

    def knn_vote(self, query: str, k: int = 15) -> dict[str, float]:
        """Similarity-weighted vote of the k nearest precedents (a non-LLM baseline)."""
        weights = {label: 1e-6 for label in LABELS}
        for hit in self.search(query, k):
            weights[hit["label"]] += hit["similarity"]
        total = sum(weights.values())
        return {label: weights[label] / total for label in LABELS}
