"""SQLite log of predictions and analyst corrections: the raw material of the
"own your intelligence" loop (corrections become the next round of training data)."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    headline TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    mode TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    reviewed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    headline TEXT NOT NULL,
    expert_label TEXT NOT NULL,
    analyst TEXT,
    model_label TEXT,
    prediction_id INTEGER
);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as conn, conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def log_prediction(self, headline: str, label: str, confidence: float, mode: str, probabilities: dict) -> int:
        with closing(self._conn()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO predictions (ts, headline, label, confidence, mode, probabilities) VALUES (?,?,?,?,?,?)",
                (time.time(), headline, label, confidence, mode, json.dumps(probabilities)),
            )
            return int(cur.lastrowid)

    def add_feedback(self, headline: str, expert_label: str, analyst: str | None, prediction_id: int | None) -> dict:
        with closing(self._conn()) as conn, conn:
            model_label = None
            if prediction_id is not None:
                row = conn.execute("SELECT label FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
                if row:
                    model_label = row["label"]
                    conn.execute("UPDATE predictions SET reviewed = 1 WHERE id = ?", (prediction_id,))
            cur = conn.execute(
                "INSERT INTO feedback (ts, headline, expert_label, analyst, model_label, prediction_id) VALUES (?,?,?,?,?,?)",
                (time.time(), headline, expert_label, analyst, model_label, prediction_id),
            )
            return {"feedback_id": int(cur.lastrowid), "model_label": model_label,
                    "model_was_right": None if model_label is None else model_label == expert_label}

    def review_queue(self, limit: int = 10) -> list[dict]:
        """Unreviewed predictions the model was least sure about: where an analyst's time pays off most."""
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT id, ts, headline, label, confidence, mode, probabilities FROM predictions "
                "WHERE reviewed = 0 ORDER BY confidence ASC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(r), "probabilities": json.loads(r["probabilities"])} for r in rows]

    def feedback_records(self) -> list[dict]:
        with closing(self._conn()) as conn:
            rows = conn.execute("SELECT * FROM feedback ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with closing(self._conn()) as conn:
            n_pred = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            n_fb = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            n_checked = conn.execute("SELECT COUNT(*) FROM feedback WHERE model_label IS NOT NULL").fetchone()[0]
            n_agree = conn.execute("SELECT COUNT(*) FROM feedback WHERE model_label = expert_label").fetchone()[0]
        return {
            "predictions_logged": n_pred,
            "expert_corrections": n_fb,
            "agreement_with_experts": round(n_agree / n_checked, 4) if n_checked else None,
        }
