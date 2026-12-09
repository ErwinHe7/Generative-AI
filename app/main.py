"""OwnAlpha API: a private, self-hosted headline analyst trained on a desk's own judgment.

Run locally:   uvicorn app.main:app --port 8000
Interactive:   http://localhost:8000/docs   (demo page at http://localhost:8000/)
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from . import claude, config, news
from .model import StubModel
from .prompts import LABELS, classify_messages
from .retrieval import Archive
from .schemas import (AnalyzeRequest, AnalyzeResponse, BatchRequest, BriefRequest, CompareRequest,
                      FeedbackRequest, Mode, SecondOpinionRequest)
from .service import AnalystService, ModeUnavailable
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ownalpha.api")
STATE: dict = {}


def build_service() -> AnalystService:
    archive = Archive.from_jsonl(config.ARCHIVE_PATH)
    store = Store(config.DB_PATH)
    degraded = None
    if config.STUB:
        model = StubModel()
    else:
        try:
            from .model import AlphaModel

            model = AlphaModel(config.MODEL_DIR or config.BASE_MODEL, config.ADAPTER_DIR, config.DEVICE)
        except Exception as exc:  # keep the API up and say so loudly in /health
            log.exception("Could not load the language model; serving the keyword stand-in.")
            degraded = f"{type(exc).__name__}: {exc}"
            model = StubModel(reason=degraded)
    STATE["degraded"] = degraded
    log.info("Archive: %d labeled headlines. Model: %s. Adapter: %s", len(archive), model.name, model.adapter_loaded)
    return AnalystService(model, archive, store, k=config.RETRIEVAL_K)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["service"] = build_service()
    yield
    STATE.clear()


app = FastAPI(
    title="OwnAlpha",
    version="1.0.0",
    description=(
        "Label financial headlines as bullish, bearish or neutral with an open-weight model that runs "
        "on your own machine and is fine-tuned on your desk's own judgments. Every answer comes with "
        "a confidence score and the past labeled headlines it most resembles; analysts can correct "
        "answers, and corrections become new training data."
    ),
    lifespan=lifespan,
)


def svc() -> AnalystService:
    return STATE["service"]


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ModeUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/present", include_in_schema=False)
def present():
    """The gesture-controlled 3D presentation; served here so its live demo can call this API."""
    return FileResponse(Path(__file__).parent / "static" / "present.html")


@app.get("/health", tags=["system"])
def health():
    s = svc()
    return {
        "status": "degraded" if STATE.get("degraded") else "ok",
        "engine": s.model.name,
        "device": s.model.device,
        "adapter_loaded": s.model.adapter_loaded,
        "archive_size": len(s.archive),
        "default_mode": s.default_mode(),
        "available_modes": s.available_modes(),
        "degraded_reason": STATE.get("degraded"),
        "claude_second_opinion": claude.configured(),
        "claude_model": claude.model_name() if claude.configured() else None,
        "live_news": config.LIVE_NEWS,
    }


@app.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
def analyze(req: AnalyzeRequest):
    """Label one headline, with confidence, precedents and (optionally) a plain-English reason."""
    return _run(svc().analyze, [req.headline], mode=req.mode, explain=req.explain, k=req.k)[0]


@app.post("/analyze/batch", response_model=list[AnalyzeResponse], tags=["analysis"])
def analyze_batch(req: BatchRequest):
    """Label up to 32 headlines in one call."""
    return _run(svc().analyze, req.headlines, mode=req.mode)


@app.get("/live", tags=["live"])
def live(q: str = Query("NVDA", min_length=1, max_length=80,
                        description="Ticker(s) such as NVDA or NVDA,TSLA, or a topic such as 'oil prices'"),
         limit: int = Query(12, ge=1, le=30), mode: Mode = "auto"):
    """Pull the newest public headlines (Yahoo Finance + Google News RSS) and label each one locally.

    Only the search term goes out; the headlines come in and are judged on this machine. Each new headline
    is logged once, so the review queue fills with real, current headlines for analysts to correct.
    """
    if not config.LIVE_NEWS:
        raise HTTPException(status_code=403, detail="Live news is turned off (OWNALPHA_LIVE_NEWS=0).")
    feed = news.fetch_headlines(q, limit=limit)
    items = feed["items"]
    empty_mood = {lab: 0 for lab in LABELS} | {"net": 0.0}
    if not items:
        return {**feed, "mode": None, "items": [], "mood": empty_mood}
    scored = _run(svc().analyze, [it["headline"] for it in items], mode=mode, k=3, log=False)
    logged = STATE.setdefault("live_logged", {})
    out = []
    for it, sc in zip(items, scored):
        key = (it["headline"], sc["mode"])
        if key not in logged and svc().store is not None:
            logged[key] = svc().store.log_prediction(it["headline"], sc["label"], sc["confidence"], sc["mode"], sc["probabilities"])
        out.append({**it, "label": sc["label"], "confidence": sc["confidence"], "probabilities": sc["probabilities"],
                    "evidence": sc["evidence"][:2], "prediction_id": logged.get(key)})
    counts = {lab: sum(1 for x in out if x["label"] == lab) for lab in LABELS}
    net = round((counts["bullish"] - counts["bearish"]) / len(out), 3)
    return {**feed, "mode": scored[0]["mode"], "items": out, "mood": counts | {"net": net}}


@app.post("/second-opinion", tags=["analysis"])
def second_opinion(req: SecondOpinionRequest):
    """Ask Claude (rented, via the Anthropic API) about one headline and set it beside the local answer.

    Off unless ANTHROPIC_API_KEY is set. Only the headline text is sent. Meant for the headlines the local
    model is unsure about: the owned model answers everything for free, Claude double-checks the hard ones.
    """
    if not claude.configured():
        raise HTTPException(status_code=400, detail="Claude second opinion is off: set ANTHROPIC_API_KEY to turn it on.")
    local = _run(svc().analyze, [req.headline], mode="auto", k=3, log=False)[0]
    try:
        opinion = claude.classify(req.headline)
    except claude.ClaudeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"headline": req.headline, "claude": opinion,
            "local": {k: local[k] for k in ("label", "confidence", "probabilities", "mode")},
            "agree": opinion["label"] == local["label"]}


@app.post("/compare", tags=["analysis"])
def compare(req: CompareRequest):
    """Run every available method on the same headline: off-the-shelf vs. owned."""
    return {"headline": req.headline, "results": svc().compare(req.headline)}


@app.post("/brief", tags=["analysis"])
def brief(req: BriefRequest):
    """Label a batch of headlines, then write a short desk brief about them (generative)."""
    return svc().brief(req.headlines, audience="trader" if req.audience == "trader" else "non_technical")


@app.post("/feedback", tags=["ownership loop"])
def feedback(req: FeedbackRequest):
    """Record an analyst's label. Corrections are exported as the next round of training data."""
    result = svc().store.add_feedback(req.headline, req.expert_label, req.analyst, req.prediction_id)
    return {**result, "totals": svc().store.stats()}


@app.get("/review-queue", tags=["ownership loop"])
def review_queue(limit: int = Query(10, ge=1, le=100)):
    """Predictions the model was least sure about and nobody has reviewed yet."""
    return svc().store.review_queue(limit)


@app.get("/export/training-data", tags=["ownership loop"])
def export_training_data():
    """Analyst corrections in the exact chat format scripts/train_lora.py trains on."""
    rows = []
    for fb in svc().store.feedback_records():
        rows.append({"text": fb["headline"], "label": fb["expert_label"], "source": "analyst_feedback",
                     "messages": classify_messages(fb["headline"]) + [{"role": "assistant", "content": fb["expert_label"]}]})
    return {"count": len(rows), "records": rows}


@app.get("/metrics", tags=["system"])
def metrics():
    """Offline evaluation results (scripts/evaluate.py) plus live feedback statistics."""
    evaluation = None
    if config.METRICS_PATH.exists():
        evaluation = json.loads(config.METRICS_PATH.read_text())
    return {"evaluation": evaluation, "live": svc().store.stats(),
            "note": None if evaluation else "Run scripts/evaluate.py to produce results/metrics.json."}
