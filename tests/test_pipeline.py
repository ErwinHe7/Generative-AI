"""End-to-end checks: data prep -> LoRA training -> evaluation -> every API endpoint."""
from __future__ import annotations

import importlib
import json

import pytest
from fastapi.testclient import TestClient

from app.prompts import LABELS


def test_data_and_training_outputs(workspace):
    stats = json.loads((workspace["processed"] / "stats.json").read_text())
    assert stats["train"]["total"] > 0 and stats["test"]["total"] > 0
    train = {json.loads(l)["text"].lower() for l in (workspace["processed"] / "train.jsonl").open()}
    test = {json.loads(l)["text"].lower() for l in (workspace["processed"] / "test.jsonl").open()}
    assert not train & test, "test headlines must never appear in the training archive"
    assert (workspace["adapter"] / "adapter_config.json").exists()
    info = json.loads((workspace["adapter"] / "training_info.json").read_text())
    assert info["trainable_parameters"] < info["total_parameters"]


def test_evaluation_report(workspace):
    report = json.loads((workspace["results"] / "metrics.json").read_text())
    assert set(report["modes"]) == {"knn_baseline", "zero_shot", "few_shot_rag", "fine_tuned"}
    for m in report["modes"].values():
        assert 0 <= m["accuracy"] <= 1 and len(m["confusion"]["matrix"]) == 3
    assert (workspace["results"] / "summary.md").exists()


@pytest.fixture(scope="module")
def client(workspace, monkeypatch_module):
    monkeypatch_module.setenv("BASE_MODEL", str(workspace["model"]))
    monkeypatch_module.setenv("ADAPTER_DIR", str(workspace["adapter"]))
    monkeypatch_module.setenv("ARCHIVE_PATH", str(workspace["processed"] / "train.jsonl"))
    monkeypatch_module.setenv("DB_PATH", str(workspace["tmp"] / "feedback.db"))
    monkeypatch_module.setenv("METRICS_PATH", str(workspace["results"] / "metrics.json"))
    monkeypatch_module.setenv("DEVICE", "cpu")
    import app.config
    import app.main
    importlib.reload(app.config)
    main = importlib.reload(app.main)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["adapter_loaded"] is True
    assert h["default_mode"] == "fine_tuned" and "few_shot_rag" in h["available_modes"]


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "OwnAlpha" in r.text


def test_presentation_page(client):
    r = client.get("/present")
    assert r.status_code == 200 and "OwnAlpha" in r.text and "HandLandmarker" in r.text


@pytest.mark.parametrize("mode", ["auto", "knn_baseline", "zero_shot", "few_shot_rag", "fine_tuned"])
def test_analyze_every_mode(client, mode):
    r = client.post("/analyze", json={"headline": "$TSLA beats estimates and raises guidance", "mode": mode})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in LABELS
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["evidence"] and body["prediction_id"] is not None


def test_analyze_explain_and_validation(client):
    r = client.post("/analyze", json={"headline": "$JPM shares plunge after earnings miss", "explain": True})
    assert isinstance(r.json()["explanation"], str)
    assert client.post("/analyze", json={"headline": "x"}).status_code == 422
    assert client.post("/analyze", json={"headline": "valid headline", "mode": "bogus"}).status_code == 422


def test_batch_compare_brief(client):
    heads = ["$AAPL stock jumps to record high", "$PFE recalls products, shares slump"]
    assert len(client.post("/analyze/batch", json={"headlines": heads}).json()) == 2
    cmp = client.post("/compare", json={"headline": heads[0]}).json()["results"]
    assert set(cmp) == {"knn_baseline", "zero_shot", "few_shot_rag", "fine_tuned"}
    brief = client.post("/brief", json={"headlines": heads, "audience": "non_technical"}).json()
    assert isinstance(brief["brief"], str) and len(brief["items"]) == 2


def test_feedback_loop(client):
    pred = client.post("/analyze", json={"headline": "$META names new board member"}).json()
    fb = client.post("/feedback", json={"headline": pred["headline"], "expert_label": "neutral",
                                        "prediction_id": pred["prediction_id"], "analyst": "test"}).json()
    assert fb["model_was_right"] in (True, False) and fb["totals"]["expert_corrections"] >= 1
    queue = client.get("/review-queue", params={"limit": 5}).json()
    assert all(item["id"] != pred["prediction_id"] for item in queue)  # reviewed items leave the queue
    export = client.get("/export/training-data").json()
    assert export["count"] >= 1 and export["records"][0]["messages"][-1]["role"] == "assistant"
    assert client.get("/metrics").json()["evaluation"]["modes"]


def test_mode_unavailable_without_adapter():
    from app.model import StubModel
    from app.retrieval import Archive
    from app.service import AnalystService, ModeUnavailable

    service = AnalystService(StubModel(), Archive([{"text": "a stock rallies hard", "label": "bullish"}]))
    assert service.default_mode() == "few_shot_rag"
    with pytest.raises(ModeUnavailable):
        service.resolve_mode("fine_tuned")
    assert service.analyze(["shares surge on upgrade"], log=False)[0]["label"] == "bullish"


def test_full_word_scoring_fallback(workspace):
    """If label words shared a first token, scoring falls back to whole-word likelihoods."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from app.model import score_conversations
    from app.prompts import classify_messages

    tok = AutoTokenizer.from_pretrained(workspace["model"])
    model = AutoModelForCausalLM.from_pretrained(workspace["model"])
    probs = score_conversations(model, tok, [classify_messages("$XOM names new board member")], "cpu", None)
    assert set(probs[0]) == set(LABELS) and abs(sum(probs[0].values()) - 1) < 1e-6


# ---- live headlines (feeds are faked here; the real ones need internet) ----------------------------
GOOGLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Google News</title>
<item><title>Acme shares jump after record quarter - Example Wire</title><link>https://news.example/a</link>
<pubDate>Tue, 08 Dec 2026 15:04:00 GMT</pubDate><source url="https://example.com">Example Wire</source></item>
<item><title>Acme warns of weak demand &amp; cuts outlook - Sample Daily</title><link>https://news.example/b</link>
<pubDate>Tue, 08 Dec 2026 14:00:00 GMT</pubDate><source url="https://sample.example">Sample Daily</source></item>
</channel></rss>"""
YAHOO_RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Yahoo! Finance: ACME News</title>
<item><title>Acme shares jump after record quarter</title><link>https://finance.example/a</link>
<pubDate>Tue, 08 Dec 2026 15:10:00 +0000</pubDate></item>
<item><title>Acme to hold annual meeting next week</title><link>https://finance.example/c</link>
<pubDate>Tue, 08 Dec 2026 16:30:00 +0000</pubDate></item>
<item><title>tiny</title></item>
</channel></rss>"""


def test_parse_rss_and_tickers():
    from app import news

    g = news.parse_rss(GOOGLE_RSS, "Google News")
    assert g[0]["headline"] == "Acme shares jump after record quarter" and g[0]["source"] == "Example Wire"
    assert g[1]["headline"] == "Acme warns of weak demand & cuts outlook"
    assert g[0]["published"].startswith("2026-12-08T15:04")
    y = news.parse_rss(YAHOO_RSS, "Yahoo Finance")
    assert len(y) == 2 and y[0]["source"] == "Yahoo Finance"          # the too-short title is dropped
    assert news.looks_like_tickers("NVDA") and news.looks_like_tickers("nvda, tsla") and news.looks_like_tickers("^GSPC")
    assert not news.looks_like_tickers("oil prices") and not news.looks_like_tickers("fed rate cut")


def test_live_endpoint(client, monkeypatch):
    from app import news

    calls = []

    def fake_download(url, timeout):
        calls.append(url)
        return YAHOO_RSS if "yahoo" in url else GOOGLE_RSS

    monkeypatch.setattr(news, "_download", fake_download)
    news._cache.clear()
    before = client.get("/metrics").json()["live"]["predictions_logged"]
    r = client.get("/live", params={"q": "ACME", "limit": 10})
    assert r.status_code == 200
    body = r.json()
    assert any("feeds.finance.yahoo.com" in u for u in calls) and any("news.google.com" in u for u in calls)
    heads = [it["headline"] for it in body["items"]]
    assert len(heads) == 3 and len(set(heads)) == 3                    # the duplicate story is merged
    assert heads[0] == "Acme to hold annual meeting next week"         # newest first
    assert all(it["label"] in LABELS and it["prediction_id"] for it in body["items"])
    assert sum(body["mood"][lab] for lab in LABELS) == 3 and -1 <= body["mood"]["net"] <= 1
    # asking again (cached) does not log the same headlines twice
    client.get("/live", params={"q": "ACME", "limit": 10})
    assert client.get("/metrics").json()["live"]["predictions_logged"] == before + 3


def test_live_endpoint_when_feeds_fail(client, monkeypatch):
    from app import news

    def offline(url, timeout):
        raise OSError("network unreachable")

    monkeypatch.setattr(news, "_download", offline)
    news._cache.clear()
    body = client.get("/live", params={"q": "oil prices"}).json()
    assert body["items"] == [] and body["sources"][0]["ok"] is False and body["mood"]["net"] == 0


# ---- Claude second opinion and comparison (the Anthropic API is faked here) --------------------------
def _fake_claude_post(body, timeout):
    head = body["messages"][0]["content"].lower()
    label = "bullish" if "jump" in head or "beats" in head else "bearish" if "cut" in head or "slide" in head else "neutral"
    return {"model": body["model"], "content": [{"type": "text", "text": f'```json\n{{"label": "{label}", "reason": "test reason"}}\n```'}]}


def test_claude_parsing():
    from app import claude

    assert claude.parse_reply('{"label": "Bullish", "reason": "beat"}') == ("bullish", "beat")
    assert claude.parse_reply("I think this is bearish.")[0] == "bearish"
    with pytest.raises(claude.ClaudeError):
        claude.parse_reply("no idea")


def test_second_opinion_endpoint(client, monkeypatch):
    from app import claude

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert client.get("/health").json()["claude_second_opinion"] is False
    assert client.post("/second-opinion", json={"headline": "Acme shares jump after record quarter"}).status_code == 400
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(claude, "_post", _fake_claude_post)
    body = client.post("/second-opinion", json={"headline": "Acme shares jump after record quarter"}).json()
    assert body["claude"]["label"] == "bullish" and body["claude"]["reason"] == "test reason"
    assert body["local"]["label"] in LABELS and body["agree"] == (body["local"]["label"] == "bullish")


def test_claude_temperature_retry(monkeypatch):
    from app import claude

    seen = []

    def picky(body, timeout):
        seen.append(dict(body))
        if "temperature" in body:
            raise claude.ClaudeError('HTTP 400: {"error": "temperature is not supported"}')
        return _fake_claude_post(body, timeout)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert claude.classify("Acme shares slide", post=picky)["label"] == "bearish"
    assert "temperature" in seen[0] and "temperature" not in seen[1]


def test_claude_comparison_uses_same_headlines():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    test = [{"text": f"Acme shares jump {i}", "label": "bullish"} for i in range(6)] + \
           [{"text": f"Acme cuts outlook {i}", "label": "bearish"} for i in range(6)] + \
           [{"text": f"Acme meeting {i}", "label": "neutral"} for i in range(6)]
    preds = {"fine_tuned": [r["label"] for r in test], "zero_shot": ["neutral"] * len(test)}
    calls = []

    def fake_classify(text):
        calls.append(text)
        if text.endswith(" 0"):
            raise RuntimeError("HTTP 401: bad key")          # not retried, left out of the comparison
        return {"label": "bullish" if "jump" in text else "neutral", "latency_ms": 5.0, "model": "fake"}

    info, rows = ev.claude_comparison(test, preds, 9, seed=1, classify=fake_classify, workers=2)
    assert info["n"] + info["failed"] == 9 and len(rows) == 9 and info["model"] == "fake"
    assert info["modes"]["fine_tuned"]["accuracy"] == 1.0                # local preds scored on the same sample
    assert set(info["modes"]) == {"fine_tuned", "zero_shot", "claude_api"}
    assert len(calls) == 9
