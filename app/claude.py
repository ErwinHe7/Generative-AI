"""Optional second opinion from Claude, a large model rented through the Anthropic API.

Off unless ANTHROPIC_API_KEY is set. Used two ways:
  * POST /second-opinion: when the local model is unsure, ask Claude about that one headline
  * scripts/evaluate.py --claude-limit N: score a sample of the test set with Claude, to compare
    the small owned model against a rented frontier model on the same headlines

Only the public headline text is sent. No desk data, archive or analyst labels leave the machine.
Uses the standard library only (no extra dependency).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .prompts import LABELS, SYSTEM_PROMPT

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class ClaudeError(RuntimeError):
    pass


def model_name() -> str:
    return os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")


def configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())


def _post(body: dict, timeout: float) -> dict:
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST", headers={
        "x-api-key": os.environ["ANTHROPIC_API_KEY"].strip(),
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:400].decode("utf-8", "replace")
        raise ClaudeError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ClaudeError(f"Could not reach the Anthropic API: {exc}") from exc


def _prompt(headline: str) -> str:
    return (f"Headline: {headline.strip()}\n"
            "Judge its likely short-term impact on the asset it mentions. Reply with JSON only, in this form: "
            '{"label": "bearish" or "bullish" or "neutral", "reason": "one short sentence"}. '
            "Do not give investment advice.")


def parse_reply(text: str) -> tuple[str, str]:
    """Pull the label (and reason) out of Claude's reply, tolerating code fences or extra words."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = str(obj.get("label", "")).strip().lower()
            if label in LABELS:
                return label, str(obj.get("reason", "")).strip()
        except json.JSONDecodeError:
            pass
    words = re.findall(r"\b(bearish|bullish|neutral)\b", text.lower())
    if not words:
        raise ClaudeError(f"No label in Claude's reply: {text[:120]!r}")
    return words[0], ""


def classify(headline: str, timeout: float = 30.0, post=None) -> dict:
    """Ask Claude for a label and a one-sentence reason. Returns {label, reason, model, latency_ms}."""
    if not configured():
        raise ClaudeError("Claude second opinion is off: set ANTHROPIC_API_KEY to turn it on.")
    post = post or _post
    body = {"model": model_name(), "max_tokens": 150, "temperature": 0, "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": _prompt(headline)}]}
    t0 = time.perf_counter()
    try:
        data = post(body, timeout)
    except ClaudeError as exc:
        if "temperature" not in str(exc):
            raise
        body.pop("temperature")              # a model that does not accept the setting: ask again without it
        data = post(body, timeout)
    text = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
    label, reason = parse_reply(text)
    return {"label": label, "reason": reason, "model": data.get("model", model_name()),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
