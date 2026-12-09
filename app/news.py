"""Live market headlines from public RSS feeds (no API key needed).

Two free sources, both plain RSS 2.0:
  * Yahoo Finance per-symbol feed: up to ~20 recent stories for one or more tickers (s=NVDA or s=NVDA,TSLA)
  * Google News search feed: the newest stories for any query, limited here to the last day

Only the search term leaves the machine; the headlines come in and are judged by the local model.
Results are cached for a short time so a busy demo page does not hammer the feeds.
"""
from __future__ import annotations

import html
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

USER_AGENT = "Mozilla/5.0 (compatible; OwnAlpha/1.0; class project)"
MAX_BYTES = 2_000_000          # never read more than 2 MB from a feed
CACHE_SECONDS = 90
TICKERS_RE = re.compile(r"^\^?[A-Za-z][A-Za-z0-9.\-=]{0,9}(,\s*\^?[A-Za-z][A-Za-z0-9.\-=]{0,9}){0,4}$")

_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def looks_like_tickers(query: str) -> bool:
    """'NVDA', 'nvda, tsla', '^GSPC', 'BTC-USD' are tickers; 'oil prices' is not."""
    q = query.strip()
    return bool(TICKERS_RE.match(q)) and " " not in q.replace(", ", ",")


def yahoo_url(tickers: str) -> str:
    symbols = ",".join(s.strip().upper() for s in tickers.split(",") if s.strip())
    return "https://feeds.finance.yahoo.com/rss/2.0/headline?" + urllib.parse.urlencode(
        {"s": symbols, "region": "US", "lang": "en-US"})


def google_url(query: str) -> str:
    return "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{query} when:1d", "hl": "en-US", "gl": "US", "ceid": "US:en"})


def _clean(text: str | None) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _iso(date_text: str | None) -> str | None:
    if not date_text:
        return None
    try:
        dt = parsedate_to_datetime(date_text)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_rss(xml_bytes: bytes, default_source: str) -> list[dict]:
    """Turn an RSS 2.0 document into [{headline, source, published, link}]."""
    root = ET.fromstring(xml_bytes)
    items = []
    for it in root.iter("item"):
        title = _clean(it.findtext("title"))
        if len(title) < 8:
            continue
        src_el = it.find("source")
        source = _clean(src_el.text) if src_el is not None and src_el.text else default_source
        # Google News appends " - Publisher" to every title; drop it, the publisher is kept separately
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].rstrip()
        items.append({
            "headline": title[:500],
            "source": source,
            "published": _iso(it.findtext("pubDate")),
            "link": (it.findtext("link") or "").strip() or None,
        })
    return items


def _download(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https hosts above)
        return resp.read(MAX_BYTES)


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def fetch_headlines(query: str, limit: int = 15, timeout: float = 8.0, download=None) -> dict:
    """Newest headlines for a ticker list or a topic, merged from the free feeds, newest first.

    Returns {"query", "fetched_at", "sources": [{"name", "ok", "count", "error"}], "items": [...]}.
    A feed that fails is reported in "sources" instead of raising, so one bad feed does not stop the other.
    """
    download = download or _download
    query = query.strip()
    key = f"{query.lower()}|{limit}"
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]

    feeds = []
    if looks_like_tickers(query):
        feeds.append(("Yahoo Finance", yahoo_url(query), "Yahoo Finance"))
        feeds.append(("Google News", google_url(" OR ".join(s.strip().upper() for s in query.split(",")) + " stock"), "Google News"))
    else:
        feeds.append(("Google News", google_url(query), "Google News"))

    sources, merged, seen = [], [], set()
    for name, url, default_source in feeds:
        try:
            items = parse_rss(download(url, timeout), default_source)
            sources.append({"name": name, "ok": True, "count": len(items), "error": None})
        except Exception as exc:  # network down, feed changed, bad XML: report it and carry on
            sources.append({"name": name, "ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        for item in items:
            k = _norm(item["headline"])
            if k and k not in seen:
                seen.add(k)
                merged.append(item)

    merged.sort(key=lambda x: x["published"] or "", reverse=True)
    result = {
        "query": query,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "items": merged[:limit],
    }
    if any(s["ok"] for s in sources):
        with _lock:
            _cache[key] = (time.time(), result)
    return result
