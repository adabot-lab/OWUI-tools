"""Block-class fallback cascade for websearch-mcp (plan 261211, decisions D1/D2).

Two domains are walled for every free tier of `server._fetch_page`: g2.com
(DataDome) and glassdoor (Cloudflare managed challenge). The tier ladder's
cheapest HTTP passes get 403, the curl_cffi retry is blocked as well and the
CDP browser render ends in a challenge shell or an extraction stub — the
measured Batch 0 result (2026-12-11) is g2 142 chars / "g2.com" and glassdoor
410 chars / "Just a moment...", both `via=browser-render`.

This module adds the *post-ladder* degradation tiers for exactly that block
class, in the order D1 fixed from the Batch 0 ranking:

1. **zenrows** — PRIMARY, live content:
   ``GET https://api.zenrows.com/v1/?url=…&js_render=true&premium_proxy=true``
2. **browserless** — SECONDARY, fired only when the primary failed:
   ``POST https://production-sfo.browserless.io/smart-scrape`` (the captcha
   cascade; the plain ``/content`` endpoint does not clear glassdoor)
3. **wayback** — LAST, free: the availability API, then the raw (``id_``)
   snapshot of the closest day-old capture, reported with its snapshot date.

Gating rules (D2/D3):

- The cascade is *inert unless* ``USE_FALLBACK_CASCADE=yes`` — an unconfigured
  deployment behaves exactly as before.
- Each hosted tier is active only while its own key is present
  (``ZENROWS_API_KEY`` / ``BROWSERLESS_API_KEY``); an unkeyed or exhausted tier
  is skipped silently and the cascade continues. ``USE_WAYBACK_TIER=yes``
  (default) is the wayback gate, since it needs no key.
- Nothing here runs for a page outside the block class, and nothing here runs
  before the ladder has produced its own verdict (no early interception — D6
  was declined).
- A block-class host listed in ``CASCADE_WAYBACK_ONLY_DOMAINS`` (comma
  separated, default empty = inert) skips BOTH hosted tiers — both are
  measured failing on that domain — and serves from wayback alone; wayback
  off or snapshot-less degrades to the same honest ``None``.

Honesty rules:

- The caller learns which route actually served the page via ``via`` and, for
  wayback, ``wayback_snapshot_date``; a tier that did not serve is never
  reported as if it had.
- Key values never enter a log line. ZenRows echoes the whole request URL
  (key included) in client-side error messages, so exceptions are logged by
  class name only.
"""

from __future__ import annotations

import os
import re
import urllib.parse
from typing import Callable, Optional

import httpx

# ── Endpoints and timeouts ───────────────────────────────────────────────────

ZENROWS_ENDPOINT = "https://api.zenrows.com/v1/"
BROWSERLESS_ENDPOINT = "https://production-sfo.browserless.io/smart-scrape"
WAYBACK_AVAILABILITY_URL = "https://archive.org/wayback/available"

# ZenRows answers 499/CTX0001 when the client closes before its own ~180 s
# budget, and 504/CTX0002 when the API gives up on the target (g2 does).
# Read at import, like every other setting in server.py.
ZENROWS_TIMEOUT = float(os.getenv("ZENROWS_TIMEOUT", "180"))
BROWSERLESS_TIMEOUT_MS = int(os.getenv("BROWSERLESS_TIMEOUT_MS", "90000"))  # scrape timeout (query param)
BROWSERLESS_HTTP_TIMEOUT = float(os.getenv("BROWSERLESS_HTTP_TIMEOUT", "120"))  # client budget, above it
WAYBACK_TIMEOUT = float(os.getenv("WAYBACK_TIMEOUT", "30"))

# Full stack per the Batch 0 probe: js_render + premium_proxy cleared glassdoor
# and indeed. `mode=auto` cannot be combined with these (REQS004) and was not
# better on the block class, so the explicit manual configuration is used.
_ZENROWS_PARAMS = {"js_render": "true", "premium_proxy": "true"}

# ── Environment gates (read lazily: the server reads env at import, tests set it per case) ──

CASCADE_ENV = "USE_FALLBACK_CASCADE"
ZENROWS_KEY_ENV = "ZENROWS_API_KEY"
BROWSERLESS_KEY_ENV = "BROWSERLESS_API_KEY"
WAYBACK_ENV = "USE_WAYBACK_TIER"
WAYBACK_ONLY_DOMAINS_ENV = "CASCADE_WAYBACK_ONLY_DOMAINS"

_TRUTHY = ("yes", "true", "1", "on")


def _flag(name: str, default: str) -> bool:
    return (os.getenv(name, default) or "").strip().lower() in _TRUTHY


def cascade_enabled() -> bool:
    """True when the whole cascade is switched on (default: off)."""
    return _flag(CASCADE_ENV, "no")


def wayback_enabled() -> bool:
    """True when the free wayback tier may be used (default: on, once the cascade runs)."""
    return _flag(WAYBACK_ENV, "yes")


def zenrows_key() -> Optional[str]:
    """The ZenRows key, or None when the tier is unkeyed (→ inactive)."""
    return (os.getenv(ZENROWS_KEY_ENV) or "").strip() or None


def browserless_key() -> Optional[str]:
    """The Browserless token, or None when the tier is unkeyed (→ inactive)."""
    return (os.getenv(BROWSERLESS_KEY_ENV) or "").strip() or None


def wayback_only_domains() -> list[str]:
    """Block-class domains that skip both hosted tiers (comma-split, stripped,
    lowercased; empty list when unset = the route is fully inert)."""
    raw = os.getenv(WAYBACK_ONLY_DOMAINS_ENV, "")
    return [d for d in (part.strip().lower() for part in raw.split(",")) if d]


def is_wayback_only(url: str) -> bool:
    """True when ``url``'s host is a listed wayback-only domain or a
    subdomain of one (``host == d or host.endswith("." + d)``)."""
    listed = wayback_only_domains()
    if not listed:
        return False
    try:
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in listed)


def config_summary() -> dict:
    """Key *presence* only — never a key value — for health_check and deploy
    checks; ``wayback_only_domains`` carries domain names, not secrets."""
    return {
        "enabled": cascade_enabled(),
        "zenrows": zenrows_key() is not None,
        "browserless": browserless_key() is not None,
        "wayback": wayback_enabled(),
        "wayback_only_domains": wayback_only_domains(),
        "reddit_route": cascade_enabled() and browserless_key() is not None,
    }


# ── Block class ──────────────────────────────────────────────────────────────

# g2.com and glassdoor only. indeed is deliberately absent: it returns real
# content through the free browser-bounce route, so a cheap 403 there must
# never spend hosted credits (Batch 0 control row, premise drift 2026-12-11).
def is_block_class(url: str) -> bool:
    """True when ``url`` belongs to the walled class this cascade serves."""
    try:
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "g2.com" or host.endswith(".g2.com"):
        return True
    # Glassdoor runs per-country domains (glassdoor.com, .de, .co.uk, …).
    return host.startswith("glassdoor.") or ".glassdoor." in host


# ── Blocked / stub detection ─────────────────────────────────────────────────

EMPTY_EXTRACTION_CHARS = 500  # mirrors server._EMPTY_EXTRACT_CHARS
# The literal fallback _clean_html emits when every extractor came up empty.
EXTRACTION_STUB_MARKER = "page content could not be extracted"

# Challenge fingerprints seen on the block class (cf-mitigated / DataDome
# interstitials). `access denied` and `unusual traffic` catch WAF rule pages
# that render as short prose instead of a challenge form.
CHALLENGE_MARKERS = (
    "just a moment",
    "checking your browser",
    "attention required",
    "verify you are human",
    "humans only",
    "enable javascript and cookies",
    "you have been blocked",
    "you've been blocked",
    "unusual traffic",
    "access denied",
)


def detect_block(title: Optional[str], cleaned: Optional[str]) -> bool:
    """True when a fetch result is a challenge stub / empty extraction.

    Keys on the FINAL result of the ladder (title + extracted text), never on a
    cheap intermediate 403 — a 403 alone says nothing about whether a free
    route still serves the page (D6 was declined for exactly that reason).
    """
    text = (cleaned or "").strip()
    if len(text) < EMPTY_EXTRACTION_CHARS:
        return True
    lowered = text.lower()
    if EXTRACTION_STUB_MARKER in lowered:
        return True
    if any(marker in lowered for marker in CHALLENGE_MARKERS):
        return True
    title_lower = (title or "").strip().lower()
    return any(marker in title_lower for marker in CHALLENGE_MARKERS)


# ── HTTP plumbing ────────────────────────────────────────────────────────────

def _client(timeout: float) -> httpx.AsyncClient:
    """Async client factory — a seam tests replace with a MockTransport."""
    return httpx.AsyncClient(timeout=timeout, follow_redirects=True)


def _grade(html: Optional[str], url: str, clean: Callable[[str, str], str]) -> bool:
    """True when fetched HTML extracts to usable, non-challenge content."""
    if not html:
        return False
    try:
        cleaned = clean(html, url)
    except Exception:
        return False
    return not detect_block("", cleaned)


# ── Tier 1: ZenRows (primary) ────────────────────────────────────────────────

async def _zenrows_fetch(url: str, key: str,
                         clean: Callable[[str, str], str]) -> Optional[dict]:
    """Primary hosted tier. Any failure returns None so the cascade continues."""
    params = {"url": url, "apikey": key, **_ZENROWS_PARAMS}
    try:
        async with _client(ZENROWS_TIMEOUT) as client:
            resp = await client.get(ZENROWS_ENDPOINT, params=params)
    except Exception as exc:  # timeout, connect error, …
        # Class name only: httpx puts the full request URL (and the key) in
        # its exception text.
        print(f"fallback: zenrows request failed ({type(exc).__name__}) for {url}",
              flush=True)
        return None
    if resp.status_code != 200:
        # 402 = credits exhausted, 400 REQS* = policy refusal, 422/504 = no
        # usable content — all of them hand over to the secondary.
        print(f"fallback: zenrows HTTP {resp.status_code} for {url}", flush=True)
        return None
    if not _grade(resp.text, url, clean):
        print(f"fallback: zenrows returned a blocked/empty page for {url}", flush=True)
        return None
    return {"html": resp.text, "via": "zenrows"}


# ── Tier 2: Browserless /smart-scrape (secondary) ────────────────────────────

async def _browserless_fetch(url: str, key: str,
                             clean: Callable[[str, str], str]) -> Optional[dict]:
    """Secondary hosted tier. Only reached when the primary did not serve."""
    try:
        async with _client(BROWSERLESS_HTTP_TIMEOUT) as client:
            resp = await client.post(
                BROWSERLESS_ENDPOINT,
                params={"token": key, "timeout": str(BROWSERLESS_TIMEOUT_MS)},
                json={"url": url, "formats": ["html"]},
            )
    except Exception as exc:  # token travels in the query string — class name only
        print(f"fallback: browserless request failed ({type(exc).__name__}) for {url}",
              flush=True)
        return None
    if resp.status_code != 200:
        print(f"fallback: browserless HTTP {resp.status_code} for {url}", flush=True)
        return None
    try:
        payload = resp.json()
    except Exception:
        payload = None
    if not isinstance(payload, dict):
        print(f"fallback: browserless non-JSON body for {url}", flush=True)
        return None
    if not payload.get("ok") or int(payload.get("statusCode") or 0) != 200:
        # ok=false carries the cascade's own verdict (e.g. browser-captcha
        # still hitting the DataDome interstitial on g2).
        print(f"fallback: browserless not ok (strategy={payload.get('strategy')!r}, "
              f"status={payload.get('statusCode')!r}) for {url}", flush=True)
        return None
    html = payload.get("content")
    if not _grade(html, url, clean):
        print(f"fallback: browserless returned a blocked/empty page for {url}", flush=True)
        return None
    # metadata (title, description, …) rides on every successful
    # smart-scrape response regardless of `formats`; onlyMainContent strips
    # <head> from `content`, so it is the only title source for the reddit
    # route (plan 261214b D1). Additive key: cascade consumers ignore it.
    return {"html": html, "via": "browserless", "metadata": payload.get("metadata")}


# ── Tier 3: Wayback (last, free) ─────────────────────────────────────────────

_SNAPSHOT_PATH_RE = re.compile(r"/web/(\d{14})(?:[a-z]{2}_)?/", re.I)


def raw_snapshot_url(snapshot_url: str) -> str:
    """Point a Wayback snapshot URL at the raw capture (``id_`` suffix).

    Without the suffix the response is Wayback's own wrapper (toolbar, injected
    base href, rewritten links); the raw form yields the archived document so
    extraction sees what the page actually looked like.
    """
    return _SNAPSHOT_PATH_RE.sub(lambda m: f"/web/{m.group(1)}id_/", snapshot_url, count=1)


def snapshot_date(timestamp: Optional[str]) -> Optional[str]:
    """``20261203043323`` → ``2026-12-03`` (None when the stamp is unusable)."""
    stamp = (timestamp or "").strip()
    if len(stamp) < 8 or not stamp[:8].isdigit():
        return None
    return f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}"


async def _wayback_fetch(url: str,
                         clean: Callable[[str, str], str]) -> Optional[dict]:
    """Last-resort degradation tier: the closest archived snapshot of ``url``."""
    try:
        async with _client(WAYBACK_TIMEOUT) as client:
            availability = await client.get(WAYBACK_AVAILABILITY_URL, params={"url": url})
            data = availability.json()
    except Exception as exc:
        print(f"fallback: wayback lookup failed ({type(exc).__name__}) for {url}",
              flush=True)
        return None
    if availability.status_code != 200 or not isinstance(data, dict):
        print(f"fallback: wayback lookup HTTP {availability.status_code} for {url}",
              flush=True)
        return None
    snap = (data.get("archived_snapshots") or {}).get("closest") or {}
    snapshot_url = snap.get("url") or ""
    if not snap.get("available") or not snapshot_url:
        print(f"fallback: wayback has no snapshot for {url}", flush=True)
        return None

    try:
        async with _client(WAYBACK_TIMEOUT) as client:
            resp = await client.get(raw_snapshot_url(snapshot_url))
    except Exception as exc:
        print(f"fallback: wayback snapshot fetch failed ({type(exc).__name__}) for {url}",
              flush=True)
        return None
    if resp.status_code != 200:
        print(f"fallback: wayback snapshot HTTP {resp.status_code} for {url}", flush=True)
        return None
    if not _grade(resp.text, url, clean):
        print(f"fallback: wayback snapshot is a blocked/empty page for {url}", flush=True)
        return None
    return {
        "html": resp.text,
        "via": "wayback",
        "wayback_snapshot_date": snapshot_date(snap.get("timestamp")),
    }


# ── Cascade ──────────────────────────────────────────────────────────────────

async def run_cascade(url: str, clean: Callable[[str, str], str]) -> Optional[dict]:
    """Try the env-gated tiers in D1 order; return the first that serves, else None.

    ``clean`` is the server's HTML→text extractor, injected so this module owns
    no extraction policy of its own (the tiers are graded with the same
    extractor the caller will use).

    Returns ``{"html", "via"}`` — plus ``"wayback_snapshot_date"`` for wayback —
    or None when the cascade is off, the URL is not in the block class, or every
    eligible tier failed. Never raises.
    """
    if not cascade_enabled() or not is_block_class(url):
        return None

    if is_wayback_only(url):
        # Both hosted tiers are measured failing on this domain — skip the
        # burn and serve from the free wayback tier alone (an honest None
        # when wayback cannot serve either).
        print(f"fallback: wayback-only route (hosted tiers skipped) for {url}",
              flush=True)
        if wayback_enabled():
            return await _wayback_fetch(url, clean)
        return None

    key = zenrows_key()
    if key:
        served = await _zenrows_fetch(url, key, clean)
        if served is not None:
            return served

    token = browserless_key()
    if token:
        served = await _browserless_fetch(url, token, clean)
        if served is not None:
            return served

    if wayback_enabled():
        served = await _wayback_fetch(url, clean)
        if served is not None:
            return served

    return None


# ── Reddit route (interceptor-level, plan 261214) ───────────────────────────

async def run_reddit_route(url: str,
                           clean: Callable[[str, str], str]) -> Optional[dict]:
    """Hosted route for Reddit URLs intercepted by `server._fetch_page`.

    Reddit is walled for every free tier (feeds retired upstream; the direct
    site is bot-management class) but cleared by Browserless `/smart-scrape`
    (Batch 0 rerun 2026-12-11: 3/3 threads + the listing, 2–3 units each).
    ZenRows is skipped on purpose — 1/3 threads via the raw API at 25 credits
    and 24–85 s is strictly worse; Wayback holds no Reddit thread snapshots.
    Same gating as the cascade: inert unless `USE_FALLBACK_CASCADE=yes`, and
    active only while `BROWSERLESS_API_KEY` is present. Never raises.
    """
    if not cascade_enabled():
        return None
    token = browserless_key()
    if not token:
        return None
    return await _browserless_fetch(url, token, clean)
