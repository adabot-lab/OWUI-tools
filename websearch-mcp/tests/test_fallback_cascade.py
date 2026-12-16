"""Tests for the block-class fallback cascade (fallback_cascade.py + server wiring).

Plain pytest layout (no __init__.py); async helpers run through asyncio.run()
inside sync tests, matching tests/test_escalation.py. HTTP is faked with
httpx.MockTransport so no test ever reaches a hosted service, and the keys used
here are obvious dummies.

Covered: block-class detection, absent-key gating, failover propagation
(primary 402 / timeout / still-blocked → secondary; both fail → wayback),
honest `via` (+ snapshot date) reporting, no key value in any log line, and
byte-for-byte unchanged behaviour on ordinary pages.
"""

import asyncio

import httpx
import pytest

import fallback_cascade as fc
import server

ZENROWS_HOST = "api.zenrows.com"
BROWSERLESS_HOST = "production-sfo.browserless.io"
WAYBACK_API_HOST = "archive.org"
WAYBACK_SNAPSHOT_HOST = "web.archive.org"

FAKE_ZENROWS_KEY = "dummy-zenrows-key-not-real"
FAKE_BROWSERLESS_KEY = "dummy-browserless-token-not-real"

_CLEAN = server._clean_html

_REAL_BODY = "The quick brown fox jumps over the lazy dog. " * 60
GOOD_HTML = (
    "<html><head><title>Companies &amp; Reviews | Glassdoor</title></head>"
    f"<body><article><p>{_REAL_BODY}</p></article></body></html>"
)
CHALLENGE_HTML = (
    "<html><head><title>Just a moment...</title></head>"
    "<body><div id='challenge-running'>Checking your browser</div></body></html>"
)
ORDINARY_HTML = (
    "<html><head><title>Example Domain</title></head><body>"
    "<article><h1>Example Domain</h1>"
    f"<p>{_REAL_BODY}</p></article></body></html>"
)
SNAPSHOT_URL = "http://web.archive.org/web/20261203043323/https://www.g2.com/"


# ── fixtures / helpers ───────────────────────────────────────────────────────

def _gate_cascade(monkeypatch, *, enabled=True, zenrows=None, browserless=None,
                  wayback=True):
    """Set the cascade's env gates for one test (keys by value, dummies only)."""
    monkeypatch.setenv("USE_FALLBACK_CASCADE", "yes" if enabled else "no")
    monkeypatch.setenv("USE_WAYBACK_TIER", "yes" if wayback else "no")
    for name, value in (("ZENROWS_API_KEY", zenrows),
                        ("BROWSERLESS_API_KEY", browserless)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _patch_httpx(monkeypatch, handler):
    """Point every httpx.AsyncClient at one MockTransport (server ladder + tiers)."""
    original = httpx.AsyncClient

    def patched(*args, **kwargs):
        kwargs.pop("timeout", None)
        kwargs["transport"] = httpx.MockTransport(handler)
        return original(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched)


class Recorder:
    """Records every requested URL and answers through a per-host table."""

    def __init__(self, routes):
        self.routes = routes
        self.urls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url))
        host = request.url.host
        if host not in self.routes:
            raise AssertionError(f"unexpected request to {host}: {request.url}")
        route = self.routes[host]
        return route(request) if callable(route) else route

    def hosts(self):
        return [httpx.URL(u).host for u in self.urls]


def _ok_json(payload):
    return httpx.Response(200, json=payload)


BROWSERLESS_OK = _ok_json({"ok": True, "statusCode": 200,
                           "strategy": "browser-captcha", "content": GOOD_HTML})
BROWSERLESS_BLOCKED = _ok_json({"ok": False, "statusCode": 403,
                                "strategy": "browser-captcha", "message": "interstitial"})
WAYBACK_AVAILABLE = _ok_json({"archived_snapshots": {"closest": {
    "available": True, "status": "200", "url": SNAPSHOT_URL,
    "timestamp": "20261203043323"}}})
WAYBACK_MISSING = _ok_json({"archived_snapshots": {}})


# ── extractor sanity (the grading baseline every other test leans on) ────────

def test_extractor_baseline_lengths():
    assert len(_CLEAN(GOOD_HTML, "https://www.g2.com/")) >= fc.EMPTY_EXTRACTION_CHARS
    assert len(_CLEAN(CHALLENGE_HTML, "https://www.g2.com/")) < fc.EMPTY_EXTRACTION_CHARS


# ── block-class detection ────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "https://g2.com/",
    "https://www.g2.com/products/slack/reviews",
    "https://glassdoor.com/Reviews/index.htm",
    "https://www.glassdoor.de/Reviews/index.htm",
    "https://glassdoor.co.uk/",
])
def test_is_block_class_true(url):
    assert fc.is_block_class(url) is True


@pytest.mark.parametrize("url", [
    "https://www.indeed.com/jobs?q=python",
    "https://de.indeed.com/jobs?q=python&l=Berlin",
    "https://example.com/",
    "https://www.reddit.com/r/webscraping/",
    "https://notg2.com.example.org/",
    "",
    "not a url",
])
def test_is_block_class_false(url):
    # indeed is deliberately excluded: browser-bounce serves it free, so a 403
    # there must never spend hosted credits.
    assert fc.is_block_class(url) is False


# ── blocked / stub detection ─────────────────────────────────────────────────

def test_detect_block_extraction_stub():
    stub = "Page content could not be extracted from https://www.g2.com/. The page may ..."
    assert fc.detect_block("g2.com", stub) is True


def test_detect_block_challenge_title():
    assert fc.detect_block("Just a moment...", _REAL_BODY) is True


def test_detect_block_empty_extraction():
    assert fc.detect_block("", "") is True
    assert fc.detect_block("", None) is True


def test_detect_block_challenge_phrase_in_text():
    text = ("Please enable JavaScript and cookies to continue. " * 30)
    assert fc.detect_block("Security | Glassdoor", text) is True


def test_detect_block_real_content():
    assert fc.detect_block("Companies & Reviews | Glassdoor", _REAL_BODY) is False


# ── wayback URL/date helpers ────────────────────────────────────────────────

def test_raw_snapshot_url_rewrites_to_raw_capture():
    assert fc.raw_snapshot_url(SNAPSHOT_URL) == (
        "http://web.archive.org/web/20261203043323id_/https://www.g2.com/"
    )


def test_raw_snapshot_url_keeps_existing_suffix():
    already = "http://web.archive.org/web/20261203043323id_/https://www.g2.com/"
    assert fc.raw_snapshot_url(already) == already


def test_raw_snapshot_url_without_stamp_is_unchanged():
    plain = "https://web.archive.org/web/abc/https://www.g2.com/"
    assert fc.raw_snapshot_url(plain) == plain


def test_snapshot_date_formats_day():
    assert fc.snapshot_date("20261203043323") == "2026-12-03"


def test_snapshot_date_rejects_garbage():
    assert fc.snapshot_date("") is None
    assert fc.snapshot_date(None) is None
    assert fc.snapshot_date("abc") is None


# ── config summary exposes presence, never values ───────────────────────────

def test_config_summary_presence_only(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=None, wayback=True)
    summary = fc.config_summary()
    assert summary == {"enabled": True, "zenrows": True,
                       "browserless": False, "wayback": True,
                       "wayback_only_domains": [],
                       "reddit_route": False}
    assert FAKE_ZENROWS_KEY not in repr(summary)


def test_config_summary_reddit_route_gate(monkeypatch):
    """reddit_route is exactly: cascade enabled AND Browserless keyed (D6)."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=None,
                  browserless=FAKE_BROWSERLESS_KEY, wayback=True)
    assert fc.config_summary()["reddit_route"] is True

    _gate_cascade(monkeypatch, enabled=False, zenrows=None,
                  browserless=FAKE_BROWSERLESS_KEY)
    assert fc.config_summary()["reddit_route"] is False

    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=None, wayback=True)
    summary = fc.config_summary()
    assert summary["reddit_route"] is False
    assert FAKE_BROWSERLESS_KEY not in repr(summary)


# ── gating: cascade off / non-block-class / keys absent ─────────────────────

def test_cascade_off_by_default(monkeypatch):
    monkeypatch.delenv("USE_FALLBACK_CASCADE", raising=False)
    monkeypatch.setenv("ZENROWS_API_KEY", FAKE_ZENROWS_KEY)
    monkeypatch.setenv("BROWSERLESS_API_KEY", FAKE_BROWSERLESS_KEY)
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert fc.cascade_enabled() is False
    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None
    assert recorder.urls == []  # not one request leaves the process


def test_cascade_skips_non_block_class(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.indeed.com/jobs?q=python",
                                      _CLEAN)) is None
    assert recorder.urls == []


# ── failover propagation and honest `via` ───────────────────────────────────

def test_primary_serves_and_secondary_is_untouched(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK,
                         WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML)})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "zenrows"
    assert "wayback_snapshot_date" not in served
    assert recorder.hosts() == [ZENROWS_HOST]


def test_unkeyed_primary_skipped_secondary_serves(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "browserless"
    assert ZENROWS_HOST not in recorder.hosts()


def test_primary_402_hands_over_to_secondary(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({
        ZENROWS_HOST: httpx.Response(402, json={"code": "POLICY_MAX_CREDITS_EXCEEDED"}),
        BROWSERLESS_HOST: BROWSERLESS_OK,
    })
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://glassdoor.com/Reviews/index.htm", _CLEAN))
    assert served["via"] == "browserless"
    assert recorder.hosts() == [ZENROWS_HOST, BROWSERLESS_HOST]


def test_primary_timeout_hands_over_to_secondary(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)

    def zenrows_timeout(request):
        raise httpx.ConnectTimeout("boom", request=request)

    recorder = Recorder({ZENROWS_HOST: zenrows_timeout,
                         BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "browserless"
    assert recorder.hosts() == [ZENROWS_HOST, BROWSERLESS_HOST]


def test_primary_still_blocked_hands_over_to_secondary(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({ZENROWS_HOST: httpx.Response(200, text=CHALLENGE_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "browserless"
    assert recorder.hosts() == [ZENROWS_HOST, BROWSERLESS_HOST]


def test_both_hosted_fail_wayback_serves_with_snapshot_date(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY, wayback=True)
    recorder = Recorder({
        ZENROWS_HOST: httpx.Response(504, json={"code": "CTX0002"}),
        BROWSERLESS_HOST: BROWSERLESS_BLOCKED,
        WAYBACK_API_HOST: WAYBACK_AVAILABLE,
        WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML),
    })
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "wayback"
    assert served["wayback_snapshot_date"] == "2026-12-03"
    # the raw (id_) capture is requested, not the toolbar wrapper
    assert any("/20261203043323id_/" in u for u in recorder.urls)


def test_all_hosted_unkeyed_wayback_serves(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None, browserless=None,
                  wayback=True)
    recorder = Recorder({WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML)})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN))
    assert served["via"] == "wayback"
    assert recorder.hosts() == [WAYBACK_API_HOST, WAYBACK_SNAPSHOT_HOST]


def test_wayback_disabled_returns_none(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None, browserless=None,
                  wayback=False)
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None
    assert recorder.urls == []


def test_wayback_without_snapshot_returns_none(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None, browserless=None,
                  wayback=True)
    recorder = Recorder({WAYBACK_API_HOST: WAYBACK_MISSING})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None


def test_wayback_snapshot_rejected_when_still_blocked(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None, browserless=None,
                  wayback=True)
    recorder = Recorder({WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=CHALLENGE_HTML)})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None


def test_key_value_never_reaches_a_log_line(monkeypatch, capsys):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=None, wayback=False)

    def boom(request):
        raise httpx.ConnectError(f"failed for {request.url}", request=request)

    recorder = Recorder({ZENROWS_HOST: boom})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None
    captured = capsys.readouterr()
    assert "zenrows request failed" in captured.out
    # The httpx exception text echoes the full request URL including the key —
    # the log must carry the exception class only.
    assert FAKE_ZENROWS_KEY not in captured.out + captured.err


def test_httpx_loggers_suppress_request_urls(capsys):
    """uvicorn's logging config exposes httpx INFO lines with full URLs/keys."""
    import logging

    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING

    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    root = logging.getLogger()
    handler = Capture()
    old_level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    try:
        logging.getLogger("httpx").info(
            "HTTP Request: GET https://api.zenrows.com/v1/?url=https://www.g2.com/"
            "&apikey=%s&js_render=true", FAKE_ZENROWS_KEY)
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)

    assert not records
    assert FAKE_ZENROWS_KEY not in capsys.readouterr().err


# ── wayback-only domain route (CASCADE_WAYBACK_ONLY_DOMAINS) ────────────────

def test_wayback_only_domain_skips_both_hosted_tiers(monkeypatch):
    """Both hosted keys present, yet zero hosted requests — wayback serves."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY, wayback=True)
    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", "g2.com")
    recorder = Recorder({ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK,
                         WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML)})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(
        fc.run_cascade("https://www.g2.com/products/notion/reviews", _CLEAN))
    assert served["via"] == "wayback"
    assert served["wayback_snapshot_date"] == "2026-12-03"
    assert recorder.hosts() == [WAYBACK_API_HOST, WAYBACK_SNAPSHOT_HOST]


def test_wayback_only_matches_domain_boundaries(monkeypatch):
    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", " G2.com ,, glassdoor.com ")
    # comma-split, strip, drop empties, lowercase (D1 list semantics)
    assert fc.wayback_only_domains() == ["g2.com", "glassdoor.com"]

    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", "g2.com")
    for url in ("https://g2.com/",
                "https://www.g2.com/products/slack/reviews",
                "https://sub.g2.com/page"):
        assert fc.is_wayback_only(url) is True, url
    for url in ("https://notg2.com/",
                "https://g2.com.evil.com/",
                "https://glassdoor.com/Reviews/index.htm"):
        assert fc.is_wayback_only(url) is False, url


def test_wayback_only_with_wayback_disabled_returns_none(monkeypatch, capsys):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY, wayback=False)
    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", "g2.com")
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_cascade("https://www.g2.com/", _CLEAN)) is None
    assert recorder.urls == []  # zero requests — hosted tiers included
    captured = capsys.readouterr()
    assert "wayback-only route (hosted tiers skipped)" in captured.out


def test_wayback_only_glassdoor_keeps_full_cascade(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY, wayback=True)
    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", "g2.com")
    recorder = Recorder({ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK,
                         WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML)})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(
        fc.run_cascade("https://glassdoor.com/Reviews/index.htm", _CLEAN))
    assert served["via"] == "zenrows"  # primary first — cascade order preserved
    assert recorder.hosts() == [ZENROWS_HOST]


def test_wayback_only_domains_default_inert(monkeypatch):
    """Unset knob = behavior unchanged: no list, no match, empty summary key."""
    monkeypatch.delenv("CASCADE_WAYBACK_ONLY_DOMAINS", raising=False)
    assert fc.wayback_only_domains() == []
    assert fc.is_wayback_only("https://www.g2.com/") is False
    assert fc.config_summary()["wayback_only_domains"] == []


# ── server wiring: ordinary pages are untouched ─────────────────────────────

def _ordinary_routes():
    return {h: httpx.Response(200, text=ORDINARY_HTML)
            for h in ("example.com", "www.example.com")}


def test_fetch_page_ordinary_page_identical_with_cascade_on_and_off(monkeypatch):
    url = "https://example.com/"

    # Cascade OFF: the pre-change code path.
    off_recorder = Recorder(_ordinary_routes())
    with monkeypatch.context() as phase:
        _gate_cascade(phase, enabled=False)
        _patch_httpx(phase, off_recorder)
        off = asyncio.run(server._fetch_page(url))

    # Cascade ON with both keys set: an ordinary page must still not change.
    on_recorder = Recorder(_ordinary_routes())
    with monkeypatch.context() as phase:
        _gate_cascade(phase, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                      browserless=FAKE_BROWSERLESS_KEY)
        _patch_httpx(phase, on_recorder)
        on = asyncio.run(server._fetch_page(url))

    assert on == off
    assert set(on) == {"url", "title", "content", "content_length", "truncated"}
    assert on["title"] == "Example Domain"
    assert "Page content could not be extracted" not in on["content"]
    # No hosted tier was contacted for an ordinary page.
    assert set(on_recorder.hosts()) == {"example.com"}


def test_fetch_page_block_class_stub_served_by_cascade(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    monkeypatch.setattr(server, "USE_BROWSER_TIER", False)
    recorder = Recorder({"www.g2.com": httpx.Response(200, text=CHALLENGE_HTML),
                         ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    result = asyncio.run(server._fetch_page("https://www.g2.com/products/x/reviews"))
    assert result["via"] == "zenrows"
    assert result["title"] == "Companies & Reviews | Glassdoor"
    assert len(result["content"]) >= fc.EMPTY_EXTRACTION_CHARS
    assert "wayback_snapshot_date" not in result


def test_fetch_page_block_class_ladder_failure_served_by_wayback(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None, browserless=None,
                  wayback=True)
    monkeypatch.setattr(server, "USE_BROWSER_TIER", False)
    recorder = Recorder({"www.g2.com": httpx.Response(403, text="blocked"),
                         WAYBACK_API_HOST: WAYBACK_AVAILABLE,
                         WAYBACK_SNAPSHOT_HOST: httpx.Response(200, text=GOOD_HTML)})
    _patch_httpx(monkeypatch, recorder)

    result = asyncio.run(server._fetch_page("https://www.g2.com/"))
    assert result["via"] == "wayback"
    assert result["wayback_snapshot_date"] == "2026-12-03"
    assert "Failed to fetch page" not in result["content"]


def test_fetch_page_block_class_without_keys_keeps_ladder_result(monkeypatch):
    """Cascade on but no key and wayback off → exactly the pre-change result."""
    url = "https://www.g2.com/"

    _gate_cascade(monkeypatch, enabled=False)
    monkeypatch.setattr(server, "USE_BROWSER_TIER", False)
    off_recorder = Recorder({"www.g2.com": httpx.Response(200, text=CHALLENGE_HTML)})
    with monkeypatch.context() as phase:
        _gate_cascade(phase, enabled=False)
        _patch_httpx(phase, off_recorder)
        off = asyncio.run(server._fetch_page(url))

    on_recorder = Recorder({"www.g2.com": httpx.Response(200, text=CHALLENGE_HTML)})
    with monkeypatch.context() as phase:
        _gate_cascade(phase, enabled=True, zenrows=None, browserless=None,
                      wayback=False)
        _patch_httpx(phase, on_recorder)
        on = asyncio.run(server._fetch_page(url))

    assert on == off
    assert set(on) == {"url", "title", "content", "content_length", "truncated"}
    assert set(on_recorder.hosts()) == {"www.g2.com"}


def test_fetch_page_indeed_never_reaches_the_cascade(monkeypatch):
    """indeed is out of the block class even when its result looks blocked."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    monkeypatch.setattr(server, "USE_BROWSER_TIER", False)
    recorder = Recorder({"www.indeed.com": httpx.Response(200, text=CHALLENGE_HTML),
                         ZENROWS_HOST: httpx.Response(200, text=GOOD_HTML),
                         BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    result = asyncio.run(server._fetch_page("https://www.indeed.com/jobs?q=python"))
    assert "via" not in result
    assert recorder.hosts() == ["www.indeed.com"] * len(recorder.urls)


def test_health_check_reports_cascade_presence_only(monkeypatch):
    import json

    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=None, wayback=True)
    monkeypatch.setenv("CASCADE_WAYBACK_ONLY_DOMAINS", "g2.com")
    monkeypatch.setattr(server, "USE_SEARXNG_SEARCH", False)
    monkeypatch.setattr(server, "USE_REDDIT_BACKEND", False)

    payload = json.loads(asyncio.run(server.health_check()))
    assert payload["config"]["FALLBACK_CASCADE"] == {
        "enabled": True, "zenrows": True, "browserless": False, "wayback": True,
        "wayback_only_domains": ["g2.com"],
        "reddit_route": False,
    }
    assert FAKE_ZENROWS_KEY not in json.dumps(payload)


# ── Reddit route (interceptor-level entry point, plan 261214) ────────────────

REDDIT_THREAD_URL = (
    "https://www.reddit.com/r/webscraping/comments/1cqyr0q/fight_with_cloudflare"
)


def _browserless_boom(request):
    raise httpx.ConnectError(f"failed for {request.url}", request=request)


def test_reddit_route_off_with_cascade(monkeypatch):
    _gate_cascade(monkeypatch, enabled=False, browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN)) is None
    assert recorder.urls == []  # not one request leaves the process


def test_reddit_route_without_browserless_key(monkeypatch):
    """ZenRows being keyed must not matter — the route is Browserless-only."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=None)
    recorder = Recorder({})
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN)) is None
    assert recorder.urls == []


def test_reddit_route_served_by_browserless(monkeypatch):
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    recorder = Recorder({BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN))
    assert served["via"] == "browserless"
    assert served["html"] == GOOD_HTML
    assert served["metadata"] is None  # additive key present, mock omits it
    assert recorder.hosts() == [BROWSERLESS_HOST]  # no ZenRows, no Wayback


def test_reddit_route_returns_metadata(monkeypatch):
    """metadata rides the served dict untouched — the reddit route's title source."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)
    payload = {"ok": True, "statusCode": 200, "strategy": "browser-captcha",
               "content": GOOD_HTML,
               "metadata": {"title": "T", "description": "d"}}
    recorder = Recorder({BROWSERLESS_HOST: _ok_json(payload)})
    _patch_httpx(monkeypatch, recorder)

    served = asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN))
    assert served["via"] == "browserless"
    assert served["metadata"] == {"title": "T", "description": "d"}


@pytest.mark.parametrize("case", ["ok_false", "non_200", "transport_error",
                                  "blocked_content"])
def test_reddit_route_failures_return_none(monkeypatch, case):
    _gate_cascade(monkeypatch, enabled=True, zenrows=None,
                  browserless=FAKE_BROWSERLESS_KEY)
    routes = {
        "ok_false": {BROWSERLESS_HOST: BROWSERLESS_BLOCKED},
        "non_200": {BROWSERLESS_HOST: httpx.Response(500, text="boom")},
        "transport_error": {BROWSERLESS_HOST: _browserless_boom},
        "blocked_content": {BROWSERLESS_HOST: _ok_json({
            "ok": True, "statusCode": 200, "strategy": "browser-captcha",
            "content": CHALLENGE_HTML})},
    }
    recorder = Recorder(routes[case])
    _patch_httpx(monkeypatch, recorder)

    assert asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN)) is None


def test_reddit_route_never_touches_zenrows(monkeypatch):
    """Mechanical pin on D1: ZenRows must never fire for a reddit URL."""
    _gate_cascade(monkeypatch, enabled=True, zenrows=FAKE_ZENROWS_KEY,
                  browserless=FAKE_BROWSERLESS_KEY)

    async def forbidden(*a, **k):
        raise AssertionError("ZenRows must never fire for a reddit URL (D1)")

    monkeypatch.setattr(fc, "_zenrows_fetch", forbidden)
    recorder = Recorder({BROWSERLESS_HOST: BROWSERLESS_OK})
    _patch_httpx(monkeypatch, recorder)
    served = asyncio.run(fc.run_reddit_route(REDDIT_THREAD_URL, _CLEAN))
    assert served is not None
    assert served["via"] == "browserless"
