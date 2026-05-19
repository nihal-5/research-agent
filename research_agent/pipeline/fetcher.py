"""Tiered fetcher: httpx → Playwright → Wayback.

Strategy:
1. Try httpx (fast static fetch). If the response is 2xx and the rendered text
   looks substantive (not a JS shell), return.
2. If httpx returns thin/JS-shell content or non-2xx, escalate to Playwright
   (when enabled) to render the page.
3. If both fail, ask the Wayback Machine for the latest snapshot.

Each tier has its own asyncio timeout so a stuck page can't stall the batch.
Successful fetches are cached on disk; failures are not (might be transient).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

import httpx

from research_agent.config import Settings
from research_agent.models import FetchedPage
from research_agent.pipeline import cache

log = logging.getLogger(__name__)

_MIN_HTML_BYTES = 1500
_MIN_VISIBLE_CHARS = 400
_JS_SHELL_MARKERS = (
    "please enable javascript",
    "you need to enable javascript",
    "enable javascript to run this app",
)

# Rough visible-text ratio: helps catch SPA shells that are mostly <script>
# blocks with a thin loading message in the HTML.
_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _visible_text(html: str) -> str:
    stripped = _SCRIPT_STYLE.sub(" ", html)
    text = _TAG.sub(" ", stripped)
    return _WS.sub(" ", text).strip()


def _looks_like_js_shell(html: str) -> bool:
    if not html or len(html) < _MIN_HTML_BYTES:
        return True
    lowered_head = html[:4000].lower()
    if any(m in lowered_head for m in _JS_SHELL_MARKERS):
        return True
    text = _visible_text(html)
    if len(text) < _MIN_VISIBLE_CHARS:
        return True
    # Visible text vs total HTML ratio — SPAs are usually < 3%.
    ratio = len(text) / max(len(html), 1)
    if ratio < 0.03 and "<script" in html.lower():
        return True
    return False


def _to_id_wayback(snap_url: str) -> str:
    """Turn `/web/<ts>/<orig>` into `/web/<ts>id_/<orig>` so we get raw HTML
    without Wayback's injected toolbar."""
    parts = urlsplit(snap_url)
    m = re.match(r"^/web/([^/]+)/(.+)$", parts.path)
    if not m:
        return snap_url
    ts, rest = m.group(1), m.group(2)
    if ts.endswith("id_"):
        return snap_url
    new_path = f"/web/{ts}id_/{rest}"
    return urlunsplit((parts.scheme, parts.netloc, new_path, parts.query, parts.fragment))


class Fetcher:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._http: httpx.AsyncClient | None = None
        self._pw = None
        self._pw_browser = None
        self._pw_lock = asyncio.Lock()

    async def __aenter__(self) -> "Fetcher":
        self._http = httpx.AsyncClient(
            timeout=self.settings.fetch_timeout_seconds,
            headers={
                "User-Agent": self.settings.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._pw_browser is not None:
            try:
                await self._pw_browser.close()
            except Exception:
                pass
            self._pw_browser = None
        if self._pw is not None:
            try:
                await self._pw.stop()
            except Exception:
                pass
            self._pw = None

    # ---------- public API ----------

    async def fetch(self, url: str, *, use_cache: bool = True) -> FetchedPage:
        if use_cache:
            cached = cache.get_fetch(url)
            if cached is not None:
                log.info("Fetch cache hit %s", url)
                return FetchedPage(
                    url=url,
                    final_url=cached.get("final_url", url),
                    status=cached.get("status", 200),
                    html=cached.get("html", ""),
                    strategy=cached.get("strategy", "httpx"),
                )

        timeout = self.settings.fetch_timeout_seconds * 1.5
        page = await self._with_timeout(self._fetch_httpx(url), timeout, url, "httpx")
        if page.status == 200 and page.html and not _looks_like_js_shell(page.html):
            self._cache(page)
            return page

        if self.settings.enable_playwright:
            pw_page = await self._with_timeout(
                self._fetch_playwright(url), timeout * 2, url, "playwright"
            )
            if pw_page.status == 200 and pw_page.html and not _looks_like_js_shell(pw_page.html):
                self._cache(pw_page)
                return pw_page
            # If Playwright produced *something*, keep it as the running best.
            if pw_page.html:
                page = pw_page

        if self.settings.enable_wayback:
            wb_page = await self._with_timeout(
                self._fetch_wayback(url), timeout * 2, url, "wayback"
            )
            if wb_page.status == 200 and wb_page.html:
                self._cache(wb_page)
                return wb_page

        # Best-effort fallback even if it failed the shell check.
        if page.html:
            return page
        return FetchedPage(
            url=url, final_url=url, status=0, html="", strategy="failed",
            error=page.error or "all tiers failed",
        )

    async def fetch_many(self, urls: Iterable[str], *, concurrency: int = 5) -> list[FetchedPage]:
        sem = asyncio.Semaphore(concurrency)

        async def _one(u: str) -> FetchedPage:
            async with sem:
                try:
                    return await self.fetch(u)
                except Exception as e:
                    log.warning("Fetch error %s: %s", u, e)
                    return FetchedPage(url=u, final_url=u, status=0, html="",
                                       strategy="failed", error=str(e))

        return await asyncio.gather(*[_one(u) for u in urls])

    # ---------- internals ----------

    def _cache(self, page: FetchedPage) -> None:
        cache.set_fetch(page.url, {
            "final_url": page.final_url,
            "status": page.status,
            "html": page.html,
            "strategy": page.strategy,
        })

    async def _with_timeout(self, coro, timeout: float, url: str, label: str) -> FetchedPage:
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            log.info("%s timeout for %s after %.1fs", label, url, timeout)
            return FetchedPage(url=url, final_url=url, status=0, html="",
                               strategy=label, error="timeout")  # type: ignore[arg-type]

    # ---------- tier 1: httpx ----------

    async def _fetch_httpx(self, url: str) -> FetchedPage:
        assert self._http is not None
        try:
            r = await self._http.get(url)
            return FetchedPage(
                url=url,
                final_url=str(r.url),
                status=r.status_code,
                html=r.text if r.status_code == 200 else "",
                strategy="httpx",
                error="" if r.status_code == 200 else f"http {r.status_code}",
            )
        except httpx.HTTPError as e:
            return FetchedPage(url=url, final_url=url, status=0, html="",
                               strategy="httpx", error=str(e))

    # ---------- tier 2: Playwright ----------

    async def _ensure_playwright(self):
        if self._pw_browser is not None:
            return
        async with self._pw_lock:
            if self._pw_browser is not None:
                return
            try:
                from playwright.async_api import async_playwright
            except ImportError:
                log.warning("Playwright not installed; skipping JS fallback")
                return
            self._pw = await async_playwright().start()
            self._pw_browser = await self._pw.chromium.launch(headless=True)

    async def _fetch_playwright(self, url: str) -> FetchedPage:
        await self._ensure_playwright()
        if self._pw_browser is None:
            return FetchedPage(url=url, final_url=url, status=0, html="",
                               strategy="playwright", error="playwright unavailable")
        context = await self._pw_browser.new_context(user_agent=self.settings.user_agent)
        # Block heavy resources we don't need (images/fonts/media) for speed.
        async def _route(route):
            if route.request.resource_type in ("image", "media", "font"):
                await route.abort()
            else:
                await route.continue_()
        await context.route("**/*", _route)
        page = await context.new_page()
        try:
            resp = await page.goto(url,
                                   timeout=int(self.settings.fetch_timeout_seconds * 1000),
                                   wait_until="domcontentloaded")
            try:
                await page.wait_for_load_state("networkidle", timeout=4000)
            except Exception:
                pass
            html = await page.content()
            final_url = page.url
            status = resp.status if resp else 200
            return FetchedPage(url=url, final_url=final_url, status=status, html=html,
                               strategy="playwright")
        except Exception as e:
            return FetchedPage(url=url, final_url=url, status=0, html="",
                               strategy="playwright", error=str(e))
        finally:
            await context.close()

    # ---------- tier 3: Wayback ----------

    async def _fetch_wayback(self, url: str) -> FetchedPage:
        assert self._http is not None
        api = "https://archive.org/wayback/available"
        try:
            r = await self._http.get(api, params={"url": url})
            r.raise_for_status()
            data = r.json()
            snap = (data.get("archived_snapshots") or {}).get("closest") or {}
            if not snap.get("available") or not snap.get("url"):
                return FetchedPage(url=url, final_url=url, status=0, html="",
                                   strategy="wayback", error="no snapshot")
            snap_url = _to_id_wayback(snap["url"])
            r2 = await self._http.get(snap_url)
            return FetchedPage(
                url=url,
                final_url=snap_url,
                status=r2.status_code,
                html=r2.text if r2.status_code == 200 else "",
                strategy="wayback",
                error="" if r2.status_code == 200 else f"wayback http {r2.status_code}",
            )
        except httpx.HTTPError as e:
            return FetchedPage(url=url, final_url=url, status=0, html="",
                               strategy="wayback", error=str(e))
