"""Thin async client for a self-hosted SearXNG instance.

We hit the JSON API (?format=json) and normalize results into SearchResult
objects. The client also dedupes by URL and filters out blocked domains.
"""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlparse

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from research_agent.config import Settings
from research_agent.models import SearchResult
from research_agent.pipeline import cache

log = logging.getLogger(__name__)


class SearxngClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> "SearxngClient":
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.settings.fetch_timeout_seconds,
                headers={"User-Agent": self.settings.user_agent},
                follow_redirects=True,
            )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def search(self, query: str, *, num_results: int | None = None,
                     use_cache: bool = True) -> list[SearchResult]:
        assert self._client is not None, "Use as async context manager"

        if use_cache:
            cached = cache.get_search(query)
            if cached is not None:
                log.info("SearXNG cache hit for %r", query)
                raw = cached
                return self._normalize(raw, num_results)

        params = {
            "q": query,
            "format": "json",
            "safesearch": 0,
            "language": "en",
        }
        url = f"{self.settings.searxng_url.rstrip('/')}/search"

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
                retry=retry_if_exception_type((httpx.HTTPError,)),
                reraise=True,
            ):
                with attempt:
                    r = await self._client.get(url, params=params)
                    r.raise_for_status()
                    data = r.json()
        except (RetryError, httpx.HTTPError) as e:
            log.warning("SearXNG search failed for %r: %s", query, e)
            return []

        raw = data.get("results", []) or []
        if use_cache and raw:
            cache.set_search(query, raw)
        results = self._normalize(raw, num_results)
        log.info("SearXNG: %d results for %r", len(results), query)
        return results

    def _normalize(self, raw: list[dict], num_results: int | None) -> list[SearchResult]:
        results: list[SearchResult] = []
        seen: set[str] = set()
        blocked = self.settings.blocked_domain_set
        limit = num_results or self.settings.max_results_per_query

        for item in raw:
            url_ = (item.get("url") or "").strip()
            if not url_ or url_ in seen:
                continue
            host = (urlparse(url_).hostname or "").lower()
            if any(host == d or host.endswith("." + d) for d in blocked):
                continue
            seen.add(url_)
            results.append(
                SearchResult(
                    title=(item.get("title") or "").strip(),
                    url=url_,
                    snippet=(item.get("content") or "").strip(),
                    engine=(item.get("engine") or "").strip(),
                    score=float(item.get("score") or 0.0),
                )
            )
            if len(results) >= limit:
                break

        return results

    async def search_many(self, queries: list[str], *, concurrency: int = 5) -> list[SearchResult]:
        """Run multiple queries in parallel and merge unique results.

        Deduping preserves first-seen order, which we'll override with BM25
        reranking downstream — so order here is just a tiebreaker.
        """
        sem = asyncio.Semaphore(concurrency)

        async def _one(q: str) -> list[SearchResult]:
            async with sem:
                return await self.search(q)

        batches = await asyncio.gather(*[_one(q) for q in queries], return_exceptions=True)

        merged: list[SearchResult] = []
        seen: set[str] = set()
        for b in batches:
            if isinstance(b, BaseException):
                log.warning("Sub-query failed: %s", b)
                continue
            for r in b:
                if r.url not in seen:
                    seen.add(r.url)
                    merged.append(r)
        return merged
