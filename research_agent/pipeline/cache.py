"""Disk-backed cache for SearXNG queries and fetched pages.

Why a cache: research queries often have overlapping URLs, and you'll re-run
a query while tweaking prompts. Without a cache that's wasted bandwidth and
seconds per fetch.

Storage: `~/.cache/research-agent/` via diskcache. Two logical namespaces:
- search:<query>:<lang>  -> raw JSON results
- fetch:<url>            -> {"status", "html", "strategy", "final_url"}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from diskcache import Cache

log = logging.getLogger(__name__)

_DEFAULT_DIR = Path.home() / ".cache" / "research-agent"
_DEFAULT_DIR.mkdir(parents=True, exist_ok=True)

_SEARCH_TTL = 6 * 60 * 60   # 6 hours — search results go stale fast for news queries
_FETCH_TTL = 7 * 24 * 60 * 60  # 1 week — page content is more stable

_cache = Cache(str(_DEFAULT_DIR), size_limit=int(1e9))  # 1 GB cap


def get_search(query: str) -> list[dict] | None:
    val = _cache.get(f"search::{query.lower().strip()}")
    return val if isinstance(val, list) else None


def set_search(query: str, results: list[dict]) -> None:
    _cache.set(f"search::{query.lower().strip()}", results, expire=_SEARCH_TTL)


def get_fetch(url: str) -> dict | None:
    val = _cache.get(f"fetch::{url}")
    return val if isinstance(val, dict) else None


def set_fetch(url: str, page: dict) -> None:
    # Don't cache failures — they may be transient.
    if page.get("status") != 200 or not page.get("html"):
        return
    _cache.set(f"fetch::{url}", page, expire=_FETCH_TTL)


def clear() -> int:
    n = len(_cache)
    _cache.clear()
    return n
