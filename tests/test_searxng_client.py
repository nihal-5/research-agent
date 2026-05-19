"""Mocked SearXNG client test (no network)."""

import httpx
import pytest

from research_agent.config import Settings
from research_agent.pipeline.searxng_client import SearxngClient


@pytest.mark.asyncio
async def test_search_filters_blocked_and_dedupes():
    payload = {
        "results": [
            {"title": "Good", "url": "https://example.com/a", "content": "hi", "engine": "g", "score": 1.0},
            {"title": "Dup", "url": "https://example.com/a", "content": "dup", "engine": "g", "score": 0.5},
            {"title": "YT", "url": "https://www.youtube.com/watch?v=x", "content": "v", "engine": "g", "score": 0.9},
            {"title": "Other", "url": "https://example.org/b", "content": "x", "engine": "b", "score": 0.7},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/search")
        assert request.url.params.get("format") == "json"
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    settings = Settings(SEARXNG_URL="http://fake")  # type: ignore[arg-type]

    async with SearxngClient(settings, client=client) as sx:
        out = await sx.search("anything")

    urls = [r.url for r in out]
    assert "https://example.com/a" in urls
    assert "https://example.org/b" in urls
    # youtube.com blocked, duplicate dropped
    assert all("youtube.com" not in u for u in urls)
    assert urls.count("https://example.com/a") == 1
