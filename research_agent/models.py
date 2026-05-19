from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FetchStrategy = Literal["httpx", "playwright", "wayback", "failed"]


@dataclass
class SearchResult:
    """A single hit from SearXNG."""

    title: str
    url: str
    snippet: str
    engine: str = ""
    score: float = 0.0


@dataclass
class FetchedPage:
    """Raw HTML (or text) pulled from a URL, plus metadata about how we got it."""

    url: str
    final_url: str
    status: int
    html: str
    strategy: FetchStrategy
    error: str = ""


@dataclass
class ExtractedDoc:
    """Clean, LLM-ready content extracted from a page."""

    url: str
    title: str
    text: str
    snippet: str = ""
    strategy: FetchStrategy = "httpx"

    def to_context_block(self, index: int, char_limit: int) -> str:
        body = self.text[:char_limit]
        return (
            f"[{index}] {self.title}\n"
            f"URL: {self.url}\n"
            f"---\n"
            f"{body}\n"
        )


@dataclass
class ResearchReport:
    query: str
    answer: str
    sources: list[ExtractedDoc] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    notes: dict = field(default_factory=dict)
