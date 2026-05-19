"""End-to-end research flow.

plan(query)
  -> SearXNG search for each sub-query (parallel, cached)
  -> merge + BM25-rerank hits against the original query (cheap, no LLM)
  -> domain-diversity reranking
  -> tiered fetch (httpx -> Playwright -> Wayback, cached, timeouts)
  -> clean extraction
  -> chunk each doc, BM25-rerank chunks against the query, pack within budget
  -> LLM synthesis with [n] citations

Each stage is logged so you can see where the pipeline is spending time
or losing content. Replace `get_llm()` (or pass a custom LLM) to swap in
a local model.
"""

from __future__ import annotations

import logging
from urllib.parse import urlparse

import numpy as np

from research_agent.config import Settings, get_settings
from research_agent.llm import get_llm
from research_agent.llm.base import LLM, Message
from research_agent.models import ExtractedDoc, ResearchReport, SearchResult
from research_agent.pipeline.bm25 import BM25, tokenize
from research_agent.pipeline.chunker import select_chunks
from research_agent.pipeline.embedder import cosine, get_embedder
from research_agent.pipeline.extractor import extract
from research_agent.pipeline.fetcher import Fetcher
from research_agent.pipeline.searxng_client import SearxngClient
from research_agent.prompts import (
    PLAN_SYSTEM,
    PLAN_USER,
    SYNTHESIZE_SYSTEM,
    SYNTHESIZE_USER,
)

log = logging.getLogger(__name__)

# How many candidate hits we keep after reranking, before fetch caps kick in.
_FETCH_CANDIDATE_POOL = 12


def _maxnorm(arr: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by dividing by the max. Zero array stays zero."""
    if arr is None or arr.size == 0:
        return arr
    m = float(arr.max())
    if m <= 0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / m).astype(np.float32)


class ResearchAgent:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or get_llm(self.settings)

    async def run(self, query: str) -> ResearchReport:
        sub_queries = await self._plan(query)
        log.info("Plan: %s", sub_queries)

        async with SearxngClient(self.settings) as sx:
            hits = await sx.search_many(sub_queries or [query])

        if not hits:
            return ResearchReport(
                query=query,
                answer="No search results were returned by SearXNG. Is the instance reachable at "
                       f"{self.settings.searxng_url}?",
                sub_queries=sub_queries,
            )

        ranked = self._rerank_hits(hits, query)
        top = ranked[: self.settings.max_pages_to_fetch]
        log.info("Fetching %d/%d candidate URLs", len(top), len(ranked))
        for i, h in enumerate(top, 1):
            log.debug("  #%d %.3f %s", i, h.score, h.url)

        async with Fetcher(self.settings) as fetcher:
            pages = await fetcher.fetch_many([h.url for h in top])

        docs: list[ExtractedDoc] = []
        for hit, page in zip(top, pages):
            doc = extract(page)
            if doc is None:
                log.info("Drop %s (status=%s strategy=%s err=%s)",
                         hit.url, page.status, page.strategy, page.error)
                continue
            doc.snippet = hit.snippet
            docs.append(doc)

        log.info("Extracted %d/%d pages", len(docs), len(pages))

        if not docs:
            return ResearchReport(
                query=query,
                answer="Found search hits but couldn't extract usable content from any page.",
                sub_queries=sub_queries,
            )

        context, used = self._build_context(docs, query)
        answer = await self._synthesize(query, context)

        return ResearchReport(
            query=query,
            answer=answer,
            sources=used,
            sub_queries=sub_queries,
            notes={
                "n_hits": len(hits),
                "n_fetched": len(pages),
                "n_extracted": len(docs),
                "n_in_context": len(used),
                "context_chars": len(context),
            },
        )

    # ---------- stages ----------

    async def _plan(self, query: str) -> list[str]:
        try:
            data = await self.llm.complete_json(
                [
                    Message("system", PLAN_SYSTEM),
                    Message("user", PLAN_USER.format(query=query)),
                ],
                temperature=0.0,
                max_tokens=400,
            )
        except Exception as e:
            log.warning("Plan step failed, falling back to raw query: %s", e)
            return [query]
        qs = data.get("queries") or []
        cleaned = [q.strip() for q in qs if isinstance(q, str) and q.strip()]
        if not cleaned:
            return [query]
        if query not in cleaned:
            cleaned.insert(0, query)
        return cleaned[:5]

    def _rerank_hits(self, hits: list[SearchResult], query: str) -> list[SearchResult]:
        """Multi-signal rerank:
        - Embedding cosine similarity (semantic) — strongest signal when available.
        - BM25 over (title + snippet) — lexical/keyword match.
        - SearXNG's combined engine score — upstream PageRank-style ranking.
        - URL pattern signal — boost docs/release-notes, penalize mailing-list/Q&A
          unless the query asks about issues.
        - Domain-diversity penalty for 2nd+ hits from the same host.
        """
        if not hits:
            return hits

        snippets = [f"{h.title}\n{h.snippet}" for h in hits]

        # Lexical (BM25)
        bm = BM25([tokenize(s) for s in snippets])
        q_tokens = tokenize(query)
        bm_scores = np.asarray([bm.score(q_tokens, i) for i in range(len(hits))],
                                dtype=np.float32)

        # Semantic (embeddings, best-effort)
        emb_sims = self._embedding_sims(query, snippets)

        # SearXNG upstream score
        sx_scores = np.asarray([h.score for h in hits], dtype=np.float32)

        bm_n = _maxnorm(bm_scores)
        sx_n = _maxnorm(sx_scores)
        # Cosine sim is already in [-1,1]; clip negatives, then normalize so the
        # best hit gets ~1.0 (same scale as the other signals).
        emb_clip = np.clip(emb_sims, 0.0, 1.0) if emb_sims is not None else None
        emb_n = _maxnorm(emb_clip) if emb_clip is not None else None

        ql = query.lower()
        wants_issues = any(t in ql for t in (
            "bug", "issue", "error", "problem", "fail", "broken", "regression"
        ))

        # Weight allocation — when embeddings are available they get the biggest
        # share because they capture meaning, not just word overlap.
        if emb_n is not None:
            w_emb, w_bm, w_sx = 0.50, 0.20, 0.30
        else:
            w_emb, w_bm, w_sx = 0.0, 0.50, 0.50

        seen_domains: dict[str, int] = {}
        scored: list[tuple[float, SearchResult]] = []
        prelim = sorted(
            range(len(hits)),
            key=lambda i: (
                (emb_n[i] if emb_n is not None else 0) + bm_n[i] + sx_n[i]
            ),
            reverse=True,
        )
        for i in prelim:
            h = hits[i]
            host = (urlparse(h.url).hostname or "").lower()
            path = (urlparse(h.url).path or "").lower()

            domain_count = seen_domains.get(host, 0)
            seen_domains[host] = domain_count + 1
            domain_penalty = 0.4 * domain_count

            url_bonus = 0.0
            if any(s in path for s in ("/docs/", "/doc/", "/release", "/changelog",
                                         "/whatsnew", "/wiki/", "/reference")):
                url_bonus += 0.25
            if (any(s in path for s in ("/message-id/", "/mailing-list/", "/messages/",
                                         "/questions/", "/answers/", "/forum",
                                         "/threads/", "/topic/"))
                    and not wants_issues):
                url_bonus -= 0.30

            emb_part = (emb_n[i] if emb_n is not None else 0.0)
            combined = (
                w_emb * emb_part
                + w_bm * float(bm_n[i])
                + w_sx * float(sx_n[i])
                + url_bonus
                - domain_penalty
            )
            h.score = combined
            scored.append((combined, h))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:_FETCH_CANDIDATE_POOL]]

    def _embedding_sims(self, query: str, docs: list[str]):
        """Best-effort cosine similarities. Returns None if embedder unavailable."""
        emb = get_embedder()
        if emb is None:
            return None
        try:
            q = emb.embed([query])[0]
            d = emb.embed(docs)
            return cosine(q, d)
        except Exception as e:
            log.warning("Embedding failed, skipping that signal: %s", e)
            return None

    def _build_context(self, docs: list[ExtractedDoc],
                       query: str) -> tuple[str, list[ExtractedDoc]]:
        """Chunk each doc, pick the chunks most relevant to the query, render
        them as numbered blocks with stable [n] citations."""
        picked = select_chunks(
            docs,
            query,
            total_char_budget=self.settings.total_context_char_budget,
            per_doc_char_cap=self.settings.per_page_char_limit,
        )
        if not picked:
            return "", []

        blocks: list[str] = []
        used: list[ExtractedDoc] = []
        # Preserve original doc order so citation numbers feel natural.
        for di, d in enumerate(docs):
            chunks = picked.get(di)
            if not chunks:
                continue
            n = len(used) + 1
            body = "\n\n...\n\n".join(chunks)
            blocks.append(
                f"[{n}] {d.title}\n"
                f"URL: {d.url}\n"
                f"---\n"
                f"{body}\n"
            )
            used.append(d)
        return "\n".join(blocks), used

    async def _synthesize(self, query: str, context: str) -> str:
        return await self.llm.complete(
            [
                Message("system", SYNTHESIZE_SYSTEM),
                Message("user", SYNTHESIZE_USER.format(query=query, context=context)),
            ],
            temperature=0.2,
            max_tokens=1500,
        )
