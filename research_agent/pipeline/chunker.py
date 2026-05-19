"""Paragraph-aware chunking + query-relevance selection.

Instead of taking the first N characters of each extracted doc, we:
1. Split each doc into paragraph-grouped chunks of a target size.
2. Score every chunk against the user's query with BM25.
3. Greedily pack the highest-scoring chunks across all docs into a single
   context block, respecting the total char budget.
4. Group chunks back by source doc when rendering, so citations remain stable.

This is what makes the LLM see the actual answer instead of the page's
intro paragraph + nav text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from research_agent.models import ExtractedDoc
from research_agent.pipeline.bm25 import tokenize, BM25
from research_agent.pipeline.embedder import cosine, get_embedder

log = logging.getLogger(__name__)

# Sentence-ish boundary: terminators followed by whitespace, plus a newline fallback.
_SENT_END = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_oversized(text: str, target_chars: int) -> list[str]:
    """Break a paragraph that's too big into sentence-grouped chunks.

    Falls back to fixed-width char slicing if there are no sentence
    boundaries (some scraped pages are one giant wall of text).
    """
    sents = _SENT_END.split(text)
    sents = [s.strip() for s in sents if s.strip()]
    if len(sents) <= 1:
        return [text[i:i + target_chars] for i in range(0, len(text), target_chars)]
    chunks: list[str] = []
    buf: list[str] = []
    blen = 0
    for s in sents:
        if buf and blen + len(s) + 1 > target_chars:
            chunks.append(" ".join(buf))
            buf, blen = [s], len(s)
        else:
            buf.append(s)
            blen += len(s) + 1
    if buf:
        chunks.append(" ".join(buf))
    return chunks


@dataclass
class Chunk:
    doc_index: int  # index into the input docs list
    text: str
    score: float = 0.0


def split_into_chunks(text: str, *, target_chars: int = 900, min_chars: int = 200) -> list[str]:
    """Group paragraphs into chunks of roughly `target_chars`.

    Oversized paragraphs (extracted pages without `\\n\\n` separators) are
    hard-split on sentence boundaries so we never produce a chunk that
    overflows downstream per-doc budgets.
    """
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        paras = [text]

    # Bound each paragraph at ~2x target. Anything bigger gets sentence-split.
    max_para = target_chars * 2
    bounded: list[str] = []
    for p in paras:
        if len(p) > max_para:
            bounded.extend(_split_oversized(p, target_chars))
        else:
            bounded.append(p)
    paras = bounded

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for p in paras:
        if buf and buf_len + len(p) + 2 > target_chars and buf_len >= min_chars:
            chunks.append("\n\n".join(buf))
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def select_chunks(
    docs: list[ExtractedDoc],
    query: str,
    *,
    total_char_budget: int,
    per_doc_char_cap: int,
    target_chunk_chars: int = 900,
) -> dict[int, list[str]]:
    """Pick the best chunks across all docs to fit within the char budget.

    Returns a mapping {doc_index -> [chunk_texts]} preserving the order
    they appear in the original document.
    """
    # 1. Chunk every doc and build a flat list with back-references.
    all_chunks: list[Chunk] = []
    chunks_per_doc: list[list[str]] = []
    for di, d in enumerate(docs):
        cs = split_into_chunks(d.text, target_chars=target_chunk_chars)
        chunks_per_doc.append(cs)
        log.info("chunker: doc[%d] %s — %d chunks from %d chars",
                 di, d.url, len(cs), len(d.text))
        for c in cs:
            all_chunks.append(Chunk(doc_index=di, text=c))

    if not all_chunks:
        return {}

    # 2. Score chunks. Prefer semantic (embeddings); fall back to BM25.
    _score_chunks(all_chunks, query)

    # Track original chunk position within its doc so we can re-sort later.
    chunk_local_index: list[int] = []
    counter_per_doc: dict[int, int] = {}
    for c in all_chunks:
        counter_per_doc[c.doc_index] = counter_per_doc.get(c.doc_index, 0)
        chunk_local_index.append(counter_per_doc[c.doc_index])
        counter_per_doc[c.doc_index] += 1

    picked: dict[int, list[tuple[int, str]]] = {}
    used_per_doc: dict[int, int] = {}
    used_total = 0

    def _try_add(gi: int) -> bool:
        c = all_chunks[gi]
        size = len(c.text)
        if used_total + size > total_char_budget:
            return False
        if used_per_doc.get(c.doc_index, 0) + size > per_doc_char_cap:
            return False
        picked.setdefault(c.doc_index, []).append((chunk_local_index[gi], c.text))
        used_per_doc[c.doc_index] = used_per_doc.get(c.doc_index, 0) + size
        return True

    # Pass 1 — coverage: every doc gets its best chunk if budget allows.
    # This prevents one high-density doc from monopolizing the context.
    for di in range(len(docs)):
        # Best chunk for this doc (highest BM25; ties broken by doc order).
        doc_chunk_indices = [i for i, c in enumerate(all_chunks) if c.doc_index == di]
        if not doc_chunk_indices:
            continue
        best_gi = max(doc_chunk_indices, key=lambda i: (all_chunks[i].score, -i))
        if _try_add(best_gi):
            used_total += len(all_chunks[best_gi].text)
            if used_total >= total_char_budget:
                break

    # Pass 2 — greedy pack by score with whatever budget remains.
    chunks_sorted = sorted(
        range(len(all_chunks)),
        key=lambda i: (all_chunks[i].score, -i),
        reverse=True,
    )
    already_picked: set[int] = {
        gi for gi in range(len(all_chunks))
        if (
            all_chunks[gi].doc_index in picked
            and chunk_local_index[gi] in {idx for idx, _ in picked[all_chunks[gi].doc_index]}
        )
    }
    for gi in chunks_sorted:
        if gi in already_picked:
            continue
        c = all_chunks[gi]
        # Skip zero-score chunks in pass 2 — pass 1 already covered each doc.
        if c.score <= 0:
            continue
        if _try_add(gi):
            used_total += len(c.text)
            if used_total >= total_char_budget:
                break

    # 4. Re-sort each doc's picked chunks by original position.
    out: dict[int, list[str]] = {}
    for di, items in picked.items():
        items.sort(key=lambda x: x[0])
        out[di] = [t for _, t in items]
    log.info("chunker: selected %d/%d docs, %d total chars",
             len(out), len(docs), used_total)
    return out


def _score_chunks(chunks: list[Chunk], query: str) -> None:
    """Mutate chunk.score in place. Use embeddings when available, else BM25.

    Both signals are normalized to roughly the same scale so downstream
    threshold logic (`score <= 0`) behaves consistently.
    """
    if not chunks:
        return

    texts = [c.text for c in chunks]
    emb = get_embedder()
    if emb is not None:
        try:
            q_vec = emb.embed([query])[0]
            d_vecs = emb.embed(texts)
            sims = cosine(q_vec, d_vecs)
            # Clip [-1,1] -> [0,1] so "no semantic match" ~ 0.
            sims = np.clip(sims, 0.0, 1.0)
            for c, s in zip(chunks, sims):
                c.score = float(s)
            return
        except Exception as e:
            log.warning("Embedding chunk scoring failed, falling back to BM25: %s", e)

    bm = BM25([tokenize(t) for t in texts])
    q_tokens = tokenize(query)
    for i, c in enumerate(chunks):
        c.score = bm.score(q_tokens, i)
