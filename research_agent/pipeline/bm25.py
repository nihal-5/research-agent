"""Minimal Okapi BM25 implementation.

Pure-python, no deps. Used in two places:
1. Rerank search hits (title + snippet) against the user query so the URLs
   we actually fetch are the ones most likely to be relevant — not just the
   ones SearXNG ranked highest.
2. Rerank chunks within fetched pages so the LLM sees the most relevant
   passages, not the first N characters.

BM25 parameters use standard defaults (k1=1.5, b=0.75). Tokenization is
deliberately simple — lowercase, split on non-alphanumeric, drop very short
tokens and a small stopword set. Good enough for short queries against
short-to-medium documents.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

_TOKEN = re.compile(r"[a-zA-Z0-9]+")

# Small stopword list. Aggressively short — we want technical terms to survive.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have if in is it of on or that the
    this to was were will with what which who whom whose how when where why""".split()
)


def tokenize(text: str) -> list[str]:
    return [
        t.lower()
        for t in _TOKEN.findall(text or "")
        if len(t) > 1 and t.lower() not in _STOPWORDS
    ]


class BM25:
    """Index a corpus once, score many queries against it.

    Use `score_one(query, doc_text)` for ad-hoc one-off scoring without
    building a corpus index.
    """

    __slots__ = ("docs", "doc_freqs", "idf", "doc_len", "avgdl", "k1", "b")

    def __init__(self, corpus: Sequence[Iterable[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = [list(d) for d in corpus]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.docs)) if self.docs else 0.0

        self.doc_freqs: list[Counter[str]] = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for d in self.docs:
            for term in set(d):
                df[term] += 1
        n = len(self.docs)
        # Standard BM25 idf with +1 smoothing
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: Iterable[str], index: int) -> float:
        if not self.docs:
            return 0.0
        freqs = self.doc_freqs[index]
        dl = self.doc_len[index]
        denom_norm = 1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 1)
        s = 0.0
        for q in query_tokens:
            f = freqs.get(q)
            if not f:
                continue
            idf = self.idf.get(q, 0.0)
            s += idf * (f * (self.k1 + 1)) / (f + self.k1 * denom_norm)
        return s

    def rank(self, query: str) -> list[tuple[int, float]]:
        qt = tokenize(query)
        scored = [(i, self.score(qt, i)) for i in range(len(self.docs))]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


def score_one(query: str, doc_text: str) -> float:
    """Ad-hoc one-off score. Use when you have a single doc to evaluate."""
    bm = BM25([tokenize(doc_text)])
    return bm.score(tokenize(query), 0) if bm.docs else 0.0
