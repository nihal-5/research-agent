"""Embedder tests. Marked slow because they touch a real model.

Run normally; skip with `pytest -m "not slow"` if you don't want the model load.
"""

import numpy as np
import pytest

from research_agent.pipeline.embedder import cosine, get_embedder


pytestmark = pytest.mark.slow


def test_embedder_loads_and_orders_semantically():
    emb = get_embedder()
    if emb is None:
        pytest.skip("embedder unavailable (no network on first run)")
    docs = [
        "PostgreSQL 17 release notes and what's new",
        "How to bake sourdough bread at home",
        "Postgres logical replication slot failover handling",
    ]
    q = emb.embed(["differences between postgres 17 and postgres 16"])[0]
    d = emb.embed(docs)
    sims = cosine(q, d)
    # Postgres results should beat the bread result.
    assert sims[0] > sims[1]
    assert sims[2] > sims[1]


def test_cosine_handles_empty():
    out = cosine(np.zeros(384, dtype=np.float32), np.zeros((0, 384), dtype=np.float32))
    assert out.shape == (0,)
