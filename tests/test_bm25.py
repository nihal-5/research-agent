from research_agent.pipeline.bm25 import BM25, tokenize, score_one


def test_tokenize_lowercases_and_drops_stopwords():
    out = tokenize("The quick BROWN fox jumps over the lazy dog!")
    assert "the" not in out
    assert "over" in out  # not in stoplist
    assert "brown" in out
    assert "fox" in out


def test_bm25_ranks_relevant_doc_higher():
    docs = [
        tokenize("PostgreSQL 17 introduces incremental backups via pg_basebackup."),
        tokenize("Knitting patterns and yarn recommendations for winter scarves."),
        tokenize("Bee colonies depend on a queen who lays thousands of eggs daily."),
    ]
    bm = BM25(docs)
    ranking = bm.rank("postgres incremental backup")
    assert ranking[0][0] == 0
    assert ranking[0][1] > ranking[1][1]


def test_score_one_zero_for_unrelated():
    s = score_one("postgres replication", "Knitting patterns for winter scarves")
    assert s == 0
