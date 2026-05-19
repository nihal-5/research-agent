from research_agent.models import ExtractedDoc
from research_agent.pipeline.chunker import select_chunks, split_into_chunks


def test_split_groups_paragraphs():
    text = "Para one is short.\n\nPara two is also fairly short.\n\nPara three is here too."
    chunks = split_into_chunks(text, target_chars=200, min_chars=50)
    assert len(chunks) >= 1
    assert all("Para" in c for c in chunks)


def test_split_hard_splits_when_no_sentence_boundaries():
    """A paragraph with no sentence boundaries that exceeds 2x target gets
    hard-split into target-sized slices — otherwise it would silently fail
    the per-doc cap downstream."""
    long_p = "x" * 1500  # no spaces, no punctuation, way over 2x target=500
    chunks = split_into_chunks(long_p, target_chars=500)
    assert len(chunks) >= 2
    assert all(len(c) <= 600 for c in chunks)
    assert "".join(chunks) == long_p


def test_split_oversized_paragraph_uses_sentence_boundaries():
    """When sentence boundaries exist, an oversized paragraph splits there
    rather than mid-sentence."""
    p = ("First sentence here. " * 30) + ("Second sentence variant. " * 30)
    chunks = split_into_chunks(p, target_chars=500)
    assert len(chunks) >= 2
    # No chunk should end mid-word — they should end with punctuation.
    assert all(c.rstrip().endswith((".", "!", "?")) for c in chunks)


def test_select_chunks_picks_relevant_passages():
    docs = [
        ExtractedDoc(
            url="https://a.example/postgres",
            title="Postgres 17",
            text=(
                "Site nav and unrelated boilerplate text about cookies and policy.\n\n"
                "PostgreSQL 17 introduces incremental backups in pg_basebackup, "
                "letting you back up only changed pages since the last full backup.\n\n"
                "Newsletter signup form goes here.\n\n"
                "Logical replication in PG17 supports failover slots and a new "
                "pg_createsubscriber tool that simplifies bootstrapping."
            ),
        ),
        ExtractedDoc(
            url="https://b.example/cats",
            title="Cats",
            text="Cats are independent animals. They sleep a lot. End of story.",
        ),
    ]
    picked = select_chunks(
        docs,
        "postgres incremental backup",
        total_char_budget=2000,
        per_doc_char_cap=2000,
        target_chunk_chars=200,
    )
    # The postgres doc should be selected.
    assert 0 in picked
    joined = "\n".join(picked[0])
    assert "incremental" in joined.lower()
    # The cats doc may or may not appear (zero BM25), but if it does it must
    # not crowd out postgres content.
    if 1 in picked:
        assert sum(len(c) for c in picked[0]) >= sum(len(c) for c in picked[1])


def test_select_chunks_respects_total_budget():
    big_text = ("Postgres backup pg_basebackup incremental " * 50 + "\n\n") * 5
    docs = [ExtractedDoc(url=f"u{i}", title=f"t{i}", text=big_text) for i in range(3)]
    picked = select_chunks(docs, "postgres backup",
                            total_char_budget=1000, per_doc_char_cap=1000)
    total = sum(len(c) for chunks in picked.values() for c in chunks)
    assert total <= 1000 + 50  # small tolerance for chunk granularity
