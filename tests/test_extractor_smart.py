"""Tests for the smarter extractor: heading-prep + wall-of-text fixup."""

from research_agent.pipeline.extractor import _fix_wall_of_text, _preprocess_html


def test_preprocess_adds_breaks_around_headings():
    html = "<div><h2>Section A</h2><p>Body text here.</p><h3>Sub</h3><p>More.</p></div>"
    out = _preprocess_html(html)
    # After serialization the heading should be surrounded by whitespace runs.
    assert "\n\n" in out
    assert "Section A" in out


def test_fix_wall_of_text_splits_long_run():
    # 6000 chars, one paragraph, sentences delimited by ". ".
    sentence = "PostgreSQL 17 adds a new vacuum strategy. "
    long_text = sentence * 150  # ~6300 chars, one big paragraph
    out = _fix_wall_of_text(long_text)
    assert "\n\n" in out
    paras = out.split("\n\n")
    assert len(paras) > 3
    # Joined-back should preserve content (modulo whitespace).
    joined = " ".join(p.strip() for p in paras)
    assert "PostgreSQL 17" in joined


def test_fix_wall_of_text_leaves_short_text_alone():
    short = "Short paragraph one.\n\nShort paragraph two."
    assert _fix_wall_of_text(short) == short


def test_fix_wall_of_text_leaves_already_paragraphed_text_alone():
    # Long, but already broken up — should be untouched.
    paras = ["Para number %d sentence one. Sentence two." % i for i in range(20)]
    text = "\n\n".join(paras) * 5  # ~5000 chars but well-paragraphed
    assert _fix_wall_of_text(text) == text
