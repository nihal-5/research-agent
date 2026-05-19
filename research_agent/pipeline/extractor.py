"""HTML → clean main-text extraction.

Pipeline (in order, best wins):
1. trafilatura  — best for news/articles, good boilerplate removal
2. jusText      — paragraph-classifier-based, complementary to trafilatura
3. readability  — Mozilla-style "reader mode"
4. BS4          — strip tags + condense whitespace

Plus two improvements that materially help downstream chunking:
- Pre-process: inject paragraph breaks around heading tags so the extractor
  preserves structure (otherwise trafilatura sometimes returns one giant
  block from sites that don't use <p> consistently).
- Post-process: if the extracted text is long but has very few paragraph
  breaks, synthesize them on sentence-group boundaries. This stops the
  chunker from receiving a 60 KB wall of text.
"""

from __future__ import annotations

import logging
import re

from bs4 import BeautifulSoup

from research_agent.models import ExtractedDoc, FetchedPage

log = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_MIN_USEFUL_CHARS = 250

_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")

# Sentence boundary for the wall-of-text fixup. Conservative — we'd rather
# leave a long paragraph alone than split mid-thought.
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def _preprocess_html(html: str) -> str:
    """Insert explicit paragraph breaks around headings and list items so
    extractors that flatten the tree still produce paragraph-separated text.
    """
    if not html:
        return html
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return html
    for tag_name in _HEADING_TAGS:
        for tag in soup.find_all(tag_name):
            # Surround heading text with double newlines so the extractor's
            # flattened output preserves paragraph structure.
            tag.insert_before("\n\n")
            tag.insert_after("\n\n")
    for li in soup.find_all("li"):
        li.insert_after("\n")
    return str(soup)


def _trafilatura_extract(html: str, url: str) -> tuple[str, str]:
    try:
        import trafilatura
    except ImportError:
        return "", ""
    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        include_formatting=True,
        favor_recall=True,
    ) or ""
    title = ""
    try:
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = meta.title
    except Exception:
        pass
    return text, title


def _justext_extract(html: str) -> tuple[str, str]:
    """jusText: classifies each paragraph as boilerplate/good/etc.
    Better at preserving paragraph structure than trafilatura for some sites.
    """
    try:
        import justext
    except ImportError:
        return "", ""
    try:
        paras = justext.justext(html, justext.get_stoplist("English"))
    except Exception as e:
        log.debug("jusText failed: %s", e)
        return "", ""
    good = [p.text for p in paras if not p.is_boilerplate and p.text]
    text = "\n\n".join(good)
    return text, ""


def _readability_extract(html: str) -> tuple[str, str]:
    try:
        from readability import Document
    except ImportError:
        return "", ""
    try:
        doc = Document(html)
        title = doc.short_title() or ""
        summary_html = doc.summary(html_partial=True)
        text = BeautifulSoup(summary_html, "lxml").get_text("\n", strip=True)
        return text, title
    except Exception as e:
        log.debug("readability failed: %s", e)
        return "", ""


def _bs4_extract(html: str) -> tuple[str, str]:
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside",
                     "form", "iframe", "svg"]):
        tag.decompose()
    title = (soup.title.get_text(strip=True) if soup.title else "") or ""
    body = soup.find("article") or soup.find("main") or soup.body or soup
    # Use \n\n between block-level tags so paragraph structure survives.
    text = body.get_text("\n", strip=True)
    return text, title


def _normalize(text: str) -> str:
    if not text:
        return ""
    text = _WHITESPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def _fix_wall_of_text(text: str) -> str:
    """If the text is long but has almost no paragraph breaks, synthesize
    them by grouping sentences. Without this, the chunker sees one giant
    paragraph and hard-splits on arbitrary character boundaries.
    """
    if len(text) < 2000:
        return text
    para_count = text.count("\n\n") + 1
    chars_per_para = len(text) / para_count
    # Threshold: average paragraph > 1500 chars means the page lost structure.
    if chars_per_para < 1500:
        return text

    sentences = _SENT_END.split(text)
    if len(sentences) < 4:
        return text  # nothing useful to split on

    # Group ~4 sentences per paragraph; aim for ~600-1000 chars per group.
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for s in sentences:
        buf.append(s)
        buf_len += len(s) + 1
        if len(buf) >= 4 or buf_len >= 800:
            out.append(" ".join(buf).strip())
            buf, buf_len = [], 0
    if buf:
        out.append(" ".join(buf).strip())
    return "\n\n".join(out)


def extract(page: FetchedPage) -> ExtractedDoc | None:
    if not page.html or page.status != 200:
        return None

    prepped = _preprocess_html(page.html)

    candidates: list[tuple[str, str]] = []
    candidates.append(_trafilatura_extract(prepped, page.url))
    candidates.append(_justext_extract(prepped))
    candidates.append(_readability_extract(prepped))
    candidates.append(_bs4_extract(prepped))

    best_text, best_title = "", ""
    for text, title in candidates:
        text = _normalize(text)
        if len(text) > len(best_text):
            best_text = text
            if title and not best_title:
                best_title = title
        elif title and not best_title:
            best_title = title

    best_text = _fix_wall_of_text(best_text)

    if len(best_text) < _MIN_USEFUL_CHARS:
        log.debug("Extractor produced thin content for %s (%d chars)",
                  page.url, len(best_text))
        if not best_text:
            return None

    if not best_title:
        best_title = page.url

    return ExtractedDoc(
        url=page.final_url or page.url,
        title=best_title.strip(),
        text=best_text,
        strategy=page.strategy,
    )
