"""Smoke tests for the extraction stage. No network involved."""

from research_agent.models import FetchedPage
from research_agent.pipeline.extractor import extract


SAMPLE_HTML = """\
<!doctype html><html><head><title>Bee biology overview</title></head>
<body>
  <header>nav</header>
  <article>
    <h1>Bee biology overview</h1>
    <p>Honey bees live in colonies. A typical colony contains one queen,
       tens of thousands of female workers, and a few hundred male drones.</p>
    <p>The queen can lay up to 2,000 eggs per day during peak season.</p>
    <p>Workers are responsible for foraging, nursing larvae, and defending
       the hive.</p>
  </article>
  <footer>copyright</footer>
  <script>var x = 1;</script>
</body></html>
"""


def test_extract_basic():
    page = FetchedPage(url="https://example.com/bees", final_url="https://example.com/bees",
                       status=200, html=SAMPLE_HTML, strategy="httpx")
    doc = extract(page)
    assert doc is not None
    assert "honey bees" in doc.text.lower()
    assert "queen" in doc.text.lower()
    assert "copyright" not in doc.text.lower()
    assert doc.title  # got some title


def test_extract_empty_html():
    page = FetchedPage(url="https://example.com/x", final_url="https://example.com/x",
                       status=200, html="", strategy="httpx")
    assert extract(page) is None


def test_extract_non_200():
    page = FetchedPage(url="https://example.com/x", final_url="https://example.com/x",
                       status=404, html="<html></html>", strategy="httpx")
    assert extract(page) is None
