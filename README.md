# Research Agent

A research agent that uses **your own SearXNG instance** for web search,
scrapes the results with a tiered fetcher (httpx → Playwright → Wayback),
extracts clean main-text, and feeds it to a swappable LLM.

The LLM is OpenAI today and a local model tomorrow — only `research_agent/llm/`
changes; the rest of the pipeline stays the same.

## Pipeline

```
query
  ├─► plan()                 → 3–5 focused sub-queries (LLM, JSON output)
  ├─► SearXNG (self-hosted)  → ranked URLs + snippets
  ├─► rerank + dedupe        → diverse top-N URLs
  ├─► tiered fetcher         → httpx → Playwright → Wayback
  ├─► extractor              → trafilatura → readability → BS4
  ├─► budgeted context       → per-page + total char caps
  └─► synthesize()           → cited answer (LLM)
```

## Setup

```bash
cd ~/research-agent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
playwright install chromium     # only if you want JS-rendering tier

cp .env.example .env
# edit .env: set OPENAI_API_KEY
```

## Start SearXNG

```bash
docker compose up -d
# JSON API: http://localhost:8080/search?q=test&format=json
docker compose logs -f searxng   # if something's off
```

## Run

### CLI

```bash
python -m research_agent "what changed in Postgres 17 vs 16?"
# or with the script entry point:
research-agent "..." --verbose
```

### FastAPI

```bash
uvicorn research_agent.api.server:app --reload --port 8000
curl -s localhost:8000/research -H 'content-type: application/json' \
  -d '{"query":"effects of weight training on bone density"}' | jq
```

## Swapping in a local LLM

Implement `LLM` from `research_agent/llm/base.py` (just `complete` and
`complete_json`) and change `get_llm()` in `research_agent/llm/__init__.py`
to return it. The pipeline is unchanged.

## Knobs (.env)

| var | purpose |
| --- | --- |
| `SEARXNG_URL` | Where SearXNG is reachable. Default `http://localhost:8080`. |
| `MAX_RESULTS_PER_QUERY` | Cap per sub-query before merge. |
| `MAX_PAGES_TO_FETCH` | How many URLs we actually scrape. |
| `ENABLE_PLAYWRIGHT` | Toggle the JS-rendering tier. |
| `ENABLE_WAYBACK` | Toggle the archive fallback. |
| `PER_PAGE_CHAR_LIMIT` | Max chars from each page that reach the LLM. |
| `TOTAL_CONTEXT_CHAR_BUDGET` | Hard cap on total context size. |
| `BLOCKED_DOMAINS` | Suffix-matched hosts to filter from results. |

## Tests

```bash
pytest -q
```

The shipped tests are offline (mock httpx, sample HTML). To do a true
end-to-end check, start SearXNG, set `OPENAI_API_KEY`, and run a CLI query.
