"""MCP server exposing the research agent as a tool to any MCP-compatible client.

Transports:
- stdio (default) — spawn-per-call, ideal for local Claude Code / Desktop / Cursor.
- streamable-http — long-running, multiple clients can connect over HTTP.
  Set MCP_TRANSPORT=http and (optional) MCP_HOST / MCP_PORT.

Local stdio registration in ~/.claude/settings.json:
    {
      "mcpServers": {
        "research": {
          "command": "/abs/path/to/.venv/bin/python",
          "args": ["-m", "research_agent.mcp_server"]
        }
      }
    }
"""

from __future__ import annotations

import logging
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from research_agent.orchestrator import ResearchAgent

# MCP servers communicate over stdout; route logs to stderr so they don't
# corrupt the JSON-RPC stream.
logging.basicConfig(level=logging.INFO)

mcp = FastMCP(
    "research-agent",
    host=os.getenv("MCP_HOST", "0.0.0.0"),
    port=int(os.getenv("MCP_PORT", "7100")),
)

# One agent per process — keeps the embedder, LLM client, and HTTP pools warm
# across calls instead of re-initializing on every tool invocation.
_agent: ResearchAgent | None = None


def _get_agent() -> ResearchAgent:
    global _agent
    if _agent is None:
        _agent = ResearchAgent()
    return _agent


@mcp.tool()
async def research(query: str) -> dict[str, Any]:
    """Search the web and return a synthesized, cited answer.

    Use this instead of a raw web search when you need a researched answer
    with sources, not just a list of links. The agent plans sub-queries,
    searches via SearXNG, fetches pages (with a Playwright fallback for
    JS-heavy sites), extracts clean text, and synthesizes a cited answer.

    Args:
        query: The research question. 3-2000 chars. Phrase as a question or
            topic, not search keywords.

    Returns:
        answer: Markdown answer with [N] inline citations.
        sources: List of {index, title, url} matching the [N] citations.
        sub_queries: The planned sub-questions the agent searched for.
        notes: Pipeline counts (n_hits, n_fetched, n_extracted, etc.).
    """
    report = await _get_agent().run(query)
    return {
        "answer": report.answer,
        "sources": [
            {"index": i + 1, "title": s.title, "url": s.url}
            for i, s in enumerate(report.sources)
        ],
        "sub_queries": report.sub_queries,
        "notes": report.notes,
    }


def main() -> None:
    transport = os.getenv("MCP_TRANSPORT", "stdio").lower()
    if transport in ("http", "streamable-http"):
        mcp.run(transport="streamable-http")
    elif transport == "sse":
        mcp.run(transport="sse")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
