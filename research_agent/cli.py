"""CLI entrypoint: `python -m research_agent "your query"` or `research-agent ...`."""

from __future__ import annotations

import asyncio
import logging

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from research_agent.orchestrator import ResearchAgent

app = typer.Typer(add_completion=False, help="SearXNG-backed research agent")
console = Console()


@app.command()
def research(
    query: str = typer.Argument(..., help="The research question"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    show_sources: bool = typer.Option(True, "--sources/--no-sources",
                                       help="Print source URLs at the end"),
) -> None:
    """Run a research query end-to-end through the pipeline."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    agent = ResearchAgent()
    with console.status("[bold cyan]Researching...[/]", spinner="dots"):
        report = asyncio.run(agent.run(query))

    console.print(Panel.fit(f"[bold]{report.query}[/]", title="Question"))
    console.print(Markdown(report.answer))

    if show_sources and report.sources:
        console.rule("[bold]Sources[/]")
        for i, doc in enumerate(report.sources, start=1):
            console.print(f"[{i}] [link={doc.url}]{doc.title}[/] ({doc.strategy})")
            console.print(f"    {doc.url}", style="dim")

    if report.notes:
        console.rule("[bold]Stats[/]")
        for k, v in report.notes.items():
            console.print(f"  {k}: {v}", style="dim")


if __name__ == "__main__":
    app()
