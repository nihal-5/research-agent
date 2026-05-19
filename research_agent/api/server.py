"""FastAPI server: `uvicorn research_agent.api.server:app --reload`."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from research_agent.orchestrator import ResearchAgent

app = FastAPI(title="Research Agent", version="0.1.0")


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)


class SourceOut(BaseModel):
    title: str
    url: str
    strategy: str


class ResearchResponse(BaseModel):
    query: str
    answer: str
    sub_queries: list[str]
    sources: list[SourceOut]
    notes: dict


@app.get("/healthz")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
async def research(req: ResearchRequest) -> ResearchResponse:
    try:
        agent = ResearchAgent()
        report = await agent.run(req.query)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ResearchResponse(
        query=report.query,
        answer=report.answer,
        sub_queries=report.sub_queries,
        sources=[
            SourceOut(title=d.title, url=d.url, strategy=d.strategy)
            for d in report.sources
        ],
        notes=report.notes,
    )
