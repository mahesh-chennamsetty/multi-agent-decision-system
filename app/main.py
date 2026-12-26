"""FastAPI entry point for the multi-agent decision system.

Run locally:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs for interactive API docs.
"""

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.graph import run_decision

load_dotenv()

app = FastAPI(
    title="Multi-Agent Decision System",
    description=(
        "Research, Writer, Reviewer, and Decision agents "
        "orchestrated with LangGraph."
    ),
    version="1.0.0",
)


class DecisionRequest(BaseModel):
    question: str = Field(..., examples=["Which database should we adopt?"])
    options: list[str] = Field(
        ..., min_length=2, examples=[["PostgreSQL", "MongoDB"]]
    )
    context: str = Field(
        default="",
        examples=["Relational data, strong consistency, small team."],
    )
    criteria: list[str] = Field(
        default_factory=list,
        examples=[["consistency", "cost", "operational effort"]],
    )
    max_revisions: int = Field(default=2, ge=0, le=5)


class DecisionResponse(BaseModel):
    recommendation: str
    rationale: str
    confidence: float
    research: str
    draft: str
    review: str
    revisions: int
    trace: list[str]


@app.get("/")
def root() -> dict:
    return {
        "service": "multi-agent-decision-system",
        "agents": ["research", "writer", "reviewer", "decision"],
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/decide", response_model=DecisionResponse)
def decide(request: DecisionRequest) -> DecisionResponse:
    """Run all four agents and return the recommendation with its audit trail."""
    result = run_decision(
        question=request.question,
        options=request.options,
        context=request.context,
        criteria=request.criteria,
        max_revisions=request.max_revisions,
    )
    return DecisionResponse(
        recommendation=result.get("recommendation", ""),
        rationale=result.get("rationale", ""),
        confidence=result.get("confidence", 0.0),
        research=result.get("research", ""),
        draft=result.get("draft", ""),
        review=result.get("review", ""),
        revisions=result.get("revisions", 0),
        trace=result.get("trace", []),
    )
