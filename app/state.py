"""Shared state passed between agents in the LangGraph workflow."""

from typing import TypedDict


class DecisionState(TypedDict, total=False):
    """State for one decision run.

    Inputs are supplied by the caller; every other field is written by
    exactly one agent, which keeps the workflow easy to trace and test.
    """

    # --- Inputs -------------------------------------------------------
    question: str
    options: list[str]
    context: str
    criteria: list[str]
    max_revisions: int

    # --- Agent outputs -------------------------------------------------
    research: str        # Research agent: evidence and trade-offs
    draft: str           # Writer agent: decision memo draft
    review: str          # Reviewer agent: critique of the draft
    approved: bool       # Reviewer agent: is the draft good enough?
    revisions: int       # Reviewer agent: how many revisions requested
    recommendation: str  # Decision agent: the chosen option
    rationale: str       # Decision agent: why that option won
    confidence: float    # Decision agent: 0.0-1.0

    # --- Bookkeeping ---------------------------------------------------
    trace: list[str]     # Ordered names of the agents that ran
