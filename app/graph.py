"""LangGraph workflow wiring the four agents together.

    START -> research -> writer -> reviewer --approved--> decision -> END
                                       ^        |
                                       +--revise-+

The reviewer loop is bounded by ``max_revisions`` so a run always
terminates, even if the reviewer never approves the draft.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agents import (
    decision_agent,
    research_agent,
    reviewer_agent,
    writer_agent,
)
from app.state import DecisionState


def _route_after_review(state: DecisionState) -> str:
    if state.get("approved"):
        return "decision"
    if state.get("revisions", 0) > state.get("max_revisions", 2):
        return "decision"
    return "writer"


def build_graph():
    """Compile and return the decision workflow."""
    graph = StateGraph(DecisionState)
    graph.add_node("research", research_agent)
    graph.add_node("writer", writer_agent)
    graph.add_node("reviewer", reviewer_agent)
    graph.add_node("decision", decision_agent)

    graph.add_edge(START, "research")
    graph.add_edge("research", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer", _route_after_review, {"writer": "writer", "decision": "decision"}
    )
    graph.add_edge("decision", END)
    return graph.compile()


# Compiled once at import time and reused by the API.
workflow = build_graph()


def run_decision(
    question: str,
    options: list[str],
    context: str = "",
    criteria: list[str] | None = None,
    max_revisions: int = 2,
) -> DecisionState:
    """Run the full workflow for one decision and return the final state."""
    if len(options) < 2:
        raise ValueError("Provide at least two options to decide between.")
    return workflow.invoke(
        {
            "question": question,
            "options": options,
            "context": context,
            "criteria": criteria or [],
            "max_revisions": max_revisions,
            "revisions": 0,
            "trace": [],
        }
    )
