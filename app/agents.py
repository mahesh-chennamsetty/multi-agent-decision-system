"""The four agents: Research, Writer, Reviewer, and Decision.

Each agent is a plain function ``state -> partial state`` so it can be
unit-tested without LangGraph. When ``OPENAI_API_KEY`` is set the agents
use an LLM; otherwise they fall back to deterministic heuristics, so the
project (and its tests) run offline with no API key.
"""

from __future__ import annotations

import os
import re

from app.state import DecisionState


def _ask(system: str, user: str, fallback: str) -> str:
    """Ask the LLM if one is configured, else return ``fallback``."""
    if not os.getenv("OPENAI_API_KEY"):
        return fallback
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2
    )
    reply = llm.invoke([SystemMessage(system), HumanMessage(user)])
    return str(reply.content).strip() or fallback


def _trace(state: DecisionState, name: str) -> list[str]:
    return [*state.get("trace", []), name]


def _criteria(state: DecisionState) -> list[str]:
    return state.get("criteria") or ["impact", "cost", "risk", "effort"]


# ----------------------------------------------------------------------
# 1. Research agent
# ----------------------------------------------------------------------
def research_agent(state: DecisionState) -> DecisionState:
    """Gather evidence and trade-offs for every option."""
    criteria = _criteria(state)
    lines = [f"Question: {state['question']}"]
    if state.get("context"):
        lines.append(f"Context: {state['context']}")
    for option in state["options"]:
        checks = ", ".join(f"{c}: evaluate {option} on {c}" for c in criteria)
        lines.append(f"- {option} -> {checks}")
    fallback = "\n".join(lines)
    research = _ask(
        "You are a research analyst. For each option, give evidence, "
        "strengths, weaknesses, and risks against the criteria. Be concise.",
        fallback,
        fallback,
    )
    return {"research": research, "trace": _trace(state, "research")}


# ----------------------------------------------------------------------
# 2. Writer agent
# ----------------------------------------------------------------------
def writer_agent(state: DecisionState) -> DecisionState:
    """Turn the research into a readable decision memo."""
    criteria = ", ".join(_criteria(state))
    options = " vs. ".join(state["options"])
    fallback = (
        f"# Decision memo: {state['question']}\n\n"
        f"Options considered: {options}.\n"
        f"Criteria: {criteria}.\n\n"
        f"## Evidence\n{state.get('research', '')}\n\n"
        "## Summary\nEach option was weighed against every criterion "
        "above; the Decision agent makes the final call."
    )
    if state.get("review"):
        fallback += f"\n\nRevision note: addressed reviewer feedback: {state['review']}"
    draft = _ask(
        "You are a technical writer. Write a short decision memo comparing "
        "the options against the criteria, using only the research given. "
        "Address any reviewer feedback.",
        f"Research:\n{state.get('research', '')}\n\n"
        f"Reviewer feedback:\n{state.get('review', 'none')}",
        fallback,
    )
    return {"draft": draft, "trace": _trace(state, "writer")}


# ----------------------------------------------------------------------
# 3. Reviewer agent
# ----------------------------------------------------------------------
def reviewer_agent(state: DecisionState) -> DecisionState:
    """Critique the draft; approve it or send it back for revision."""
    draft = state.get("draft", "")
    missing = [o for o in state["options"] if o.lower() not in draft.lower()]
    missing += [c for c in _criteria(state) if c.lower() not in draft.lower()]
    if missing:
        review = f"Revise: the memo does not cover: {', '.join(missing)}."
        approved = False
    else:
        review = "Approved: every option and criterion is covered."
        approved = True
    verdict = _ask(
        "You are a critical reviewer. Reply starting with APPROVED if the "
        "memo covers every option and criterion, otherwise start with "
        "REVISE and say what is missing.",
        f"Options: {state['options']}\nCriteria: {_criteria(state)}\n\n{draft}",
        review,
    )
    approved = verdict.upper().startswith("APPROVED")
    revisions = state.get("revisions", 0) + (0 if approved else 1)
    return {
        "review": verdict,
        "approved": approved,
        "revisions": revisions,
        "trace": _trace(state, "reviewer"),
    }


# ----------------------------------------------------------------------
# 4. Decision agent
# ----------------------------------------------------------------------
def _score(option: str, state: DecisionState) -> int:
    """Offline scoring: overlap between the option and the brief."""
    brief = " ".join(
        [state.get("context", ""), " ".join(_criteria(state)), state.get("research", "")]
    ).lower()
    words = set(re.findall(r"[a-z0-9]+", option.lower()))
    return sum(brief.count(word) for word in words)


def decision_agent(state: DecisionState) -> DecisionState:
    """Pick one option and explain why, with a confidence score."""
    scored = sorted(
        ((option, _score(option, state)) for option in state["options"]),
        key=lambda pair: pair[1],
        reverse=True,
    )
    winner, top = scored[0]
    runner_up = scored[1][1] if len(scored) > 1 else 0
    confidence = round(min(0.95, 0.55 + 0.05 * max(0, top - runner_up)), 2)
    fallback = (
        f"Recommended: {winner}. It best matches the stated context and "
        f"criteria ({', '.join(_criteria(state))}) based on the research "
        "and the reviewed memo."
    )
    rationale = _ask(
        "You are the decision maker. Choose exactly one of the options, "
        "name it first, and justify it against the criteria in 3-4 sentences.",
        f"Options: {state['options']}\nMemo:\n{state.get('draft', '')}",
        fallback,
    )
    # If the LLM named a different option first, trust its choice.
    for option in state["options"]:
        if option.lower() in rationale.lower():
            winner = option
            break
    return {
        "recommendation": winner,
        "rationale": rationale,
        "confidence": confidence,
        "trace": _trace(state, "decision"),
    }
