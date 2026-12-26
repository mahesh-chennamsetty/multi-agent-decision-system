# Multi-Agent Decision System

A multi-agent decision-making system built with **LangGraph** and **FastAPI**. Four specialized agents — **Research**, **Writer**, **Reviewer**, and **Decision** — collaborate in a stateful graph to turn a question with competing options into a reviewed recommendation with a full audit trail.

> Works out of the box with **no API key** (deterministic offline fallbacks), and upgrades to LLM-powered agents when `OPENAI_API_KEY` is set.

## Why multi-agent?

A single prompt that researches, writes, critiques, and decides tends to skip steps and hide its reasoning. Splitting the work gives each concern its own agent, its own prompt, and a visible hand-off:

| Agent | Responsibility | Writes to state |
| --- | --- | --- |
| **Research** | Gathers evidence, strengths, weaknesses, and risks for every option against the criteria | `research` |
| **Writer** | Turns the research into a readable decision memo | `draft` |
| **Reviewer** | Critiques the memo; approves it or sends it back with specific feedback | `review`, `approved`, `revisions` |
| **Decision** | Picks one option, justifies it, and reports a confidence score | `recommendation`, `rationale`, `confidence` |

## Architecture

```mermaid
flowchart LR
    A[START] --> B[Research agent]
    B --> C[Writer agent]
    C --> D[Reviewer agent]
    D -->|revise, bounded by max_revisions| C
    D -->|approved| E[Decision agent]
    E --> F[END]
```

- **State** (`app/state.py`) — a single typed `DecisionState` flows through the graph; each agent reads what it needs and writes only its own fields, so every run is traceable.
- **Graph** (`app/graph.py`) — LangGraph `StateGraph` with a conditional edge after the Reviewer. The revision loop is bounded by `max_revisions`, so a run always terminates.
- **Agents** (`app/agents.py`) — plain `state -> partial state` functions, unit-testable without LangGraph. LLM calls are lazy and optional.
- **API** (`app/main.py`) — FastAPI service with Pydantic request/response models and interactive docs at `/docs`.

## Quickstart

```bash
git clone https://github.com/mahesh-chennamsetty/multi-agent-decision-system.git
cd multi-agent-decision-system
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: enable LLM-powered agents
cp .env.example .env   # then set OPENAI_API_KEY

uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try the API interactively.

## Usage

```bash
curl -X POST http://127.0.0.1:8000/decide \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which database should we adopt?",
    "options": ["PostgreSQL", "MongoDB"],
    "context": "Relational data, strong consistency, small team.",
    "criteria": ["consistency", "cost", "operational effort"],
    "max_revisions": 2
  }'
```

Response (abridged):

```json
{
  "recommendation": "PostgreSQL",
  "rationale": "Recommended: PostgreSQL. It best matches the stated context...",
  "confidence": 0.6,
  "research": "Question: Which database should we adopt? ...",
  "draft": "# Decision memo: Which database should we adopt? ...",
  "review": "Approved: every option and criterion is covered.",
  "revisions": 0,
  "trace": ["research", "writer", "reviewer", "decision"]
}
```

Other endpoints: `GET /` (service info) and `GET /health`.

You can also use it as a library:

```python
from app.graph import run_decision

result = run_decision(
    question="Build or buy an analytics pipeline?",
    options=["Build in-house", "Buy a vendor platform"],
    context="Small data team, need dashboards within one quarter.",
    criteria=["time to value", "total cost", "maintenance"],
)
print(result["recommendation"], result["confidence"])
```

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | No | — | Enables LLM-powered agents; without it, deterministic fallbacks run offline |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Chat model used by the agents |

## Project structure

```text
multi-agent-decision-system/
├── app/
│   ├── agents.py    # Research, Writer, Reviewer, Decision agents
│   ├── graph.py     # LangGraph workflow + run_decision()
│   ├── main.py      # FastAPI app (POST /decide)
│   └── state.py     # Shared DecisionState
├── tests/
│   └── test_graph.py
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

## Tests

Tests run fully offline — no API key needed:

```bash
pip install -r requirements-dev.txt
pytest -q
```

They cover the end-to-end workflow (recommendation is one of the options, all four agents run in order), input validation (at least two options), and the `/health` and `/decide` endpoints.

## Roadmap

- [ ] Web-search tool for the Research agent
- [ ] Weighted scoring matrix in the Decision agent
- [ ] Streaming agent progress over Server-Sent Events
- [ ] Persistent run history and decision log
- [ ] Docker image and one-click deploy

## License

[MIT](LICENSE)
