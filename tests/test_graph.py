"""Tests run offline: no OPENAI_API_KEY is required."""

import pytest
from fastapi.testclient import TestClient

from app.graph import run_decision
from app.main import app

client = TestClient(app)


def test_run_decision_recommends_one_of_the_options():
    result = run_decision(
        question="Which database should we adopt?",
        options=["PostgreSQL", "MongoDB"],
        context="Relational data, strong consistency, small team.",
        criteria=["consistency", "cost", "operational effort"],
    )
    assert result["recommendation"] in {"PostgreSQL", "MongoDB"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["rationale"]


def test_all_four_agents_run_in_order():
    result = run_decision("Build or buy analytics?", ["Build", "Buy"])
    assert result["trace"][0] == "research"
    assert result["trace"][-1] == "decision"
    assert {"research", "writer", "reviewer", "decision"} <= set(result["trace"])


def test_at_least_two_options_are_required():
    with pytest.raises(ValueError):
        run_decision("Only one choice?", ["Solo"])


def test_health_endpoint():
    assert client.get("/health").json() == {"status": "ok"}


def test_decide_endpoint_returns_audit_trail():
    response = client.post(
        "/decide",
        json={
            "question": "Which cloud region should host the API?",
            "options": ["ap-south-1", "eu-west-1"],
            "context": "Most users are in India; latency matters most.",
            "criteria": ["latency", "cost", "compliance"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["recommendation"] in {"ap-south-1", "eu-west-1"}
    assert body["trace"][-1] == "decision"
