from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from llm import MockProvider
from main import app, get_llm
from rag import load_chunks, retrieve
from tools import run_tool, tickets

client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_llm_and_empty_tickets() -> Iterator[None]:
    app.dependency_overrides[get_llm] = MockProvider
    tickets.clear()
    yield
    app.dependency_overrides.clear()
    tickets.clear()


def test_health_reports_provider() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "provider": "mock", "model": "mock"}


def test_retrieve_finds_the_password_doc() -> None:
    found = retrieve("How do I reset my password?", load_chunks())

    assert found[0].source == "password-reset.md"


def test_ask_answers_from_the_docs() -> None:
    response = client.post("/ask", json={"question": "Which Wi-Fi network should guests use?"})

    body = response.json()
    assert response.status_code == 200
    assert "wifi.md" in body["sources"]
    assert "Corp-Guest" in body["answer"]
    assert body["tickets_created"] == []


def test_ask_opens_a_ticket_for_a_broken_laptop() -> None:
    response = client.post("/ask", json={"question": "My laptop is broken, it's urgent"})

    body = response.json()
    assert body["tickets_created"] == ["Created ticket #1 (high): My laptop is broken, it's urgent"]
    assert len(tickets) == 1


def test_ask_says_it_does_not_know() -> None:
    response = client.post("/ask", json={"question": "What is the parking policy for motorcycles?"})

    assert "don't know" in response.json()["answer"]


def test_ask_rejects_a_too_short_question() -> None:
    response = client.post("/ask", json={"question": "hi"})

    assert response.status_code == 422


def test_run_tool_rejects_bad_priority() -> None:
    text, is_error = run_tool("create_it_ticket", {"title": "Printer jammed", "priority": "urgent"})

    assert is_error
    assert tickets == []
