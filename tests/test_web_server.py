"""Tests for the web server (app/web/server.py).

run_agent is replaced by a fake, so these tests need no API key, no internet and no Neo4j.
"""
import pytest
from fastapi.testclient import TestClient

from app.web import server


class FakeAgent:
    """Stands in for run_agent and remembers the history it was given each time."""

    def __init__(self):
        self.received_histories = []

    def __call__(self, question, history=None):
        self.received_histories.append(history)
        new_history = list(history or []) + [question]  # plain strings are enough for the test
        return {
            "answer": f"Answer to: {question}",
            "iterations": 1,
            "log": [{"iteration": 1, "action": "query_learning_graph",
                     "tool_input": {"query_type": "prerequisites", "name": "Calculus I"},
                     "tool_output": {"status": "success", "name": "Calculus I",
                                     "results": ["Algebra", "Functions", "Trigonometry"]}}],
            "history": new_history,
        }


@pytest.fixture
def fake_agent(monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(server, "run_agent", fake)
    return fake


@pytest.fixture
def client():
    server._histories.clear()  # every test starts with no sessions
    with TestClient(server.app) as test_client:
        yield test_client


# ---- /api/graph ----
def test_graph_has_all_nodes_and_valid_links(client):
    data = client.get("/api/graph").json()
    nodes = data["nodes"]
    assert len(nodes) == 65
    types = [node["type"] for node in nodes]
    assert types.count("subject") == 5
    assert types.count("course") == 10
    assert types.count("topic") == 30
    assert types.count("resource") == 20

    ids = {node["id"] for node in nodes}
    assert len(ids) == 65  # ids are unique
    for link in data["links"]:
        assert link["source"] in ids
        assert link["target"] in ids
    link_types = {link["type"] for link in data["links"]}
    assert link_types == {"BELONGS_TO", "COVERS", "REQUIRES", "HAS_PREREQUISITE", "TEACHES"}


def test_topic_in_two_courses_is_one_node_with_two_covers_links(client):
    data = client.get("/api/graph").json()
    assert [n["id"] for n in data["nodes"]].count("Linear Regression") == 1
    covers = [l for l in data["links"] if l["type"] == "COVERS" and l["target"] == "Linear Regression"]
    assert len(covers) == 2


# ---- /api/chat and /api/reset ----
def test_chat_returns_answer_iterations_and_log(client, fake_agent):
    response = client.post("/api/chat", json={"session_id": "a", "message": "Hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Answer to: Hello"
    assert body["iterations"] == 1
    assert body["log"][0]["action"] == "query_learning_graph"
    assert "history" not in body  # the history never goes to the browser


def test_same_session_continues_history_other_session_starts_empty(client, fake_agent):
    client.post("/api/chat", json={"session_id": "a", "message": "first"})
    client.post("/api/chat", json={"session_id": "a", "message": "second"})
    client.post("/api/chat", json={"session_id": "b", "message": "other"})
    assert fake_agent.received_histories[0] is None
    assert fake_agent.received_histories[1] == ["first"]
    assert fake_agent.received_histories[2] is None


def test_reset_clears_history(client, fake_agent):
    client.post("/api/chat", json={"session_id": "a", "message": "first"})
    assert client.post("/api/reset", json={"session_id": "a"}).status_code == 200
    client.post("/api/chat", json={"session_id": "a", "message": "again"})
    assert fake_agent.received_histories[-1] is None


def test_empty_message_is_400(client, fake_agent):
    response = client.post("/api/chat", json={"session_id": "a", "message": "   "})
    assert response.status_code == 400
    assert fake_agent.received_histories == []  # the agent was not called


def test_agent_error_is_500_with_detail(client, monkeypatch):
    def broken_agent(question, history=None):
        raise ConnectionError("AuraDB is paused")

    monkeypatch.setattr(server, "run_agent", broken_agent)
    response = client.post("/api/chat", json={"session_id": "a", "message": "Hi"})
    assert response.status_code == 500
    assert "AuraDB is paused" in response.json()["detail"]


# ---- /api/runs ----
def test_runs_lists_the_eight_saved_runs(client):
    runs = client.get("/api/runs").json()
    assert len(runs) == 8
    assert [run["scenario"] for run in runs] == list(range(1, 9))
    scenario_3 = runs[2]
    assert scenario_3["name"] == "scenario_3_prerequisites.jsonl"
    assert scenario_3["question"] == "What do I need to learn before Calculus I?"


def test_run_entries_are_returned(client):
    entries = client.get("/api/runs/scenario_8_five_iteration_limit.jsonl").json()
    assert len(entries) == 5
    assert entries[-1]["iteration"] == 5
    assert entries[0]["action"] == "query_learning_graph"


@pytest.mark.parametrize("name", ["unknown.jsonl", "..%2F..%2F.env", "..%5C..%5C.env", "scenario_1.txt"])
def test_unknown_or_path_traversal_run_is_404(client, name):
    assert client.get(f"/api/runs/{name}").status_code == 404


# ---- the page ----
def test_index_returns_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Agent Mind" in response.text
