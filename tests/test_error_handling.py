"""
Tests for the error handling of the tool wrappers  (Member 5 - Rowayda)

Run from the repo root:   pytest tests/test_error_handling.py

They check the three promises of agent/tools.py:
  1. a bad input sent through TOOLS comes back as a JSON error result (status "error"),
  2. a tool that crashes (a fake one, or a missing library) is caught by the safety wrapper,
  3. every result is JSON text the LLM can read.
"""

import json
import sys

from agent.tools import TOOLS, safe_tool_call

TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def run_tool(name, arguments):
    """Call a tool the way LangGraph does and parse its JSON text result."""
    raw = TOOLS_BY_NAME[name].invoke(arguments)
    assert isinstance(raw, str), "a tool must return JSON text"
    return json.loads(raw)


# --- the three tools are exported with the agreed names -------------------------------
def test_tool_names_equal_function_names():
    assert set(TOOLS_BY_NAME) == {
        "predict_performance",
        "search_study_resources",
        "query_learning_graph",
    }


# --- bad inputs through TOOLS come back as status "error" -----------------------------
def test_attendance_150_returns_error():
    result = run_tool(
        "predict_performance",
        {
            "study_hours_per_week": 10,
            "attendance_percent": 150,
            "previous_score": 70,
            "tutoring_sessions": 1,
            "sleep_hours": 7,
            "motivation_level": "Medium",
        },
    )
    assert result["status"] == "error"
    assert result["error_type"] == "invalid_input"
    assert "attendance_percent" in result["message"]


def test_unknown_query_type_returns_error():
    result = run_tool("query_learning_graph", {"query_type": "favorite_color", "name": "Calculus I"})
    assert result["status"] == "error"
    assert result["error_type"] == "invalid_query_type"


def test_empty_search_returns_error():
    result = run_tool("search_study_resources", {"query": "   "})
    assert result["status"] == "error"
    assert result["error_type"] == "invalid_input"


def test_wrong_argument_type_returns_error_not_exception():
    # "abc" is not a number: the schema check fails before our function runs,
    # and the error must still come back as JSON text.
    result = run_tool(
        "predict_performance",
        {
            "study_hours_per_week": "abc",
            "attendance_percent": 80,
            "previous_score": 70,
            "tutoring_sessions": 1,
            "sleep_hours": 7,
            "motivation_level": "Medium",
        },
    )
    assert result["status"] == "error"
    assert result["error_type"] == "invalid_input"


def test_missing_argument_returns_error_not_exception():
    result = run_tool("predict_performance", {"study_hours_per_week": 10})
    assert result["status"] == "error"


# --- a crashing tool is caught by the wrapper -----------------------------------------
def test_fake_tool_that_raises_is_caught():
    def crashing_tool(**kwargs):
        raise RuntimeError("boom")

    result = json.loads(safe_tool_call("fake_tool", crashing_tool, x=1))
    assert result["status"] == "error"
    assert result["error_type"] == "tool_crashed"
    assert result["tool"] == "fake_tool"
    assert "boom" in result["message"]


def test_tool_returning_non_dict_is_caught():
    result = json.loads(safe_tool_call("fake_tool", lambda **kw: "not a dict"))
    assert result["status"] == "error"
    assert result["error_type"] == "tool_crashed"


def test_missing_library_is_caught(monkeypatch):
    # Setting a module to None in sys.modules makes "import" fail, like a missing library.
    monkeypatch.setitem(sys.modules, "tools.ml_tool", None)
    result = run_tool(
        "predict_performance",
        {
            "study_hours_per_week": 10,
            "attendance_percent": 80,
            "previous_score": 70,
            "tutoring_sessions": 1,
            "sleep_hours": 7,
            "motivation_level": "Medium",
        },
    )
    assert result["status"] == "error"
    assert result["error_type"] == "tool_crashed"