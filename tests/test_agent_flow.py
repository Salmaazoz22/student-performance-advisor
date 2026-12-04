"""Tests for the agent loop with a scripted fake LLM (no API key needed)."""
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import MAX_ITERATIONS, build_graph
from agent.stubs import FAKE_TOOLS, ScriptedLLM


def tool_call(i, name="query_learning_graph", args=None):
    args = args if args is not None else {"query_type": "prerequisites", "name": "Calculus I"}
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def run(responses):
    graph = build_graph(ScriptedLLM(responses=responses), FAKE_TOOLS, "test prompt")
    return graph.invoke({"messages": [HumanMessage("question")], "tool_results": [], "iteration": 0})


def test_answer_without_tools_has_zero_iterations():
    final = run([AIMessage(content="Please tell me your study hours.")])
    assert final["iteration"] == 0
    assert final["tool_results"] == []
    assert final["messages"][-1].content == "Please tell me your study hours."


def test_one_tool_call_then_answer():
    final = run([tool_call(1), AIMessage(content="You need Algebra, Functions and Trigonometry.")])
    assert final["iteration"] == 1
    assert final["tool_results"][0]["action"] == "query_learning_graph"
    assert final["tool_results"][0]["tool_output"]["results"] == ["Algebra", "Functions", "Trigonometry"]
    assert "Algebra" in final["messages"][-1].content


def test_stops_after_five_iterations_and_finalizes():
    responses = [tool_call(i) for i in range(MAX_ITERATIONS)] + [AIMessage(content="Partial answer.")]
    final = run(responses)
    assert final["iteration"] == MAX_ITERATIONS
    assert len(final["tool_results"]) == MAX_ITERATIONS
    assert final["messages"][-1].content == "Partial answer."


def test_finalize_ignores_a_sixth_tool_call():
    final = run([tool_call(i) for i in range(MAX_ITERATIONS + 1)])
    assert final["iteration"] == MAX_ITERATIONS
    assert not final["messages"][-1].tool_calls
    assert "limit" in final["messages"][-1].content


def test_unknown_tool_returns_an_error_instead_of_crashing():
    final = run([tool_call(1, name="delete_everything", args={}), AIMessage(content="Sorry.")])
    assert final["tool_results"][0]["tool_output"]["status"] == "error"
    assert final["tool_results"][0]["tool_output"]["error_type"] == "unknown_tool"
