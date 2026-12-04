"""run_agent(): the one function the CLI calls."""
from langchain_core.messages import HumanMessage

from agent.graph import build_graph
# Task 7 in the brief: replace these fakes with Rowayda's real LLM, tools, prompt and logger.
from agent.stubs import FAKE_SYSTEM_PROMPT, FAKE_TOOLS, make_fake_llm

_graph = None


def _get_graph():
    global _graph
    if _graph is None:  # build once, reuse for every question
        _graph = build_graph(make_fake_llm(), FAKE_TOOLS, FAKE_SYSTEM_PROMPT)
    return _graph


def run_agent(question: str, history: list | None = None) -> dict:
    messages = list(history or []) + [HumanMessage(question)]
    final = _get_graph().invoke({"messages": messages, "tool_results": [], "iteration": 0})
    return {
        "answer": _text(final["messages"][-1]),
        "iterations": final["iteration"],
        "log": final["tool_results"],
        "history": final["messages"],  # pass it back next turn so the agent remembers the chat
    }


def _text(message) -> str:
    """Some LLMs return a list of content parts instead of plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
