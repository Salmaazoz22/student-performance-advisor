"""run_agent(): the one function the CLI calls."""
from langchain_core.messages import HumanMessage

from agent.graph import build_graph
from agent.llm import get_llm
from agent.logger import log_iteration, start_new_run
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS

_graph = None


def _get_graph():
    global _graph
    if _graph is None:  # build once, reuse for every question
        _graph = build_graph(get_llm(), TOOLS, SYSTEM_PROMPT, log_iteration)
    return _graph


def run_agent(question: str, history: list | None = None) -> dict:
    start_new_run()  # one log file per question in logs/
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
