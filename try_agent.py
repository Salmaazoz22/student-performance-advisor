"""Throwaway test loop: run one question through LLM + tools + logger (max 5 iterations)."""

import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.llm import get_llm_with_tools
from agent.logger import log_iteration, start_new_run
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS

MAX_ITERATIONS = 5


def _text(content):
    """Some models return the answer as a list of parts instead of a string."""
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content


def run(question):
    start_new_run()  # one log file per question
    llm = get_llm_with_tools()
    tools_by_name = {t.name: t for t in TOOLS}
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    for i in range(1, MAX_ITERATIONS + 1):
        ai = llm.invoke(messages)
        messages.append(ai)

        if not ai.tool_calls:  # no tool needed: this is a question to the user or the answer
            log_iteration(i, "final_answer", None, None, "no tool call")
            return _text(ai.content)

        for call in ai.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                output = json.dumps({"status": "error", "tool": call["name"],
                                     "error_type": "unknown_tool", "message": "no such tool"})
            else:
                output = tool.invoke(call["args"])
            log_iteration(i, call["name"], call["args"], output, _text(ai.content) or None)
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))

    return "(stopped: reached the 5-iteration limit)"


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What do I need to learn before Calculus I?"
    print("\nANSWER:\n" + str(run(question)))