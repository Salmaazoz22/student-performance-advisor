"""The LangGraph workflow: LLM node -> tool node -> LLM node ... with a limit of 5 tool rounds."""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent.state import AgentState

MAX_ITERATIONS = 5

FINALIZE_INSTRUCTION = (
    "You have used the maximum of 5 tool rounds. Do not call any more tools. "
    "Answer now using only the tool results above. If part of the question is still "
    "unresolved, say clearly which part."
)


def build_graph(llm, tools, system_prompt, log_iteration=None):
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    def llm_node(state: AgentState):
        """The LLM reads the conversation and chooses: call a tool, ask the user, or answer."""
        reply = llm_with_tools.invoke([SystemMessage(system_prompt)] + state["messages"])
        return {"messages": [reply]}

    def tool_node(state: AgentState):
        """Run every tool the LLM asked for. One run of this node = one iteration."""
        iteration = state["iteration"] + 1
        tool_messages, results = [], []
        for call in state["messages"][-1].tool_calls:
            output = _run_tool(tools_by_name, call)
            tool_messages.append(ToolMessage(content=json.dumps(output), tool_call_id=call["id"],
                                             name=call["name"]))
            results.append({"iteration": iteration, "action": call["name"],
                            "tool_input": call["args"], "tool_output": output})
            if log_iteration:
                log_iteration(iteration, call["name"], call["args"], output)
        return {"messages": tool_messages,
                "tool_results": state["tool_results"] + results,
                "iteration": iteration}

    def finalize_node(state: AgentState):
        """Limit reached: one last LLM call that must answer from the results it already has."""
        reply = llm_with_tools.invoke([SystemMessage(system_prompt)] + state["messages"]
                                      + [HumanMessage(FINALIZE_INSTRUCTION)])
        if reply.tool_calls:  # it still asked for a tool: we don't run it
            reply = AIMessage(reply.content or "I reached the limit of 5 tool rounds before I could finish.")
        return {"messages": [reply]}

    def after_llm(state: AgentState):
        """Conditional edge 1: did the LLM ask for a tool?"""
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "end"

    def after_tools(state: AgentState):
        """Conditional edge 2: is there another iteration left?"""
        return "llm" if state["iteration"] < MAX_ITERATIONS else "finalize"

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", after_llm, {"tools": "tools", "end": END})
    graph.add_conditional_edges("tools", after_tools, {"llm": "llm", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()


def _run_tool(tools_by_name, call):
    """Run one tool and always return a dict, even if the tool is unknown or crashes."""
    tool = tools_by_name.get(call["name"])
    if tool is None:
        return {"status": "error", "error_type": "unknown_tool",
                "message": f"There is no tool named '{call['name']}'."}
    try:
        raw = tool.invoke(call["args"])
    except Exception as exc:
        return {"status": "error", "error_type": "tool_crashed", "message": str(exc)}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {"status": "success", "raw": str(raw)}
