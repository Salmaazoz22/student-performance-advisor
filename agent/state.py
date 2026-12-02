"""What the agent remembers while it works on one question."""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # The whole conversation. add_messages APPENDS new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]
    # One entry per tool call: iteration, action, tool_input, tool_output.
    tool_results: list[dict]
    # How many tool rounds have run so far (starts at 0, max 5).
    iteration: int
