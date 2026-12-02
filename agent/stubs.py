"""TEMPORARY fakes so the graph can run before Rowayda's real LLM and tools are ready.

They return the same JSON shapes as the real tools on main, so nothing else changes
when we switch to the real ones.
"""
import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


@tool
def predict_performance(study_hours_per_week: float, attendance_percent: float,
                        previous_score: float, tutoring_sessions: int,
                        sleep_hours: float, motivation_level: str) -> str:
    """FAKE: predict a student's final exam score (0-100) from six study habits."""
    return json.dumps({"status": "success", "tool": "predict_performance",
                       "predicted_score": 67.8, "scale": "0-100"})


@tool
def search_study_resources(query: str, top_k: int = 3) -> str:
    """FAKE: search the study guides for advice on how to study."""
    return json.dumps({"status": "success", "tool": "search_study_resources",
                       "results": [{"text": "Solve practice problems under time limits ...",
                                    "source": "02_exam_preparation_strategies.md", "score": 0.65}]})


@tool
def query_learning_graph(query_type: str, name: str) -> str:
    """FAKE: look up prerequisites, topics, resources or related courses in the graph."""
    return json.dumps({"status": "success", "tool": "query_learning_graph",
                       "query_type": query_type, "name": name,
                       "results": ["Algebra", "Functions", "Trigonometry"]})


FAKE_TOOLS = [predict_performance, search_study_resources, query_learning_graph]
FAKE_SYSTEM_PROMPT = "You are a student performance advisor. (Temporary prompt.)"


class ScriptedLLM(FakeMessagesListChatModel):
    """A fake chat model that replies with a fixed list of messages, one per call."""

    def bind_tools(self, tools, **kwargs):
        return self  # the script already decides when to "call" a tool

    def _generate(self, *args, **kwargs):
        result = super()._generate(*args, **kwargs)
        for generation in result.generations:  # a fresh copy each time, like a real LLM reply
            generation.message = generation.message.model_copy(update={"id": None})
        return result


def make_fake_llm():
    """One tool call to the graph, then a final answer."""
    return ScriptedLLM(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "query_learning_graph",
            "args": {"query_type": "prerequisites", "name": "Calculus I"},
            "id": "call_1"}]),
        AIMessage(content="Before Calculus I you need Algebra, Functions and Trigonometry."),
    ])
