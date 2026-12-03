"""
LangChain tool wrappers for the Student Performance Advisor agent  (Member 5 - Rowayda)

This file turns the three real functions (tools/ml_tool.py, tools/vector_tool.py,
tools/graph_tool.py) into LangChain tools the LLM can call, and exports them as TOOLS.

How the LLM learns about a tool:
  The @tool decorator reads three things from each function below and sends them to the model:
    1. the NAME            (= the function name, so tool names equal function names)
    2. the DESCRIPTION     (= the docstring: what it does, when to use it, valid ranges)
    3. the ARGUMENT SCHEMA (= built from the type hints: float, int, str)
  The model then answers with a tool name + JSON arguments; LangGraph runs the function.

Two safety nets (the real tools already never raise - these are the second net):
  - safe_tool_call(): catches ANY exception raised while a tool runs and turns it into
    {"status": "error", "error_type": "tool_crashed", "message": ...}.
  - _on_bad_arguments(): if the LLM sends arguments of the wrong type or leaves one out, the
    schema check fails BEFORE our function runs; this turns that failure into an error result.

Every tool returns JSON TEXT (a string) so the LLM can read it, and every result has
"status": "success" or "status": "error".
"""

import json
from typing import Any, Callable

from langchain_core.tools import tool

MAX_ERROR_TEXT = 200  # keep error messages short


# ======================================================================================
# Safety wrapper
# ======================================================================================
def _error(tool_name: str, error_type: str, message: str) -> dict:
    """An error result in the same shape the real tools use."""
    return {"status": "error", "tool": tool_name, "error_type": error_type, "message": message}


def safe_tool_call(tool_name: str, func: Callable[..., Any], **kwargs) -> str:
    """Run func(**kwargs) and ALWAYS return JSON text - never raise.

    - If func raises (a missing library, a bug, a broken file ...), return a
      "tool_crashed" error result instead of crashing the agent.
    - If func returns something that is not a dict, that also counts as a crash, because
      the contract says every tool returns a dictionary.
    """
    try:
        result = func(**kwargs)
        if not isinstance(result, dict):
            result = _error(
                tool_name,
                "tool_crashed",
                f"{tool_name} returned {type(result).__name__} instead of a dictionary",
            )
    except Exception as exc:  # deliberately broad: this is the last safety net
        message = f"{tool_name} failed unexpectedly ({type(exc).__name__}): {exc}"
        result = _error(tool_name, "tool_crashed", message[:MAX_ERROR_TEXT])
    # default=str: if a value is not JSON-serializable, write it as text instead of failing
    return json.dumps(result, ensure_ascii=False, default=str)


# def _on_bad_arguments(exc: Exception) -> str:
#     """Called by LangChain when the LLM's arguments fail the schema check (wrong type or a
#     missing argument). Returns an error result as JSON text instead of raising."""
#     try:
#         details = "; ".join(
#             f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
#             for err in exc.errors()
#         )
#     except Exception:
#         details = str(exc)
#     message = f"The tool arguments are invalid - {details}"
#     return json.dumps(
#         _error("unknown", "invalid_input", message[:MAX_ERROR_TEXT]), ensure_ascii=False
#     )

def _make_bad_arguments_handler(tool_name: str):
    """Build the handler LangChain calls when the LLM's arguments fail the schema check
    (wrong type, a missing argument, or null for a required value). It returns an error
    result as JSON text instead of raising, and names the tool and the problem fields."""

    def handler(exc: Exception) -> str:
        try:
            problems = [
                f"{'.'.join(str(p) for p in err.get('loc', ()))} ({err.get('msg', 'invalid')})"
                for err in exc.errors()
            ]
            details = "; ".join(problems)
        except Exception:
            details = str(exc)
        message = (
            f"The arguments are missing or invalid: {details}. "
            "Do not guess values - ask the student for the missing ones."
        )
        return json.dumps(
            _error(tool_name, "invalid_input", message[:MAX_ERROR_TEXT]), ensure_ascii=False
        )

    return handler

# ======================================================================================
# The three tools
# The real functions are imported INSIDE each tool (lazy import), so a missing library or
# a broken module raises inside safe_tool_call and becomes a "tool_crashed" result.
# ======================================================================================
@tool
def predict_performance(
    study_hours_per_week: float,
    attendance_percent: float,
    previous_score: float,
    tutoring_sessions: int,
    sleep_hours: float,
    motivation_level: str,
) -> str:
    """Predict a student's final exam score (0-100) from six facts: study_hours_per_week \
(0-60), attendance_percent (0-100), previous_score (0-100), tutoring_sessions (whole number \
0-10, per month), sleep_hours (0-12, per night) and motivation_level ("Low", "Medium" or \
"High"). Use it when the student asks what score to expect, or for what-if questions (call it \
once per scenario with the changed value and compare the results). All six values are \
required: if one is missing, ask the student for it and never guess. Do not use it for study \
advice or for course information. Returns JSON: status "success" with predicted_score, or \
status "error" with a message that names the invalid argument. The score is an estimate \
(about 1.2 points off on average)."""

    def _call(**kwargs):
        from tools.ml_tool import predict_performance as real_tool

        return real_tool(**kwargs)

    return safe_tool_call(
        "predict_performance",
        _call,
        study_hours_per_week=study_hours_per_week,
        attendance_percent=attendance_percent,
        previous_score=previous_score,
        tutoring_sessions=tutoring_sessions,
        sleep_hours=sleep_hours,
        motivation_level=motivation_level,
    )


@tool
def search_study_resources(query: str, top_k: int = 3) -> str:
    """Semantic search over ten study guides (spaced repetition, exam preparation, time \
management, note-taking, math and programming study tips, memorization, test anxiety, group \
study, weekly planning). Use it when the student asks HOW to study or what advice or \
techniques to use. query is a short natural-language description of what the student needs \
(it must not be empty); top_k is how many passages to return (default 3). Do not use it to \
predict a score or to look up courses and prerequisites. Returns JSON: status "success" with \
a list of results, each with text, source (the file name to cite) and score (0-1, higher is \
more similar); an EMPTY results list means nothing relevant was found. Status "error" has an \
error_type and a message."""

    def _call(**kwargs):
        from tools.vector_tool import search_study_resources as real_tool

        return real_tool(**kwargs)

    return safe_tool_call("search_study_resources", _call, query=query, top_k=top_k)


@tool
def query_learning_graph(query_type: str, name: str) -> str:
    """Answer relationship questions about courses and topics from a Neo4j knowledge graph. \
query_type must be one of: "prerequisites" (what to learn BEFORE a course or topic; name is \
a course or topic), "topics_of_course" (topics a course covers; name is a course), \
"resources_for_topic" (learning resources that teach a topic; name is a topic), \
"related_courses" (courses in the same subject or linked by a prerequisite; name is a \
course). name is the course name, course code or topic name; upper or lower case does not \
matter. Use it for questions such as "what do I need to learn before Calculus I?". Do not \
use it for study techniques or score predictions. Returns JSON: status "success" with a \
list of results (an empty list means the entity exists but has no results), or status \
"error" with an error_type (for example not_found or invalid_query_type) and a message."""

    def _call(**kwargs):
        from tools.graph_tool import query_learning_graph as real_tool

        return real_tool(**kwargs)

    return safe_tool_call("query_learning_graph", _call, query_type=query_type, name=name)


# ======================================================================================
# Export
# ======================================================================================
TOOLS = [predict_performance, search_study_resources, query_learning_graph]

# Wrong-type or missing arguments from the LLM become an error result instead of an exception.
# for _tool in TOOLS:
#     _tool.handle_validation_error = _on_bad_arguments

for _tool in TOOLS:
    _tool.handle_validation_error = _make_bad_arguments_handler(_tool.name)