"""
Iteration logger for the Student Performance Advisor agent  (Member 5 - Rowayda)

log_iteration(...) is called by the LangGraph agent (Salma Azoz) once per iteration.
It does two things:
  1. prints ONE readable line to the console, and
  2. appends ONE JSON line to  logs/run_<date-time>.jsonl  (the "JSON Lines" format).

Why a log at all?
  The log is our proof that the agent chose its actions itself: every line shows which
  action the LLM picked, what it sent to the tool, and what the tool really returned.

One line of the log file looks like this:
  {"iteration": 1, "action": "predict_performance", "reasoning": "user gave all six values",
   "tool_input": {...}, "tool_output": {"status": "success", "predicted_score": 67.8, ...}}

A step that is not a tool call (the LLM asks the user a question, or gives the final
answer) is logged too, with an action such as "ask_user" or "final_answer".
"""

import json
from datetime import datetime
from pathlib import Path

# logs/ folder in the repo root (built from this file's location, so it does not matter
# from which folder Python was started).
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# The log file of the current run. None = "not created yet"; it is created on the first
# log_iteration() call so the file name holds the time the run really started.
_run_file = None


def start_new_run() -> None:
    """Make the next log_iteration() call start a NEW file logs/run_<date-time>.jsonl.

    Optional helper: call it at the start of each question if every question should have
    its own log file (useful for the test scenarios). If you never call it, all
    iterations of one program run go into the same file.
    """
    global _run_file
    _run_file = None


def _current_log_file() -> Path:
    """Return the log file of this run, creating the folder and the name on first use."""
    global _run_file
    if _run_file is None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        _run_file = LOG_DIR / f"run_{stamp}.jsonl"
    return _run_file


def _as_data(value):
    """Tools return JSON *text*. Turn it back into a dict so the log file holds real JSON
    (not a string full of backslashes). Anything that is not JSON text stays unchanged."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _shorten(text: str, limit: int = 110) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _summarize_output(output) -> str:
    """A short human-readable summary of a tool result for the console line."""
    if output is None:
        return "-"
    if isinstance(output, dict):
        status = output.get("status")
        if status == "error":
            return _shorten(f"ERROR {output.get('error_type')}: {output.get('message')}")
        if status == "success":
            if "predicted_score" in output:
                return f"success, predicted_score={output['predicted_score']}"
            if isinstance(output.get("results"), list):
                return f"success, {len(output['results'])} result(s)"
            return "success"
    return _shorten(str(output))


def log_iteration(iteration, action, tool_input, tool_output, reasoning=None):
    """Log one agent iteration: print one line and append one JSON line to the log file.

    iteration   : the iteration number (1, 2, 3 ...)
    action      : the tool the LLM chose, or "ask_user" / "final_answer" if no tool was used
    tool_input  : the arguments sent to the tool (a dict), or None
    tool_output : what the tool returned (dict or JSON text), or None
    reasoning   : optional short explanation of why the LLM chose this action

    This function never raises: a logging problem must not stop the agent.
    """
    tool_input = _as_data(tool_input)
    tool_output = _as_data(tool_output)

    record = {
        "iteration": iteration,
        "action": action,
        "reasoning": reasoning,
        "tool_input": tool_input,
        "tool_output": tool_output,
    }

    # --- 1. one readable line on the console ------------------------------------------
    line = (
        f"[iteration {iteration}] action={action}"
        f" | input={_shorten(json.dumps(tool_input, ensure_ascii=False, default=str))}"
        f" | output={_summarize_output(tool_output)}"
    )
    if reasoning:
        line += f" | reasoning={_shorten(str(reasoning))}"
    print(line)

    # --- 2. one JSON line in logs/run_<date-time>.jsonl ---------------------------------
    try:
        with open(_current_log_file(), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        print(f"[logger] WARNING: could not write the log file ({exc})")