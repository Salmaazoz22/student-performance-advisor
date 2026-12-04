# Tool Integration & Reliability (Member 5 – Rowayda)

This part of the project connects the three tools (ML prediction, study-resource search, learning graph) to the
LLM and makes the connection **reliable**: tool descriptions the LLM can understand, structured errors instead
of crashes, a system prompt that prevents invented values and sources, and a log of every agent iteration.

It provides four building blocks that the LangGraph agent (`agent/graph.py`, Member 4) plugs in:

| File | What it provides |
|---|---|
| `agent/llm.py` | `get_llm()` – the chat model (Gemini or Ollama, temperature 0); `get_llm_with_tools()` – the same model with the tools bound |
| `agent/tools.py` | `TOOLS` – the three wrapped tools, plus the safety wrapper `safe_tool_call()` |
| `agent/prompts.py` | `SYSTEM_PROMPT` – the instructions the LLM reads first |
| `agent/logger.py` | `log_iteration(...)` – one console line and one JSON line per iteration |

Tests: `tests/test_error_handling.py` (9 tests) and `tests/test_logger.py` (3 tests).

---

## 1. How the pieces fit together

```
student question
      │
      ▼
 SYSTEM_PROMPT + question ──► LLM (get_llm_with_tools)
                                  │  decides: call a tool / ask the student / answer
                                  ▼
                         TOOLS (agent/tools.py)
                  ┌────────────┼─────────────────┐
                  ▼            ▼                 ▼
        predict_performance  search_study_   query_learning_graph
        (tools/ml_tool.py)   resources       (tools/graph_tool.py)
                             (tools/vector_tool.py)
                                  │  JSON text with "status"
                                  ▼
                       back to the LLM ... (max 5 iterations, enforced by the agent)
                                  │
                                  ▼
                             final answer

 every step ──► log_iteration() ──► console line + logs/run_<date-time>.jsonl
```

The LLM never runs code itself. It only returns a **tool name plus JSON arguments**; the agent runs the tool and
gives the JSON result back to the LLM.

---

## 2. Setup

Tested with Python 3.10 on Windows.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements_ml.txt -r requirements_vector.txt -r requirements_graph.txt -r requirements_agent.txt
copy .env.example .env
```

(macOS/Linux: `source .venv/bin/activate` and `cp .env.example .env`.)

`requirements_agent.txt` includes the LangChain packages for both providers. To use Ollama you also need the
Ollama application itself (ollama.com) and a pulled model: `ollama pull llama3.1:8b` (about 5 GB).

Then edit `.env`. It is in `.gitignore` – **never commit it**. `.env.example` contains placeholders only.

```dotenv
# Neo4j AuraDB – the URI, user and password come from Rawan (never share them in chat or Git)
NEO4J_URI=neo4j+s://<your-instance-id>.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=<password from Rawan>

# LLM – keep exactly ONE active LLM_PROVIDER line
LLM_PROVIDER=gemini                          # or: ollama
GOOGLE_API_KEY=<your Google AI Studio key>   # only for gemini
# GEMINI_MODEL=                              # optional, overrides the default Gemini model
# OLLAMA_MODEL=                              # optional, overrides the default Ollama model
# OLLAMA_BASE_URL=http://localhost:11434     # optional, ollama only
```

**Quick checks** (from the repo root, virtual environment active)

```bat
python tools/graph_tool.py prerequisites "Calculus I"
python -c "from agent.llm import get_llm; print(get_llm().invoke('Say hello in one short sentence.').content)"
python -c "from agent.llm import get_llm_with_tools; print(get_llm_with_tools().invoke('What do I need to learn before Calculus I?').tool_calls)"
```

The first should print `Algebra`, `Functions` and `Trigonometry`. The second should print a greeting. The third should
print a call to `query_learning_graph` with `query_type: prerequisites` and `name: Calculus I`.

---

## 3. The LLM: two providers, one setting

`get_llm()` reads `LLM_PROVIDER` from `.env` and returns a chat model with `temperature=0`. It is **not** bound to
the tools; the agent calls `get_llm().bind_tools(TOOLS)`, or you can call `get_llm_with_tools()`.

| | `gemini` (default) | `ollama` |
|---|---|---|
| Package | `langchain-google-genai` | `langchain-ollama` |
| Where it runs | Google's API | Your own computer |
| Default model | `gemini-3.5-flash-lite` | `llama3.1:8b` |
| Override with | `GEMINI_MODEL` | `OLLAMA_MODEL` |
| Needs | Free key from Google AI Studio, internet | Ollama installed, model pulled (`ollama pull llama3.1:8b`, about 5 GB) |
| Cost / limits | Free tier with rate limits | No cost, no limits |
| Speed | Fast | Slower, especially without a GPU |

Notes:

- There is **one model variable per provider**, so switching `LLM_PROVIDER` can never send a Gemini model name to
  Ollama (this caused a "model not found" error before the change).
- For Ollama, choose a model with the "tools" tag in the Ollama library. The context window is set to 8192 tokens
  (`OLLAMA_NUM_CTX` in `agent/llm.py`) because the system prompt, tool schemas and tool results do not fit in
  Ollama's small default.
- The default Gemini model, `gemini-3.5-flash-lite`, is the one used in all our test runs. It prints a warning
  that it **ignores `temperature`**, so its answers can differ slightly between runs; the tool choices were
  stable in our runs. The warning is harmless. Model names change over time; if a name is not found, set
  `GEMINI_MODEL` to a current one from Google AI Studio.

### Provider comparison

We ran the same six questions on both providers (`LLM_PROVIDER=gemini` with `gemini-3.5-flash-lite`, and
`LLM_PROVIDER=ollama` with `llama3.1:8b`). The logs are saved in `logs/model_comparison/`, one file per question
and provider (`gemini_q1_full_prediction.jsonl` … `ollama_q6_invalid_attendance.jsonl`).

| # | Test question | Gemini (`gemini-3.5-flash-lite`) | Ollama (`llama3.1:8b`) |
|---|---|---|---|
| 1 | All six values given: "What score will I get?" | Correct tool, valid arguments, predicted 67.8, says it is an estimate | Correct tool, valid arguments, predicted 67.8, says it is an estimate |
| 2 | Only study hours and attendance given | Asks for the four missing values, **no tool call** (as the prompt requires) | Calls the tool with `null` for the missing values; the safety net returns `invalid_input`; the model then asks correctly (one wasted iteration) |
| 3 | "How do I prepare for a math exam?" | Correct tool, three sources cited | Correct tool, three sources cited |
| 4 | "What do I need to learn before Calculus I?" | Correct tool: Algebra, Functions, Trigonometry | Correct tool: Algebra, Functions, Trigonometry |
| 5 | What-if (4 h → 8 h) plus "how should I study?" | Two predictions (59.7 and 60.8) and one search, then a combined answer in 4 iterations | **Fails**: writes the three calls as plain text; no tool runs, and the log shows only a `final_answer` |
| 6 | Attendance 150% | Tool returns `invalid_input`; asks for a corrected value | Tool returns `invalid_input`; asks for a corrected value |

**Summary**

| | Gemini | Ollama (`llama3.1:8b`) |
|---|---|---|
| Single-tool questions (1, 3, 4, 6) | 4 / 4 | 4 / 4 |
| Follows "ask, don't call, when a value is missing" (2) | Yes | No (recovered through the error handling) |
| Several tool calls in one question (5) | Yes | No |
| Invented values or sources | None seen | None seen |

**Conclusion.** Gemini is the default provider for the demo. Ollama works for simple single-tool questions and for
offline use, but this small local model does not reliably use the tool-calling interface when a question needs
several tools. Adding prompt rules (one call at a time, never write calls as text, never send null) did not fix
it. A larger model or a different one with the "tools" tag might do better; we did not test others.

**About the recorded runs.** The Ollama logs for questions 1, 3, 4 and 6 were recorded before the last small
changes to the prompt and to the argument-error message; questions 2 and 5 were rerun after them. Those four
questions use code paths that the changes did not touch. All Gemini runs were recorded with the final code. The comparison runs used a small test loop (up to 5 iterations) built from these same four pieces and logged
with `log_iteration()`; that loop also logged the last, tool-free step as `final_answer`.

---

## 4. The tools (`agent/tools.py`)

### How the LLM knows which tool to call

The `@tool` decorator reads three things from each wrapper function and sends them to the model with every request:

1. the **name** – equal to the function name,
2. the **description** – the docstring (what the tool does, when to use it, valid ranges),
3. the **argument schema** – built from the type hints (`float`, `int`, `str`).

The model replies with a tool name and JSON arguments. The agent runs the tool and returns the result. Value ranges
are checked **inside the real tools**, so there is one place and one set of error messages. The schema also
converts harmless type differences (for example Ollama sending `"3"` for `top_k`).

### The three tools

| Tool | Arguments | Use it for | Returns |
|---|---|---|---|
| `predict_performance` | `study_hours_per_week: float` (0–60), `attendance_percent: float` (0–100), `previous_score: float` (0–100), `tutoring_sessions: int` (0–10 per month), `sleep_hours: float` (0–12), `motivation_level: str` ("Low" / "Medium" / "High") | "What score will I get?" and what-if questions. All six values are required. | `status: success` with `predicted_score` (an estimate, about 1.2 points off on average) |
| `search_study_resources` | `query: str` (not empty), `top_k: int = 3` | "How do I study…?" – semantic search over ten study guides | `status: success` with `results`, each with `text`, `source` (file name to cite) and `score` (0–1); an empty list means nothing relevant |
| `query_learning_graph` | `query_type: str`, `name: str` | Courses and topics. `query_type` is one of `prerequisites`, `topics_of_course`, `resources_for_topic`, `related_courses` | `status: success` with `results` (a list; empty means the entity exists but has no results) |

Every tool returns **JSON text**, and every result has `"status": "success"` or `"status": "error"`.

Example success:

```json
{"status": "success", "tool": "query_learning_graph", "query_type": "prerequisites",
 "name": "Calculus I", "results": ["Algebra", "Functions", "Trigonometry"]}
```

Example error:

```json
{"status": "error", "tool": "predict_performance", "error_type": "invalid_input",
 "message": "attendance_percent must be between 0 and 100"}
```

---

## 5. How errors are handled

A structured result with `status`, `error_type` and `message` lets the code and the LLM tell success from failure
and react correctly. Three layers protect the agent, so a bad input or a broken tool never crashes it:

| Layer | Where | What it catches | Result |
|---|---|---|---|
| 1. The real tools | `tools/*.py` | Invalid values, unknown query types, missing entities, database or model problems | An error result with a specific `error_type` (for example `invalid_input`, `invalid_query_type`, `not_found`, `connection_error`, `model_not_found`) |
| 2. `safe_tool_call()` | `agent/tools.py` | Any exception that still escapes a tool (a missing library, a bug, a non-dictionary return value). Real tools are imported inside the wrapper, so a failed import is caught too | `{"status": "error", "tool": "...", "error_type": "tool_crashed", "message": "..."}` |
| 3. `_make_bad_arguments_handler()` | `agent/tools.py` | The LLM sends the wrong type, forgets an argument or sends `null`; the schema check fails before the tool runs | `error_type: invalid_input`, naming the tool and the problem fields |

The system prompt tells the LLM how to react: for `invalid_input` or `invalid_query_type` it explains the valid range
and asks for a corrected value; for `not_found` it says the course or topic is not in the knowledge graph; for any
other error it says that part of the service is unavailable and does not invent a result.

Layer 3 was used in our Ollama run of question 2, where the model sent `null` values: the error result named the
missing fields and the model recovered by asking the student.

---

## 6. The system prompt (`agent/prompts.py`)

`SYSTEM_PROMPT` is the first message the LLM reads in every run. It is the main protection against invented values
and sources. It tells the model to:

- **choose the right tool**: prediction for score questions, search for "how to study", graph for courses and topics,
  and no tool for greetings or missing information;
- **call tools correctly**: one call at a time, through the tool-calling interface (never as text), never with null
  values;
- **ask, never guess**: all six prediction inputs are required; if one is missing, ask the student instead of calling
  the tool, and pass numbers as numbers ("85%" → 85);
- **handle what-if questions**: call the prediction tool once per scenario and compare the real results;
- **answer only from tool results** of the current conversation, report only returned numbers, and say that
  predictions are estimates;
- **name the source file** of every study passage it uses and never invent sources;
- **say "nothing relevant found"** for an empty result instead of filling the gap from its own knowledge;
- **react to tool errors** as described in section 5, and report what is unresolved if the iteration limit is reached.

The model is also told not to ask about past failed courses, because the ML model no longer uses that input.

---

## 7. Logging (`agent/logger.py`)

- `action` is the tool the LLM chose. The logger also accepts `"final_answer"` / `"ask_user"` for a step without a
  tool call (then `tool_input` and `tool_output` are `null`); `agent/graph.py` currently logs only the tool
  iterations.

- All iterations of one program run go into the same file. `start_new_run()` makes the next call start a new
  file (useful to get one file per test question).
- Tool output given as JSON text is stored as real JSON, not as an escaped string.
- The logger never raises: if the file cannot be written, it prints a warning and the agent continues.
- Log files from normal runs are git-ignored (`logs/*.jsonl`). Only the comparison logs in
  `logs/model_comparison/` are committed.

Console line:

```
[iteration 1] action=predict_performance | input={"previous_score": 70, ...} | output=success, predicted_score=67.8
```

File lines (formatted here for reading; in the file each record is one line):

```json
{"iteration": 1, "action": "predict_performance", "reasoning": null,
 "tool_input": {"previous_score": 70, "tutoring_sessions": 1, "study_hours_per_week": 20,
                "attendance_percent": 85, "sleep_hours": 7, "motivation_level": "Medium"},
 "tool_output": {"status": "success", "tool": "predict_performance", "predicted_score": 67.8,
                 "scale": "0-100", "inputs": {"study_hours_per_week": 20.0, "attendance_percent": 85.0,
                 "previous_score": 70.0, "tutoring_sessions": 1, "sleep_hours": 7.0,
                 "motivation_level": "Medium"}}}
{"iteration": 2, "action": "final_answer", "reasoning": "no tool call", "tool_input": null, "tool_output": null}
```

The log shows which action the LLM chose, what it sent to the tool and what the tool returned. This is the proof
that the agent decides its own actions.

---

## 8. How the agent uses these pieces (Member 4)

`agent/graph.py` builds the agent loop. `build_graph(llm, tools, system_prompt, log_iteration=None)` binds the
tools to the model itself, so pass the **plain** model from `get_llm()` (not `get_llm_with_tools()`, which would
bind the tools a second time):

```python
from agent.graph import build_graph
from agent.llm import get_llm
from agent.tools import TOOLS
from agent.prompts import SYSTEM_PROMPT
from agent.logger import log_iteration

graph = build_graph(get_llm(), TOOLS, SYSTEM_PROMPT, log_iteration)
```

Things to know when working on the loop:

- Tool results are JSON **strings**. `graph.py` (`_run_tool`) already turns them into dictionaries and sends them
  back to the model as a `ToolMessage` with the matching `tool_call_id`.
- The model's `content` can be a **list of parts** instead of a string (seen with Gemini). `run.py` handles this
  with its `_text()` helper.
- The 5-iteration limit is enforced by the graph (`MAX_ITERATIONS` in `agent/graph.py`), not by these files.
- `graph.py` does not call `start_new_run()`. Call it at the start of each question if each question should get
  its own log file.
- Some models (for example `llama3.1:8b`) sometimes write tool calls as plain text instead of making them. In that
  case `tool_calls` is empty and the text looks like JSON. This is a model limitation, see section 3.

---

## 9. Tests

```bash
pytest tests/ -v                                          # the whole project
pytest tests/test_error_handling.py tests/test_logger.py  # only this part
```

The live graph tests run only when the Neo4j settings are in `.env`, so the number of passed tests can differ
between machines. The test that rebuilds the shared database is skipped unless `NEO4J_ALLOW_REBUILD_TEST=1` is
set – leave it off.

| Test file | What it checks |
|---|---|
| `tests/test_error_handling.py` | The three tools are exported with the agreed names; attendance 150, an unknown query type and an empty search each return `status: error` with the right `error_type`; a wrong argument type and a missing argument return an error result instead of raising; a fake tool that raises, a tool that returns a non-dictionary and a missing library are all caught as `tool_crashed` |
| `tests/test_logger.py` | One console line and one JSON line per iteration; a second iteration appends to the same file; a file that cannot be written does not crash the agent |

**End-to-end check with a real LLM.** Once agent/run.py is connected to the real LLM, tools, prompt and logger (see section 8), ask these six questions with each provider and read the newest file in logs/ after each one:

1. All six values given → one `predict_performance` call.
2. Only study hours and attendance → no tool call, the agent asks for the missing values.
3. "How do I prepare for a math exam?" → `search_study_resources`, sources named.
4. "What do I need to learn before Calculus I?" → `query_learning_graph`.
5. What-if question plus study advice → two predictions and one search.
6. Attendance of 150% → tool error, the agent asks for a corrected value.

---

## 10. Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `ModuleNotFoundError: agent` | Run commands from the repo root with the virtual environment activated |
| `pip show` says a package is "not found" although it works | `pip` belongs to a different Python than the project's; activate `.venv` (the prompt starts with `(.venv)`) and use `python -m pip ...` |
| pip downloads time out | Slow connection; retry with `python -m pip install --default-timeout=120 --retries 10 -r <file>`, one requirements file at a time |
| `GOOGLE_API_KEY is missing` | Add the key to `.env`, or set `LLM_PROVIDER=ollama` |
| Gemini "model not found" | Set `GEMINI_MODEL` to a current model name from Google AI Studio |
| Gemini warning "temperature will be ignored" | Expected for `gemini-3.5-flash-lite`; harmless |
| Gemini rate-limit (429) errors | Free-tier limit; wait a minute or switch to Ollama |
| Ollama "model not found" | Run `ollama list`; set `OLLAMA_MODEL` to the exact name you pulled; make sure `LLM_PROVIDER` is `ollama` |
| Ollama very slow | Normal without a GPU; close heavy programs or use Gemini |
| Ollama answers with JSON text instead of calling tools | The model is too small or lacks reliable tool support; use Gemini or another model with the "tools" tag |
| `model_error` from `predict_performance` | scikit-learn version differs from the pinned 1.6.1; reinstall from `requirements_ml.txt` |
| `connection_error` from the graph tool | Wrong Aura URI or password, or the Aura instance is paused; check the Aura console |

---

## 11. Limitations

- A small local model can ignore the prompt rules (missing values, several tool calls). The error handling keeps the
  agent running, but the answer quality depends on the model.
- Some Gemini models ignore `temperature`, so runs are not fully reproducible.
- Prediction results are estimates from a trained model, not guarantees.
- The agent's answers are only as good as the data in the ML model, the ten study guides and the knowledge graph.