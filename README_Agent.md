## Agent (Member 4 – Salma Azoz)

The agent is the loop that connects the LLM to the three tools. It is built with **LangGraph**: a small graph of steps
(nodes) joined by arrows (edges). For every question, the LLM decides what to do next — call a tool, ask the student
for missing information, or answer — and the graph runs at most **5 tool rounds** before it must answer.

### Files

| File | What it is |
|---|---|
| `agent/state.py` | `AgentState` — what the agent remembers while it works on one question |
| `agent/graph.py` | `build_graph()` — the nodes, the two conditional edges, the 5-iteration limit and the finalize step |
| `agent/run.py` | `run_agent()` — the one function the CLI calls; connects Gemini, the tools, the prompt and the logger |
| `agent/stubs.py` | A scripted fake LLM and three fake tools, used by the tests (no API key needed) |
| `tests/test_agent_flow.py` | 5 tests of the loop with the fake LLM |

The LLM setup, tool wrappers, system prompt and logger are Rowayda's (`agent/llm.py`, `agent/tools.py`,
`agent/prompts.py`, `agent/logger.py`, see `README_Tool_Integration.md`).

### How one question flows

```
START → llm ──(tool call?)──yes──► tools ──(iteration < 5?)──yes──► llm ...
          │                           │
          no                          no
          ▼                           ▼
         END                      finalize → END
```

1. **llm** — the LLM reads the system prompt and the whole conversation, then replies. Its reply either contains tool
   calls or is plain text (a final answer, or a question asking the student for missing values).
2. **Conditional edge 1 (`after_llm`)** — if the reply has tool calls, go to `tools`; otherwise the run ends.
3. **tools** — runs every tool the LLM asked for, adds each result to the conversation as a `ToolMessage`, records it in
   `tool_results`, calls `log_iteration()`, and adds 1 to `iteration`. An unknown tool name or a tool that crashes
   becomes an error result instead of stopping the agent.
4. **Conditional edge 2 (`after_tools`)** — if `iteration < 5`, go back to `llm`; otherwise go to `finalize`.
5. **finalize** — one last LLM call with an instruction to answer only from the tool results and say clearly what is
   still unresolved. If the LLM still asks for a tool here, the call is ignored.

### The state

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # the whole conversation; new messages are appended
    tool_results: list[dict]                             # one entry per tool call: iteration, action, tool_input, tool_output
    iteration: int                                       # tool rounds done so far (0 to 5)
```

**One iteration = one run of the `tools` node** (the LLM chose a tool and it ran). The final answer is not counted.
The limit is our own counter in the state, checked in `after_tools` (`MAX_ITERATIONS = 5` in `agent/graph.py`).

### Using it

```python
from agent.run import run_agent

r = run_agent("What do I need to learn before Calculus I?")
r["answer"]       # the agent's reply (text)
r["iterations"]   # how many tool rounds were used
r["log"]          # list of {iteration, action, tool_input, tool_output}
r["history"]      # pass it back next turn: run_agent(next_question, history=r["history"])
```

Each call to `run_agent()` writes one log file `logs/run_<date-time>.jsonl` (one JSON line per tool call).

**Setup:** install `requirements_agent.txt` plus the three tool requirement files, then copy `.env.example` to `.env` and
fill in the AuraDB login and `GOOGLE_API_KEY` (see `README_Tool_Integration.md`).

### Example runs (Gemini `gemini-3.5-flash-lite`)

| Question | What the agent did | Iterations |
|---|---|---|
| "What do I need to learn before Calculus I?" | Called `query_learning_graph` (prerequisites) → Algebra, Functions, Trigonometry | 1 |
| "Predict my final score." | Asked for the six missing values — no tool call | 0 |
| Same chat, the student then gives all six values | Called `predict_performance` → 67.8, said it is an estimate | 1 |
| Prerequisites, topics and related courses for three courses (9 lookups) | Ran 5 lookups, then answered and marked the rest "unresolved due to tool iteration limits" | 5 |
| The database dropped the connection | The tool returned `database_error`; the agent said the service was unavailable and invented nothing | 1 |

### Tests

```bash
pytest tests/test_agent_flow.py
```

The tests use the scripted fake LLM in `agent/stubs.py`, so they need no API key and no database. They check that:
an answer without tools ends with 0 iterations; one tool call then an answer gives 1 iteration; a model that keeps
asking for tools stops at 5 and the finalize step answers; a sixth tool call in finalize is ignored; an unknown tool
name returns an error instead of crashing.
