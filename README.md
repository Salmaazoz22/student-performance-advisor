# Student Performance Advisor

An intelligent academic assistant built with **LangGraph**. An LLM reads the
student's request, chooses which tools to call, reads their results, and writes
a final answer based only on those results.

It uses three tools:

| Tool | What it does | Tech |
|------|--------------|------|
| ML regression | Predicts a final exam score from 6 study habits | scikit-learn |
| Vector search | Finds study tips from a small library of guides | ChromaDB |
| Learning graph | Prerequisites, topics and related courses | Neo4j (AuraDB) |

## Architecture

```
START -> llm
llm   --(tool call?)--> yes: tools | no: END
tools --(iteration < 5?)--> yes: llm | no: finalize
finalize -> END
```

- **llm**: the model decides to answer or to call a tool.
- **tools**: runs the chosen tool and stores the result.
- **finalize**: after 5 iterations, answers from the results so far and lists what is unresolved.

The diagram is in `docs/architecture.png`. More details: `README_Agent.md`.

## Setup

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/Salmaazoz22/student-performance-advisor.git
cd student-performance-advisor

py -3.12 -m venv .venv            # macOS/Linux: python3 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Then open `.env` and fill in:

- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` (AuraDB login, ask the team)
- `GOOGLE_API_KEY` (free key from https://aistudio.google.com)

Never commit `.env`. Only `.env.example` belongs in Git.

Check the installation:

```bash
pytest
```

Expected: all tests pass (118 passed, 1 skipped on our machines). The vector
tests download the embedding model the first time, so they need internet.

## How to run

```bash
python app/cli.py
```

Type a question and press Enter. After each answer the CLI prints the number of
iterations and one line per tool call. Type `exit` to quit. The CLI keeps the
chat history, so follow-up questions work.

Every question writes one log file `logs/run_<date-time>.jsonl`. These files are
ignored by Git, except the saved test runs in `logs/test_runs/`.

## Web UI

A web interface with a chat and a live 3D view of the agent "thinking" (which tool
it calls in each iteration and which courses/topics it looks at):

```bash
python app/web/server.py      # then open http://127.0.0.1:8000
```

"Replay saved run" replays the saved scenarios without any API key. Full guide:
[README_UI.md](README_UI.md).

## Tests

- **Unit tests** (`pytest`): each tool and the agent loop, one piece at a time.
- **End-to-end scenarios**: 8 questions run through the whole agent. They are
  described in `tests/scenarios.md`, and one saved log per scenario is in
  `logs/test_runs/`.

## Example conversations

### 1. One tool (scenario 3)

```
You: What do I need to learn before Calculus I?
[iteration 1] action=query_learning_graph | input={"query_type": "prerequisites", "name": "Calculus I"} | output=success, 3 result(s)

Advisor: Based on the learning graph, before taking Calculus I, you need to learn:
- Algebra
- Functions
- Trigonometry

Iterations: 1
```

### 2. Several tools (scenario 4)

```
You: I study 20 hours a week, attend 85% of classes, scored 70 last time, have 1 tutoring session a month, sleep 7 hours and my motivation is medium. What score should I expect, and what should I study before Linear Algebra, and how?
[iteration 1] action=predict_performance | input={"attendance_percent": 85, "sleep_hours": 7, "study_hours_per_week": 20, "previous_score": 70, "motivation_... | output=success, predicted_score=67.8
[iteration 2] action=query_learning_graph | input={"name": "Linear Algebra", "query_type": "prerequisites"} | output=success, 2 result(s)
[iteration 3] action=search_study_resources | input={"query": "how to study effectively preparation techniques", "top_k": 3} | output=success, 3 result(s)

Advisor: Based on your current study habits (studying 20 hours a week, 85% attendance, a previous score of 70, 1 tutoring session a month, 7 hours of sleep, and medium motivation), the prediction model estimates your final exam score to be **67.8** (please note that this is an estimate and not a guarantee).

Regarding **Linear Algebra**, the learning graph indicates that you should study the following prerequisites first:
- Calculus I
- Algebra

To help with your study approach, here are some recommended techniques from the study guides:
- **Exam Preparation Strategies** (`02_exam_preparation_strategies.md`): Start preparing early by listing all exam topics and practicing before test day. Keep a topic and mistake log to track why you missed practice questions, and solve practice problems under time limits without your notes.
- **Managing Test Anxiety and Staying Focused** (`08_test_anxiety_and_focus.md`): Build a simple plan for exams, answer easier questions first to build confidence, and take a few slow breaths if you feel stuck or anxious.
- **Study Groups and the Feynman Technique** (`09_group_study_and_peer_teaching.md`): Explain concepts out loud in plain language as if teaching a beginner to quickly see what you truly understand, and keep group sessions goal-oriented by quizzing each other.

Iterations: 3
  [1] predict_performance -> success
  [2] query_learning_graph -> success
  [3] search_study_resources -> success
```

The agent chose the three tools and their order itself. See
`logs/test_runs/scenario_4_all_tools.jsonl`.

## Project structure

| Path | What it is |
|------|------------|
| `agent/` | LangGraph agent, LLM setup, prompt, logger |
| `app/cli.py` | Command-line chat |
| `app/web/` | Web UI: FastAPI server + 3D view (see `README_UI.md`) |
| `tools/` | The three tools |
| `tests/` | Unit tests and `scenarios.md` |
| `logs/test_runs/` | One saved log per scenario |
| `docs/architecture.png` | Architecture diagram |

## Documentation of each part

- [README_ML_Tool.md](README_ML_Tool.md)
- [VECTOR_TOOL_README.md](VECTOR_TOOL_README.md)
- [README_Graph_Tool.md](README_Graph_Tool.md)
- [README_Agent.md](README_Agent.md)
- [README_Tool_Integration.md](README_Tool_Integration.md)

## Team

| Member | Role |
|--------|------|
| Saeid | ML Engineer, regression tool |
| Zeiad | Vector database engineer, ChromaDB tool |
| Rawan | Graph database engineer, Neo4j tool |
| Salma Azoz | Agent architect, LangGraph workflow |
| Rowayda | Tool integration and reliability |
| Salma Ashraf | Interface, testing and documentation |