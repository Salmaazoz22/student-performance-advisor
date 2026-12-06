"""Web server for the "Agent Mind" UI of the Student Performance Advisor.

Run it from the repository root:

    python app/web/server.py          # then open http://127.0.0.1:8000

What it serves:
    GET  /                 the page (app/web/static/index.html)
    GET  /static/...       the CSS and JavaScript files
    GET  /api/graph        the knowledge graph, built from the CSV files in data/graph/
    POST /api/chat         ask the agent a question (keeps a history per session)
    POST /api/reset        forget a session's history ("New chat")
    GET  /api/runs         the saved demo runs in logs/test_runs/
    GET  /api/runs/{name}  the log entries of one saved run
"""
import csv
import json
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# Let Python find the "agent" and "tools" packages when running: python app/web/server.py
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv()  # read GOOGLE_API_KEY, NEO4J_* from .env (before importing the agent, like the CLI)

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.run import run_agent
from tools.graph_tool import close_driver

# ---- Paths and settings ----
STATIC_DIR = Path(__file__).resolve().parent / "static"
GRAPH_DIR = ROOT / "data" / "graph"
RUNS_DIR = ROOT / "logs" / "test_runs"
SCENARIOS_FILE = ROOT / "tests" / "scenarios.md"
HOST = "127.0.0.1"
PORT = 8000
MAX_ERROR_LENGTH = 300  # keep error messages short enough to show in a chat bubble


# ======================================================================================
# Request bodies (Pydantic checks the JSON for us and answers 422 if a field is missing)
# ======================================================================================
class ChatRequest(BaseModel):
    session_id: str
    message: str


class ResetRequest(BaseModel):
    session_id: str


# ======================================================================================
# Chat history per session. It stays on the server: LangChain message objects are not
# JSON, and the browser does not need them. A lock because FastAPI runs our normal
# "def" endpoints in several threads at the same time.
# ======================================================================================
_histories = {}
_histories_lock = threading.Lock()


def get_history(session_id: str) -> list | None:
    """Return the saved history of a session (None for a new session)."""
    with _histories_lock:
        return _histories.get(session_id)


def save_history(session_id: str, history: list) -> None:
    """Remember the history so the next question of this session continues the chat."""
    with _histories_lock:
        _histories[session_id] = history


def clear_history(session_id: str) -> None:
    """Forget a session (used by "New chat")."""
    with _histories_lock:
        _histories.pop(session_id, None)


# ======================================================================================
# Knowledge graph from the CSV files. It follows neo4j/load_graph.py: same node names,
# same relationship types. We read the CSVs (not Neo4j) so the 3D view also works when
# the database is paused.
# ======================================================================================
def read_csv(file_name: str) -> list[dict]:
    """Read one CSV file from data/graph/ as a list of dicts with stripped values."""
    with open(GRAPH_DIR / file_name, newline="", encoding="utf-8") as f:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(f)]


def build_graph() -> dict:
    """Return {"nodes": [...], "links": [...]}. Each node's id is its name (title for resources)."""
    nodes, links = [], []

    for row in read_csv("subjects.csv"):
        nodes.append({"id": row["name"], "label": row["name"], "type": "subject",
                      "description": row["description"]})

    for row in read_csv("courses.csv"):
        nodes.append({"id": row["name"], "label": row["name"], "type": "course", "code": row["code"],
                      "level": row["level"], "credits": int(row["credits"]), "subject": row["subject"]})
        links.append({"source": row["name"], "target": row["subject"], "type": "BELONGS_TO"})

    # topics.csv has one row per (course, topic) pair, so a topic can appear twice.
    # The FIRST row decides where the topic is drawn ("course" and "subject" fields);
    # every row with a course still adds a COVERS link.
    seen_topics = set()
    for row in read_csv("topics.csv"):
        if row["topic"] not in seen_topics:
            seen_topics.add(row["topic"])
            nodes.append({"id": row["topic"], "label": row["topic"], "type": "topic",
                          "level": row["level"], "subject": row["subject"], "course": row["course"]})
        if row["course"]:
            links.append({"source": row["course"], "target": row["topic"], "type": "COVERS"})

    for row in read_csv("topic_requires.csv"):
        links.append({"source": row["topic"], "target": row["requires"], "type": "REQUIRES"})

    for row in read_csv("course_prerequisites.csv"):
        links.append({"source": row["course"], "target": row["prerequisite"], "type": "HAS_PREREQUISITE"})

    for row in read_csv("resources.csv"):
        topics = [topic.strip() for topic in row["topics"].split(";") if topic.strip()]
        nodes.append({"id": row["title"], "label": row["title"], "type": "resource",
                      "resource_type": row["type"], "url": row["url"], "topics": topics})
        for topic in topics:
            links.append({"source": row["title"], "target": topic, "type": "TEACHES"})

    return {"nodes": nodes, "links": links}


_graph_cache = None


def get_graph() -> dict:
    """Build the graph the first time it is asked for, then reuse it (the CSVs do not change)."""
    global _graph_cache
    if _graph_cache is None:
        _graph_cache = build_graph()
    return _graph_cache


# ======================================================================================
# Saved demo runs (logs/test_runs/scenario_<n>_<words>.jsonl)
# ======================================================================================
RUN_FILE_PATTERN = re.compile(r"^scenario_(\d+)_(.+)\.jsonl$")
# A row of the first table in tests/scenarios.md:  | 3 | "What do I need ...?" | ...
SCENARIO_ROW_PATTERN = re.compile(r"^\|\s*(\d+)\s*\|\s*(.+?)\s*\|")


def remove_outer_quotes(text: str) -> str:
    """'"What ...?"' -> 'What ...?'. Cells like: Scenario 1's details + "..." are kept as they are."""
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    return text


def read_scenario_questions() -> dict[int, str]:
    """Return {scenario number: question} from the first table of tests/scenarios.md."""
    questions = {}
    try:
        lines = SCENARIOS_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return questions  # no file: the runs are still listed, just without questions
    for line in lines:
        match = SCENARIO_ROW_PATTERN.match(line)
        if not match:
            continue
        number = int(match.group(1))
        # The second table ("Results") repeats the numbers, so keep only the first match.
        if number not in questions:
            questions[number] = remove_outer_quotes(match.group(2))
    return questions


def list_runs() -> list[dict]:
    """Describe every saved run: file name, scenario number, title and question."""
    questions = read_scenario_questions()
    runs = []
    for path in RUNS_DIR.glob("*.jsonl"):
        match = RUN_FILE_PATTERN.match(path.name)
        if not match:
            continue
        number = int(match.group(1))
        words = match.group(2).replace("_", " ")
        runs.append({
            "name": path.name,
            "scenario": number,
            "title": f"Scenario {number}: {words.capitalize()}",
            "question": questions.get(number, ""),
        })
    runs.sort(key=lambda run: run["scenario"])
    return runs


def read_run(name: str) -> list[dict]:
    """Return the entries of one saved run, one dict per non-empty line."""
    entries = []
    with open(RUNS_DIR / name, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries


# ======================================================================================
# The app
# ======================================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code before "yield" runs at start-up, code after it at shutdown."""
    yield
    close_driver()  # always close the Neo4j connection when the server stops


app = FastAPI(title="Student Performance Advisor - Agent Mind", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    """The single HTML page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/graph")
def graph():
    return get_graph()


# A normal "def" (not "async def"): run_agent blocks for several seconds, and FastAPI runs
# normal functions in a thread, so other requests are still answered meanwhile.
@app.post("/api/chat")
def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="The message is empty.")

    try:
        result = run_agent(message, get_history(request.session_id))
    except Exception as error:  # e.g. bad API key, no internet, AuraDB paused
        text = f"{type(error).__name__}: {error}"
        raise HTTPException(status_code=500, detail=text[:MAX_ERROR_LENGTH])

    save_history(request.session_id, result["history"])
    return {
        "answer": result["answer"],
        "iterations": result["iterations"],
        "log": jsonable_encoder(result["log"]),  # make sure every value can become JSON
    }


@app.post("/api/reset")
def reset(request: ResetRequest):
    clear_history(request.session_id)
    return {"status": "ok"}


@app.get("/api/runs")
def runs():
    return list_runs()


@app.get("/api/runs/{name}")
def run_entries(name: str):
    # Only names from our own list are accepted, so "../../.env" can never be opened.
    known_names = {run["name"] for run in list_runs()}
    if name not in known_names:
        raise HTTPException(status_code=404, detail="Unknown saved run.")
    return read_run(name)


if __name__ == "__main__":
    print(f"Agent Mind is running at http://{HOST}:{PORT}  (press Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=PORT)
