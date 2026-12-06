# Agent Mind: the 3D web UI

## 1. What the UI shows and why

The command line only shows the final answer and a short list of tool calls. The web UI
shows **how the agent got there**. On the left you chat with the advisor. On the right, a
3D view shows the agent as a glowing core in the middle, its three tools as "satellites"
around it, and the whole knowledge graph (subjects, courses, topics, resources) around that.
After every answer the UI **replays** the agent's log step by step: which tool it called in
each iteration, which courses and topics it looked at, what the vector search found and what
score the model predicted. This makes the LangGraph loop (LLM → tool → LLM → ... → answer,
at most 5 iterations) visible and easy to explain.

```
 Browser (index.html + JS)            FastAPI (app/web/server.py)        Agent
 ┌───────────────────────┐  POST /api/chat   ┌──────────────────┐  run_agent()  ┌──────────────┐
 │ chat.js  ─────────────┼──────────────────►│ /api/chat        ├──────────────►│ LangGraph    │
 │                       │◄──────────────────┤ (history kept    │◄──────────────┤ loop         │
 │ replay.js ─► scene.js │ answer, iterations│  per session)    │ answer + log  │  ├ ML model  │
 │ (Three.js 3D view)    │ + log             │                  │               │  ├ ChromaDB  │
 │                       │  GET /api/graph   │ reads CSVs in    │               │  └ Neo4j     │
 │                       │◄──────────────────┤ data/graph/      │               └──────────────┘
 │                       │  GET /api/runs    │ reads logs/      │
 │                       │◄──────────────────┤ test_runs/       │
 └───────────────────────┘                   └──────────────────┘
```

## 2. How to run it (Windows PowerShell)

From the repository folder:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app/web/server.py
```

Then open **http://127.0.0.1:8000** in your browser. Stop the server with `Ctrl+C`.

- Chatting with the agent needs the same `.env` as the CLI (API key, Neo4j settings) and internet.
- **"Replay saved run"** (top bar) needs **no API key and no database**: it replays the 8 saved
  scenarios from `logs/test_runs/`. Use it as a backup during the presentation.
- **The page works fully offline**: Three.js, marked and DOMPurify are served from
  `app/web/static/vendor/`, and the fonts fall back to system fonts. Only the live chat needs
  internet (Gemini and AuraDB).
- Tests: `python -m pytest -q` (the web tests are in `tests/test_web_server.py`; they replace
  `run_agent` with a fake, so they need no key either).

## 3. File by file

### `app/web/server.py` (Python, FastAPI)
The web server. It never sends keys to the browser; it reads `.env` with `load_dotenv()`
like the CLI.

| Function / route | What it does |
|---|---|
| `GET /` → `index()` | Sends `static/index.html`. `/static/...` serves the CSS and JS files. |
| `build_graph()` / `get_graph()` | Reads the CSV files in `data/graph/` and builds `{"nodes", "links"}` exactly like `neo4j/load_graph.py` builds the Neo4j graph (same names, same relationship types). Built once, then cached. Read from CSV, not from Neo4j, so the 3D view works even if AuraDB is paused. |
| `GET /api/graph` | Returns the graph (65 nodes). |
| `POST /api/chat` → `chat()` | Checks the message is not empty (else 400), calls `run_agent(message, history)`, saves the new history for that `session_id`, returns `answer`, `iterations` and `log`. Any error from the agent becomes HTTP 500 with a short `detail`. It is a normal `def`, so FastAPI runs it in a thread and the server stays responsive. |
| `get_history`, `save_history`, `clear_history` | The in-memory dict `session_id → history` (LangChain message objects stay on the server). Protected by a lock because requests can run in parallel threads. |
| `POST /api/reset` | Forgets one session's history ("New chat"). |
| `list_runs()`, `read_scenario_questions()` | Lists `logs/test_runs/scenario_<n>_<words>.jsonl` with a title, and takes each question from the first table of `tests/scenarios.md`. |
| `GET /api/runs/{name}` | Returns one saved run, but only if `name` is in our own list (blocks path traversal such as `../../.env`). |
| `lifespan()` | Runs `close_driver()` when the server stops, so the Neo4j connection is closed. |

### `app/web/static/index.html`
The page layout: top bar, chat panel, the `#scene` div where the 3D canvas goes, the HUD
(iteration tracker, status line, speed selector), the step panel (`#step-panel`: the current
step during a replay, then the "Results" summary), the legend and the info card. The **import map** tells the
browser that `import ... from 'three'` means a pinned local file in `static/vendor/`
(Three.js 0.187.0, marked 18.4.0, DOMPurify 3.5.1), so there is no npm, no build step and no CDN.

### `app/web/static/style.css`
The dark "observatory" theme. Colours are CSS variables (one per node type, one per tool),
the same values as `COLORS`/`TOOLS` in `scene.js`. Under 900 px wide, the chat moves under
the scene. `prefers-reduced-motion` turns CSS animations off.

### `app/web/static/main.js`
Wires everything together: calls `initScene`, loads `/api/graph` and `/api/runs`, connects the
chat to the replay (`onThinking`, `onError`, `replay`), handles "New chat", "Replay saved run",
and builds the **info card** when a node is clicked (`showInfoCard`, with an "Ask about this"
button that only fills the input).

### `app/web/static/scene.js` (all the Three.js code)
| Function | What it does |
|---|---|
| `initScene()` | Creates the renderer, label renderer, scene, camera, lights, bloom, OrbitControls, stars, core, satellites; starts the animation loop. Returns `false` if WebGL is missing. |
| `addStars()`, `addCore()`, `addSatellites()` | Build the background, the agent core and the three tool shapes. |
| `computeLayout()`, `placeChildren()` | The deterministic layout formula (section 5). |
| `loadGraph()` | One sphere per node, one `LineSegments` per link type, one label per node. |
| `updateNodeStyles()` | Sets glow / size / transparency / label of every node from the hover and replay state. |
| `listenToPointer()` | Raycaster: hover highlights a node and its neighbours; click opens the info card. |
| `tween()`, `runTweens()` | A tiny animation helper: `await tween(ms, t => ...)`. |
| `fireTool()` | A pulse travels on a curved beam from the core to a tool; the tool swells, glows and sends out a fading "shock-wave" sphere (all red on error). |
| `showGraphQuery()` | Lights the asked node, beams to each result, flies the camera to them. The lit nodes keep glowing until the next question. |
| `showSearchCards()`, `showScore()` | Large `file · score` cards; a big counting score inside a 0–100 ring gauge. Both are HTML (`CSS2DObject`) next to the tool and stay as long as `replay.js` says. |
| `showNearTool()` | Shared helper for the two above: shows, then fades and removes, an HTML element beside a tool. |
| `returnCamera()` | Eases the camera back home. Called before **every** step so the core and tools are always in view when a beam fires. |
| `setPlaybackSpeed()`, `setActiveTool()` | The HUD speed (0.5x/1x/2x) for animations; makes the label of the tool in use bigger. |
| `clearEffects()`, `setThinking()` | Removes beams, cards and highlights; fast pulse while waiting. |
| `animate()` | Runs every frame: tweens, core pulse, satellite orbits, puts each tool label on the side away from the core, controls, render, then puts the cards/gauge back on top of all labels. |

### `app/web/static/replay.js`
Turns a `log` into a timed show.
- `playLog()` plays the tool calls **one after the other**. Each one stays on screen at least
  `STEP_HOLD_MS` = 3 seconds at 1x (6 s at 0.5x, 1.5 s at 2x). For each call it lights the
  iteration slot, writes the status line (`Iteration 1 · query_learning_graph(prerequisites,
  "Calculus I") → 3 results`), fills the **step card** and runs `playStep()`.
- `playStep()`: camera home, beam to the tool, then the tool's effect (graph / cards / score).
- `showStepCard()`: the HTML card in the HUD with the iteration, tool name, short input and
  key result (`67.8 / 100`, the sources with scores, the graph results, or the error in red).
  It is HTML, not 3D, so the camera can never hide it.
- `showSummary()`: when the replay ends, the card becomes a **Results** list (one line per tool
  call). It stays, and the lit graph nodes keep glowing, until the next question.
- `clearReplay()`: stops a running replay and clears scene + HUD + panel (new question, "New chat").
- The **speed selector** (`#speed`) changes both the hold time and the animation speed.
- `describeStep()` makes the one-line text that is also used in the chat's "Agent trace".
If a new replay starts, the old one stops at its next step.

### `app/web/static/chat.js`
The chat panel: `send()` posts to `/api/chat`, the core "thinks" while waiting, then the replay
runs, then `addAnswer()` types the answer and renders it as markdown (`marked`), cleaned by
`DOMPurify`. Under each answer: a **Replay** button and the collapsible **Agent trace**.
`newChat()` makes a new `session_id` and calls `/api/reset`. Errors show as a red bubble with a
hint about `.env` / internet / AuraDB.

### `tests/test_web_server.py`
Tests every route with FastAPI's `TestClient`. `run_agent` is replaced with a fake using
`monkeypatch`, so no API key, internet or Neo4j is needed.

## 4. Three.js basics, as used here

- **Scene**: the "world" that holds every 3D object (`scene.add(object)`).
- **Camera**: where we look from. We use a `PerspectiveCamera` (far things look smaller).
- **Renderer**: `WebGLRenderer` draws the scene, seen by the camera, into a `<canvas>` using the GPU.
- **Mesh = geometry + material**: the geometry is the shape (`SphereGeometry`,
  `IcosahedronGeometry`, ...), the material is how its surface looks (colour, glow =
  `emissive`). Every node, the core and the satellites are meshes. Links are `Line`s.
- **Lights**: an `AmbientLight` (soft light everywhere) and a `DirectionalLight` (like the sun)
  so the shapes have some shading.
- **Animation loop**: `renderer.setAnimationLoop(animate)` calls `animate()` before every
  screen refresh (it uses `requestAnimationFrame` inside, about 60 times per second). Each call
  moves things a little and draws a new picture, which looks like smooth motion.
- **Raycaster (mouse picking)**: we turn the mouse position into a ray going from the camera
  into the scene and ask which sphere it hits first. That is how hover and click work.
- **CSS2D labels**: `CSS2DRenderer` puts normal HTML elements (`CSS2DObject`) on top of the
  canvas at the screen position of a 3D object, so text is sharp and easy to style with CSS.
- **Bloom post-processing**: `EffectComposer` draws the scene into an image first
  (`RenderPass`), then `UnrealBloomPass` blurs the bright parts and adds them back, which gives
  the glow; `OutputPass` writes the final colours to the screen.
- **OrbitControls**: drag to rotate, scroll to zoom, right-drag to pan. `autoRotate` turns the
  view slowly while nobody is dragging.
- **Projecting to the screen**: `vector.project(camera)` turns a 3D position into screen
  coordinates (-1..+1). We use it to put each tool's label above the tool when the tool is higher
  on the screen than the core, and below it otherwise, so labels never cover the core.
- **Label order**: `CSS2DRenderer` sets every label's `z-index` by distance on each frame, so
  right after rendering we set a very high `z-index` on the replay cards and gauge to keep them
  on top.

## 5. The graph layout formula

No random numbers and no physics: the same data always gives the same picture. Every node gets
a polar position (distance from the core, angle around it, height):

| Node | Distance | Angle | Height |
|---|---|---|---|
| subject *i* of 5 | 60 | *i* × 72° (an even ring) | 0 |
| course *j* of *k* (same subject) | 92 | subject angle + centered(*j*, *k*) × 0.38 rad | 0 |
| topic *m* of *n* (same parent) | parent + 22 | parent angle | centered(*m*, *n*) × 9 |
| resource *q* of *c* (same first topic) | topic + 16 | topic angle + centered(*q*, *c*) × 0.07 rad | topic height |

- `centered(i, count) = i − (count − 1) / 2` spreads siblings around 0: three siblings get −1, 0, 1.
  So siblings sit side by side and never on top of each other.
- A topic's parent is its first course in `topics.csv`, or its subject when it has no course
  (Algebra, Functions, Trigonometry). A resource sits next to the first topic it teaches.
- Then `x = distance × cos(angle)`, `z = distance × sin(angle)`, `y = height`.

The result: subjects on an inner ring, their courses on an outer ring, each course with a
small vertical column of topics behind it, and resources just outside their topics.

The three tools orbit the core on a small circle (radius 17), well inside the ring of subjects
(radius 60), so the tool labels and the subject labels do not overlap. The core has no 3D label
(the legend says "LLM agent (the core)"), and a tool's label shows only its kind (ML, Vector DB,
Graph DB) except while that tool is being used.

## 6. The life of one question

1. You type "What do I need to learn before Calculus I?" and press **Enter**.
2. `chat.js` shows your bubble, disables **Send**, and the core starts pulsing fast ("Thinking…").
3. It sends `POST /api/chat {session_id, message}`.
4. `server.py` gets this session's history and calls `run_agent(message, history)` in a thread.
5. The LangGraph loop runs: the LLM decides to call `query_learning_graph(prerequisites,
   "Calculus I")`, the tool asks Neo4j, the LLM reads the result and writes the answer.
6. The server saves the new history and returns `{answer, iterations: 1, log: [...]}`.
7. The core calms down and the old results / glow are cleared. `replay.js` plays the log:
   slot **1** lights up, the status line and the **step card** show the call and its result
   (Algebra, Functions, Trigonometry), a pulse flies from the core to the Graph DB satellite,
   which flashes, the *Calculus I* node lights up, beams run to the three topics, and the camera
   flies to them. The step stays at least 3 seconds (at 1x).
8. The camera eases back, the step card becomes the **Results** summary, the status line says
   "Answer ready", and the answer is typed into the chat with a **Replay** button and the
   **Agent trace** under it. The summary and the glowing nodes stay until the next question.

## 7. Questions you may be asked in the discussion

1. **Why does the replay happen after the answer, not live?**
   `run_agent` returns only at the end, with the full log. Replaying that log is simple and
   shows exactly what happened. Live streaming would need a more complex server (websockets or
   server-sent events).
2. **Where is the chat history stored?** In a Python dict on the server, one entry per
   `session_id`. It holds LangChain message objects, which are not JSON, and the browser does
   not need them. Restarting the server forgets all chats.
3. **Why is `/api/chat` a normal `def` and not `async def`?** `run_agent` blocks for several
   seconds. FastAPI runs normal functions in a thread pool, so other requests (like
   `/api/graph`) are still answered while the agent works.
4. **Why is the graph built from the CSV files and not from Neo4j?** It is the same data
   (`load_graph.py` loads these CSVs into Neo4j), and this way the 3D view still works when
   AuraDB is paused or there is no internet.
5. **How do you prevent path traversal in `/api/runs/{name}`?** We only accept a name that is
   in the list we built ourselves from `logs/test_runs/`. Anything else is a 404.
6. **How is the API key protected?** It stays in `.env` on the server. The browser only talks
   to our own API, which never returns it. The answer text is cleaned with DOMPurify before it is
   shown, and node names are inserted with `textContent`, so no HTML from data can run.
7. **How does the UI know which 3D node to light up?** The graph tool returns the exact
   database `name` and a list of `results`. Nodes use the same names as ids, so we match them
   ignoring case. Resource results look like `"Title (type) - url"`, so we match the node whose
   title the text starts with.
8. **What is bloom?** A post-processing effect: after the scene is drawn, the bright pixels are
   blurred and added back, so bright objects seem to glow.
9. **What happens if the API key is wrong or AuraDB is paused?** `run_agent` raises, the server
   answers HTTP 500 with a short message, the chat shows a red bubble with a hint, and the server
   keeps running. "Replay saved run" still works.
10. **Why is there a step card in HTML if the 3D scene already shows the step?** The camera
    moves during a replay, so a 3D effect can be off-screen or small. The HTML card always shows
    the step's input and result in the same place, at a readable size; the speed selector gives
    the audience time to read it.
11. **What does the iteration tracker show, and why 5 slots?** One slot per run of the tools
    node. `MAX_ITERATIONS = 5` in `agent/graph.py`; when the 5th is reached the agent must give
    its final answer, so the UI shows "limit reached → final answer" (try saved scenario 8).
