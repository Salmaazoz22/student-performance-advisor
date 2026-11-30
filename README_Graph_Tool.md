# Student Performance Advisor

> This file contains only the **Graph Tool** section (Member 3 – Rawan). When you merge, paste the
> section below into the team's main README.

## Graph Tool

The graph tool answers *relationship* questions with a Neo4j knowledge graph: what to learn before a
course, which topics a course covers, which resources teach a topic, and which courses are related.
The agent calls one function, `query_learning_graph(query_type, name)`. The LLM only picks a query
type and a name; it **never writes Cypher**.

### Graph schema

```mermaid
graph LR
    Course -- BELONGS_TO --> Subject
    Course -- COVERS --> Topic
    Course -- HAS_PREREQUISITE --> Course
    Topic -- REQUIRES --> Topic
    Resource -- TEACHES --> Topic
```

| Node | Properties | Unique key |
|------|-----------|------------|
| `Subject` | `name`, `description` | `name` |
| `Course` | `name`, `code`, `level`, `credits` | `name`, `code` |
| `Topic` | `name`, `level` (beginner / intermediate / advanced) | `name` |
| `Resource` | `title`, `type`, `url` | `title` |

| Relationship | Meaning |
|--------------|---------|
| `(Course)-[:BELONGS_TO]->(Subject)` | the course is part of the subject |
| `(Course)-[:COVERS]->(Topic)` | the course teaches the topic |
| `(Topic)-[:REQUIRES]->(Topic)` | you must know the second topic first |
| `(Course)-[:HAS_PREREQUISITE]->(Course)` | you must take the second course first |
| `(Resource)-[:TEACHES]->(Topic)` | the resource explains the topic |

Sample data: 5 subjects, 10 courses, 30 topics, 20 resources (28 `COVERS`, 39 `REQUIRES`,
10 `HAS_PREREQUISITE`, 44 `TEACHES` relationships). Foundation topics such as *Algebra*, *Functions* and
*Trigonometry* are not taught by any course in the graph; they are what *Calculus I* assumes.

### Data files (`data/graph/`)

| File | Content |
|------|---------|
| `topics.csv` | **Master name list shared with Member 2 (ChromaDB tagging).** Columns: `subject, course, topic, level`. Use these exact topic names as tags. |
| `subjects.csv`, `courses.csv` | subjects and courses |
| `topic_requires.csv`, `course_prerequisites.csv` | prerequisite relationships |
| `resources.csv` | learning resources (`topics` column: several topics separated by `;`) |

Resource links are sample data: open them once to confirm they still work before the demo.

### Installation (Windows)

1. Python 3.10+ and a Neo4j server (choose one):
   * **Docker (simplest):**
     `docker run --name neo4j-advisor -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/YourPassword123 neo4j:5`
   * **Neo4j Desktop:** create a local DBMS (version 5.x), set a password and start it.
   * **AuraDB Free:** create a free instance, download the credentials file, use the `neo4j+s://...` URI.
   The Neo4j Browser is at <http://localhost:7474> for the first two options.
2. Install the dependencies (from the repository root):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Environment configuration

```bat
copy .env.example .env
```

Then edit `.env`:

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=YourPassword123
```

`.env` is in `.gitignore`. **Never commit it.** `.env.example` contains placeholders only.

### Load / rebuild the graph

```bat
python neo4j/load_graph.py
```

The script checks the CSV files, creates the constraints, deletes the old `Course`, `Subject`, `Topic`
and `Resource` nodes, loads everything in **one transaction** (all-or-nothing) and prints the node and
relationship counts. Running it again gives the same graph (no duplicates). Other options:

```bat
python neo4j/load_graph.py --validate-only                          :: check the CSV files, no database
python neo4j/load_graph.py --no-reset                               :: MERGE only, delete nothing
python neo4j/load_graph.py --export-cypher neo4j/setup.cypher       :: regenerate setup.cypher
```

`neo4j/setup.cypher` (constraints + data) is generated from the same CSV files. To use it instead of
Python: `cypher-shell -u neo4j -p YourPassword123 -f neo4j/setup.cypher`, or paste it into Neo4j Browser.
**Do not edit it by hand**; edit the CSV files and regenerate (a test fails if the two are out of sync).

> Do not add an `__init__.py` to the `neo4j/` folder: it has the same name as the Python driver package.

### Using the tool

```bat
python -c "from tools.graph_tool import query_learning_graph; print(query_learning_graph('prerequisites', 'Calculus I'))"
python tools/graph_tool.py topics_of_course "Deep Learning"
```

```python
from tools.graph_tool import query_learning_graph
query_learning_graph("prerequisites", "Calculus I")
```

| `query_type` | `name` is | `results` |
|--------------|-----------|-----------|
| `prerequisites` | a course (name or code) or a topic | course: prerequisite courses (all levels), then foundation topics. topic: all required topics (all levels). Most basic first. |
| `topics_of_course` | a course | topics the course covers |
| `resources_for_topic` | a topic | `"Title (type) - url"` strings |
| `related_courses` | a course | courses in the same subject, or linked by a prerequisite (either direction) |

Matching is case-insensitive and ignores extra spaces. In successful results `name` is the spelling stored
in the graph (`"calculus i"` returns `"Calculus I"`).

**Example outputs**

```python
>>> query_learning_graph("prerequisites", "Calculus I")
{'status': 'success', 'tool': 'query_learning_graph', 'query_type': 'prerequisites',
 'name': 'Calculus I', 'results': ['Algebra', 'Functions', 'Trigonometry']}

>>> query_learning_graph("topics_of_course", "deep learning")
{'status': 'success', 'tool': 'query_learning_graph', 'query_type': 'topics_of_course',
 'name': 'Deep Learning', 'results': ['Backpropagation', 'Neural Networks']}

>>> query_learning_graph("resources_for_topic", "Gradient Descent")
{'status': 'success', 'tool': 'query_learning_graph', 'query_type': 'resources_for_topic',
 'name': 'Gradient Descent',
 'results': ['Stanford CS229 Machine Learning (course) - https://cs229.stanford.edu/']}

>>> query_learning_graph("related_courses", "Database Systems")
{'status': 'success', 'tool': 'query_learning_graph', 'query_type': 'related_courses',
 'name': 'Database Systems', 'results': ['Data Structures and Algorithms', 'Programming Fundamentals']}

>>> query_learning_graph("prerequisites", "Calculus 9")
{'status': 'error', 'tool': 'query_learning_graph', 'error_type': 'not_found',
 'message': "No course or topic named 'Calculus 9'"}
```

**Error types** (`status` is always `"success"` or `"error"`; the function never raises):

| `error_type` | When |
|--------------|------|
| `not_found` | the course/topic does not exist |
| `invalid_query_type` | `query_type` is not one of the four types |
| `invalid_input` | `name` is empty, not a string, or longer than 200 characters |
| `connection_error` | Neo4j is down, unreachable, the password is wrong, or `NEO4J_*` is not set |
| `database_error` | Neo4j rejected the query |
| `internal_error` | anything unexpected |

An entity that exists but has no results (e.g. prerequisites of *Algebra*) is a `success` with `"results": []`.

### Run the tests

```bat
pytest tests/ -v
```

* **Mock and data tests** run without Neo4j.
* **Live tests** (`test_live_*`) are skipped unless `NEO4J_*` is set and the graph is loaded. Load the graph,
  then run `pytest tests/ -v` again to run them too.
* The rebuild test deletes and reloads the graph, so it only runs with `set NEO4J_ALLOW_REBUILD_TEST=1`.
