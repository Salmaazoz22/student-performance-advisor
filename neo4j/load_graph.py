"""Rebuild the learning graph in Neo4j from the CSV files in data/graph/.

Usage (run from the repository root):

    python neo4j/load_graph.py                       # wipe our nodes, then load everything
    python neo4j/load_graph.py --no-reset            # only MERGE (still no duplicates)
    python neo4j/load_graph.py --validate-only       # check the CSV files, no database needed
    python neo4j/load_graph.py --export-cypher neo4j/setup.cypher   # regenerate setup.cypher

Why there is no duplicate data
------------------------------
* Every node label has a UNIQUE constraint, so Neo4j itself refuses duplicates.
* Every node and relationship is written with MERGE ("create it only if it is not there yet"),
  so running the script twice gives exactly the same graph as running it once.
* By default the script first deletes the four labels it owns (Course, Subject, Topic,
  Resource), so the result is always an exact copy of the CSV files.

NOTE: do not add an __init__.py to this folder. The folder is called "neo4j", the same as the
Python driver package; without __init__.py Python still imports the real driver.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "graph"

# --------------------------------------------------------------------------------------
# Constraints (Neo4j 5 syntax). IF NOT EXISTS makes them safe to run again.
# --------------------------------------------------------------------------------------
CONSTRAINTS = [
    "CREATE CONSTRAINT subject_name IF NOT EXISTS FOR (s:Subject) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT course_name IF NOT EXISTS FOR (c:Course) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT course_code IF NOT EXISTS FOR (c:Course) REQUIRE c.code IS UNIQUE",
    "CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT resource_title IF NOT EXISTS FOR (r:Resource) REQUIRE r.title IS UNIQUE",
]

# Deletes only the labels this project owns, so other data in the database is untouched.
RESET_QUERY = (
    "MATCH (n) WHERE n:Course OR n:Subject OR n:Topic OR n:Resource DETACH DELETE n"
)

# --------------------------------------------------------------------------------------
# Load statements. Each one takes a list of rows ($rows) and MERGEs nodes / relationships.
# The same text is used (1) against the live database with $rows as a parameter and
# (2) to generate setup.cypher with the rows written inline.
# --------------------------------------------------------------------------------------
LOAD_STATEMENTS = [
    ("subjects",
     "UNWIND $rows AS row "
     "MERGE (s:Subject {name: row.name}) "
     "SET s.description = row.description"),
    ("courses + BELONGS_TO",
     "UNWIND $rows AS row "
     "MERGE (c:Course {name: row.name}) "
     "SET c.code = row.code, c.level = row.level, c.credits = row.credits "
     "WITH c, row "
     "MATCH (s:Subject {name: row.subject}) "
     "MERGE (c)-[:BELONGS_TO]->(s)"),
    ("topics",
     "UNWIND $rows AS row "
     "MERGE (t:Topic {name: row.name}) "
     "SET t.level = row.level"),
    ("COVERS",
     "UNWIND $rows AS row "
     "MATCH (c:Course {name: row.course}) "
     "MATCH (t:Topic {name: row.topic}) "
     "MERGE (c)-[:COVERS]->(t)"),
    ("REQUIRES",
     "UNWIND $rows AS row "
     "MATCH (t:Topic {name: row.topic}) "
     "MATCH (r:Topic {name: row.requires}) "
     "MERGE (t)-[:REQUIRES]->(r)"),
    ("HAS_PREREQUISITE",
     "UNWIND $rows AS row "
     "MATCH (c:Course {name: row.course}) "
     "MATCH (p:Course {name: row.prerequisite}) "
     "MERGE (c)-[:HAS_PREREQUISITE]->(p)"),
    ("resources",
     "UNWIND $rows AS row "
     "MERGE (r:Resource {title: row.title}) "
     "SET r.type = row.type, r.url = row.url"),
    ("TEACHES",
     "UNWIND $rows AS row "
     "MATCH (r:Resource {title: row.resource}) "
     "MATCH (t:Topic {name: row.topic}) "
     "MERGE (r)-[:TEACHES]->(t)"),
]

# Used to compare "what is in the database" with "what is in the CSV files".
COUNT_QUERIES = {
    "subjects": "MATCH (n:Subject) RETURN count(n) AS c",
    "courses": "MATCH (n:Course) RETURN count(n) AS c",
    "topics": "MATCH (n:Topic) RETURN count(n) AS c",
    "resources": "MATCH (n:Resource) RETURN count(n) AS c",
    "BELONGS_TO": "MATCH (:Course)-[r:BELONGS_TO]->(:Subject) RETURN count(r) AS c",
    "COVERS": "MATCH (:Course)-[r:COVERS]->(:Topic) RETURN count(r) AS c",
    "REQUIRES": "MATCH (:Topic)-[r:REQUIRES]->(:Topic) RETURN count(r) AS c",
    "HAS_PREREQUISITE": "MATCH (:Course)-[r:HAS_PREREQUISITE]->(:Course) RETURN count(r) AS c",
    "TEACHES": "MATCH (:Resource)-[r:TEACHES]->(:Topic) RETURN count(r) AS c",
}


class DataError(Exception):
    """The CSV files are inconsistent (unknown names, cycles, duplicates...)."""


# --------------------------------------------------------------------------------------
# Reading and validating the CSV files
# --------------------------------------------------------------------------------------
def _read_csv(name):
    path = DATA_DIR / name
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]
    except FileNotFoundError:
        raise DataError(f"Missing data file: {path}")


def load_graph_data():
    """Read every CSV file and return the rows grouped by statement name."""
    subjects = _read_csv("subjects.csv")
    courses = _read_csv("courses.csv")
    topic_rows = _read_csv("topics.csv")
    requires = _read_csv("topic_requires.csv")
    course_prereqs = _read_csv("course_prerequisites.csv")
    resource_rows = _read_csv("resources.csv")

    # topics.csv has one row per (course, topic) pair, so the same topic can appear twice
    # (e.g. "Linear Regression" is taught in two courses). Build the unique topic list here.
    topics, levels = [], {}
    for row in topic_rows:
        name = row["topic"]
        if name not in levels:
            levels[name] = row["level"]
            topics.append({"name": name, "level": row["level"]})
        elif levels[name] != row["level"]:
            raise DataError(f"Topic '{name}' has two different levels in topics.csv")

    for c in courses:
        c["credits"] = int(c["credits"])  # stored as a number in the graph

    resources, teaches = [], []
    for row in resource_rows:
        resources.append({"title": row["title"], "type": row["type"], "url": row["url"]})
        for topic in row["topics"].split(";"):
            if topic.strip():
                teaches.append({"resource": row["title"], "topic": topic.strip()})

    data = {
        "subjects": subjects,
        "courses + BELONGS_TO": courses,
        "topics": topics,
        "COVERS": [{"course": r["course"], "topic": r["topic"]} for r in topic_rows if r["course"]],
        "REQUIRES": requires,
        "HAS_PREREQUISITE": course_prereqs,
        "resources": resources,
        "TEACHES": teaches,
    }
    validate(data, topic_rows)
    return data


def _find_cycle(edges):
    """Return one node that is part of a cycle in the directed graph `edges`, else None."""
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
    state = {}  # node -> 1 (being visited) or 2 (finished)

    def visit(node):
        state[node] = 1
        for nxt in graph.get(node, []):
            if state.get(nxt) == 1:
                return nxt
            if nxt not in state:
                found = visit(nxt)
                if found:
                    return found
        state[node] = 2
        return None

    for start in list(graph):
        if start not in state:
            found = visit(start)
            if found:
                return found
    return None


def validate(data, topic_rows):
    """Raise DataError listing every problem found in the CSV data."""
    problems = []
    subjects = {r["name"] for r in data["subjects"]}
    courses = {r["name"]: r for r in data["courses + BELONGS_TO"]}
    topics = {r["name"] for r in data["topics"]}
    resources = [r["title"] for r in data["resources"]]

    # Names must be unique, and a course and a topic must never share a name, because the
    # tool looks entities up by name (a clash would make "prerequisites" ambiguous).
    if len(courses) != len(data["courses + BELONGS_TO"]):
        problems.append("duplicate course names in courses.csv")
    codes = [c["code"] for c in data["courses + BELONGS_TO"]]
    if len(set(codes)) != len(codes):
        problems.append("duplicate course codes in courses.csv")
    if len(set(resources)) != len(resources):
        problems.append("duplicate resource titles in resources.csv")
    clash = {n.lower() for n in courses} & {n.lower() for n in topics}
    if clash:
        problems.append(f"names used by both a course and a topic: {sorted(clash)}")

    for c in courses.values():
        if c["subject"] not in subjects:
            problems.append(f"course '{c['name']}' has unknown subject '{c['subject']}'")
    for r in topic_rows:
        if r["course"] and r["course"] not in courses:
            problems.append(f"topics.csv: unknown course '{r['course']}'")
        elif r["course"] and courses[r["course"]]["subject"] != r["subject"]:
            problems.append(f"topics.csv: subject mismatch for '{r['course']}' / '{r['topic']}'")
        elif not r["course"] and r["subject"] not in subjects:
            problems.append(f"topics.csv: unknown subject '{r['subject']}'")
    for r in data["REQUIRES"]:
        for key in ("topic", "requires"):
            if r[key] not in topics:
                problems.append(f"topic_requires.csv: unknown topic '{r[key]}'")
        if r["topic"] == r["requires"]:
            problems.append(f"topic_requires.csv: '{r['topic']}' requires itself")
    for r in data["HAS_PREREQUISITE"]:
        for key in ("course", "prerequisite"):
            if r[key] not in courses:
                problems.append(f"course_prerequisites.csv: unknown course '{r[key]}'")
        if r["course"] == r["prerequisite"]:
            problems.append(f"course_prerequisites.csv: '{r['course']}' requires itself")
    for r in data["TEACHES"]:
        if r["topic"] not in topics:
            problems.append(f"resources.csv: '{r['resource']}' teaches unknown topic '{r['topic']}'")

    # Prerequisites must form a DAG: a cycle would make "what comes first?" meaningless.
    node = _find_cycle([(r["topic"], r["requires"]) for r in data["REQUIRES"]])
    if node:
        problems.append(f"cycle in topic prerequisites involving '{node}'")
    node = _find_cycle([(r["course"], r["prerequisite"]) for r in data["HAS_PREREQUISITE"]])
    if node:
        problems.append(f"cycle in course prerequisites involving '{node}'")

    if problems:
        raise DataError("Invalid graph data:\n  - " + "\n  - ".join(problems))


# --------------------------------------------------------------------------------------
# Writing setup.cypher
# --------------------------------------------------------------------------------------
def _literal(value):
    """Turn a Python value into a Cypher literal (strings are escaped)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    text = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{text}'"


def build_setup_cypher(data):
    """Return the full text of neo4j/setup.cypher (constraints + data)."""
    lines = [
        "// setup.cypher - GENERATED by neo4j/load_graph.py --export-cypher. Do not edit by hand:",
        "// change the CSV files in data/graph/ and regenerate.",
        "// Run with:  cypher-shell -u neo4j -p <password> -f neo4j/setup.cypher",
        "// (or paste into Neo4j Browser). Safe to run more than once: it starts by deleting",
        "// the Course / Subject / Topic / Resource nodes and uses MERGE everywhere.",
        "",
        "// ---- 1. Constraints ----",
    ]
    lines += [stmt + ";" for stmt in CONSTRAINTS]
    lines += ["", "// ---- 2. Reset ----", RESET_QUERY + ";", "", "// ---- 3. Data ----"]
    for name, stmt in LOAD_STATEMENTS:
        lines.append(f"// {name}")
        lines.append(stmt.replace("$rows", _literal(data[name])) + ";")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Loading into Neo4j
# --------------------------------------------------------------------------------------
def get_driver():
    """Create a driver from environment variables (never from hard-coded credentials)."""
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    load_dotenv(ROOT / ".env")
    uri, user, password = (os.getenv(k) for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"))
    missing = [k for k, v in (("NEO4J_URI", uri), ("NEO4J_USER", user), ("NEO4J_PASSWORD", password)) if not v]
    if missing:
        raise RuntimeError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your values."
        )
    return GraphDatabase.driver(uri, auth=(user, password))


def load_into_neo4j(driver, data, reset=True):
    """Create constraints, then (optionally) reset and load all data in ONE transaction.

    One transaction means all-or-nothing: if any statement fails, nothing is changed.
    """
    with driver.session() as session:
        for stmt in CONSTRAINTS:  # schema changes cannot share a transaction with data writes
            session.run(stmt).consume()

        def work(tx):
            if reset:
                tx.run(RESET_QUERY).consume()
            for name, stmt in LOAD_STATEMENTS:
                tx.run(stmt, rows=data[name]).consume()

        session.execute_write(work)
        return {label: session.run(q).single()["c"] for label, q in COUNT_QUERIES.items()}


def expected_counts(data):
    """The counts we expect to find in the database after loading `data`."""
    return {
        "subjects": len(data["subjects"]),
        "courses": len(data["courses + BELONGS_TO"]),
        "topics": len(data["topics"]),
        "resources": len(data["resources"]),
        "BELONGS_TO": len(data["courses + BELONGS_TO"]),
        "COVERS": len(data["COVERS"]),
        "REQUIRES": len(data["REQUIRES"]),
        "HAS_PREREQUISITE": len(data["HAS_PREREQUISITE"]),
        "TEACHES": len(data["TEACHES"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild the Neo4j learning graph from CSV files.")
    parser.add_argument("--no-reset", action="store_true", help="do not delete existing nodes first")
    parser.add_argument("--validate-only", action="store_true", help="check the CSV files and stop")
    parser.add_argument("--export-cypher", metavar="PATH", help="write setup.cypher to PATH and stop")
    args = parser.parse_args(argv)

    try:
        data = load_graph_data()
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.validate_only:
        print("CSV data is valid:", expected_counts(data))
        return 0
    if args.export_cypher:
        Path(args.export_cypher).write_text(build_setup_cypher(data) + "\n", encoding="utf-8")
        print(f"Wrote {args.export_cypher}")
        return 0

    driver = None
    try:
        driver = get_driver()
        driver.verify_connectivity()
        counts = load_into_neo4j(driver, data, reset=not args.no_reset)
    except RuntimeError as e:  # missing environment variables
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # connection refused, wrong password, Cypher error...
        print(f"ERROR: could not load the graph ({type(e).__name__}): {e}", file=sys.stderr)
        return 1
    finally:
        if driver is not None:
            driver.close()

    expected = expected_counts(data)
    for label, n in counts.items():
        flag = "ok" if n == expected[label] else f"MISMATCH (expected {expected[label]})"
        print(f"  {label:<18}{n:>4}  {flag}")
    if counts != expected:
        print("ERROR: database counts differ from the CSV files.", file=sys.stderr)
        return 1
    print("Graph loaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
