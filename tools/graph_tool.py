"""Neo4j graph tool for the Student Performance Advisor agent.

The agent (LangGraph) calls ONE function:

    query_learning_graph(query_type: str, name: str) -> dict

The LLM only chooses a query type and a name. It never writes Cypher: every query below is a
fixed string and the name is always passed as a PARAMETER ($name), never pasted into the text.

Contract (agreed with the team, do not change without approval):
  * always returns a dict with "status": "success" or "status": "error"
  * never raises an exception
  * only returns data that really came from the database
"""

import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from neo4j import READ_ACCESS, GraphDatabase
from neo4j.exceptions import AuthError, ConfigurationError, DriverError, Neo4jError, ServiceUnavailable

TOOL_NAME = "query_learning_graph"
MAX_NAME_LENGTH = 200
MAX_RETRY_SECONDS = 10  # how long the driver keeps retrying a read after a temporary error
MAX_DEPTH = 10  # longest prerequisite chain we follow; [:REQUIRES*1..10] also guards against cycles

# Read the NEO4J_* settings from a .env file in the repository root (real environment variables
# win). The .env file is NOT committed; .env.example shows the format.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================================
# Fixed Cypher queries. The only variable part is the $name parameter.
# ======================================================================================

# --- Entity lookup: case-insensitive, returns the exact name stored in the database --------
FIND_COURSE = (
    "MATCH (c:Course) "
    "WHERE toLower(c.name) = toLower($name) OR toLower(c.code) = toLower($name) "
    "RETURN c.name AS name LIMIT 1"
)
FIND_TOPIC = (
    "MATCH (t:Topic) WHERE toLower(t.name) = toLower($name) "
    "RETURN t.name AS name LIMIT 1"
)

# --- prerequisites of a COURSE, part 1: prerequisite courses (multi-level) -----------------
# [:HAS_PREREQUISITE*1..10] follows the relationship 1 to 10 times, so it finds direct AND
# indirect prerequisites. A course can be reached by several paths, so we keep the longest
# path length per course and list the deepest (most basic) courses first = "learn this first".
COURSE_PREREQ_COURSES = (
    "MATCH (c:Course {name: $name}) "
    f"MATCH path = (c)-[:HAS_PREREQUISITE*1..{MAX_DEPTH}]->(p:Course) "
    "WITH p, max(length(path)) AS depth "
    "RETURN p.name AS name ORDER BY depth DESC, name"
)

# --- prerequisites of a COURSE, part 2: foundation topics ------------------------------------
# Start from the topics the course covers and follow REQUIRES. Keep a topic only if neither the
# course itself nor any of its prerequisite courses teaches it, i.e. knowledge the student must
# already have before starting the chain (e.g. Algebra for Calculus I).
COURSE_PREREQ_TOPICS = (
    "MATCH (c:Course {name: $name}) "
    f"MATCH path = (c)-[:COVERS]->(:Topic)-[:REQUIRES*1..{MAX_DEPTH}]->(p:Topic) "
    "WHERE NOT (c)-[:COVERS]->(p) "
    f"AND NOT (c)-[:HAS_PREREQUISITE*1..{MAX_DEPTH}]->(:Course)-[:COVERS]->(p) "
    "WITH p, max(length(path)) AS depth "
    "RETURN p.name AS name ORDER BY depth DESC, name"
)

# --- prerequisites of a TOPIC (multi-level, variable-length path) --------------------------
TOPIC_PREREQUISITES = (
    "MATCH (t:Topic {name: $name}) "
    f"MATCH path = (t)-[:REQUIRES*1..{MAX_DEPTH}]->(p:Topic) "
    "WITH p, max(length(path)) AS depth "
    "RETURN p.name AS name ORDER BY depth DESC, name"
)

# --- topics_of_course ----------------------------------------------------------------------
TOPICS_OF_COURSE = (
    "MATCH (:Course {name: $name})-[:COVERS]->(t:Topic) "
    "RETURN t.name AS name ORDER BY name"
)

# --- resources_for_topic -------------------------------------------------------------------
RESOURCES_FOR_TOPIC = (
    "MATCH (r:Resource)-[:TEACHES]->(:Topic {name: $name}) "
    "RETURN r.title AS title, r.type AS type, r.url AS url ORDER BY title"
)

# --- related_courses: same subject, OR linked by a prerequisite in either direction ---------
RELATED_COURSES = (
    "MATCH (c:Course {name: $name})-[:BELONGS_TO]->(:Subject)<-[:BELONGS_TO]-(o:Course) "
    "WHERE o <> c RETURN o.name AS name "
    "UNION "
    "MATCH (c:Course {name: $name})-[:HAS_PREREQUISITE]-(o:Course) "
    "RETURN o.name AS name"
)


# ======================================================================================
# Connection handling
# ======================================================================================
_driver = None
_driver_lock = threading.Lock()


class _ConfigError(Exception):
    """A NEO4J_* environment variable is missing."""


def _get_driver():
    """Return one shared driver (created on first use). Credentials come from the environment."""
    global _driver
    with _driver_lock:
        if _driver is None:
            uri = os.getenv("NEO4J_URI")
            user = os.getenv("NEO4J_USER")
            password = os.getenv("NEO4J_PASSWORD")
            if not (uri and user and password):
                raise _ConfigError("NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD must all be set")
            # Short timeouts so a dead database cannot freeze the agent loop.
            _driver = GraphDatabase.driver(
                uri,
                auth=(user, password),
                connection_timeout=10,
                connection_acquisition_timeout=10,
                # execute_read retries temporary errors for up to 30 s by default. That would
                # freeze the agent when the database is really down, so we cap it.
                max_transaction_retry_time=MAX_RETRY_SECONDS,
            )
        return _driver


def close_driver():
    """Close the shared driver (used by tests and at program shutdown)."""
    global _driver
    with _driver_lock:
        if _driver is not None:
            _driver.close()
            _driver = None


# ======================================================================================
# Result builders (the exact shapes from the interface contract)
# ======================================================================================
def _success(query_type, name, results):
    return {
        "status": "success",
        "tool": TOOL_NAME,
        "query_type": query_type,
        "name": name,
        "results": results,
    }


def _error(error_type, message):
    return {"status": "error", "tool": TOOL_NAME, "error_type": error_type, "message": message}


class _NotFound(Exception):
    """The requested course/topic does not exist in the graph."""


# ======================================================================================
# One handler per query type. Each returns (exact_name_in_database, results_list).
# ======================================================================================
def _run(session, query, **params):
    return list(session.run(query, **params))


def _find(session, query, name):
    rows = _run(session, query, name=name)
    return rows[0]["name"] if rows else None


def _prerequisites(session, name):
    # A name can be a course or a topic. Names are unique across both (checked in the tests).
    course = _find(session, FIND_COURSE, name)
    if course:
        courses = [r["name"] for r in _run(session, COURSE_PREREQ_COURSES, name=course)]
        topics = [r["name"] for r in _run(session, COURSE_PREREQ_TOPICS, name=course)]
        return course, courses + topics  # prerequisite courses first, then foundation topics
    topic = _find(session, FIND_TOPIC, name)
    if topic:
        return topic, [r["name"] for r in _run(session, TOPIC_PREREQUISITES, name=topic)]
    raise _NotFound(f"No course or topic named '{name}'")


def _topics_of_course(session, name):
    course = _find(session, FIND_COURSE, name)
    if not course:
        raise _NotFound(f"No course named '{name}'")
    return course, [r["name"] for r in _run(session, TOPICS_OF_COURSE, name=course)]


def _resources_for_topic(session, name):
    topic = _find(session, FIND_TOPIC, name)
    if not topic:
        raise _NotFound(f"No topic named '{name}'")
    # The contract says "results" is a list of strings, so each resource becomes one string
    # "Title (type) - url" that still carries everything the LLM needs.
    results = []
    for r in _run(session, RESOURCES_FOR_TOPIC, name=topic):
        text = r["title"]
        if r["type"]:
            text += f" ({r['type']})"
        if r["url"]:
            text += f" - {r['url']}"
        results.append(text)
    return topic, results


def _related_courses(session, name):
    course = _find(session, FIND_COURSE, name)
    if not course:
        raise _NotFound(f"No course named '{name}'")
    names = {r["name"] for r in _run(session, RELATED_COURSES, name=course)}
    return course, sorted(names, key=str.lower)


HANDLERS = {
    "prerequisites": _prerequisites,
    "topics_of_course": _topics_of_course,
    "resources_for_topic": _resources_for_topic,
    "related_courses": _related_courses,
}


# ======================================================================================
# The function the agent calls
# ======================================================================================
def query_learning_graph(query_type: str, name: str) -> dict:
    """Answer a relationship question from the Neo4j learning graph.

    query_type: "prerequisites" | "topics_of_course" | "resources_for_topic" | "related_courses"
    name: a course (name or code) or a topic, in any letter case.

    Always returns a dict; never raises.
    """
    try:
        # ---- 1. validate the input (nothing touches the database before this passes) ----
        if not isinstance(query_type, str) or query_type.strip().lower() not in HANDLERS:
            return _error(
                "invalid_query_type",
                f"Unknown query_type {query_type!r}. Valid query types: {', '.join(HANDLERS)}",
            )
        query_type = query_type.strip().lower()

        if not isinstance(name, str) or not name.strip():
            return _error("invalid_input", "'name' must be a non-empty string")
        name = " ".join(name.split())  # trim and collapse repeated spaces
        if len(name) > MAX_NAME_LENGTH:
            return _error("invalid_input", f"'name' is longer than {MAX_NAME_LENGTH} characters")

        # ---- 2. run the fixed query ----
        driver = _get_driver()
        with driver.session(default_access_mode=READ_ACCESS) as session:
            # execute_read runs the handler inside a managed read transaction: the driver
            # retries it automatically on temporary errors (e.g. SessionExpired). Handlers
            # only read, so running them again is safe. _NotFound is not a driver error,
            # so it is raised straight away without any retry.
            exact_name, results = session.execute_read(HANDLERS[query_type], name)
        return _success(query_type, exact_name, results)

    except _NotFound as e:
        return _error("not_found", str(e))
    except (_ConfigError, AuthError, ServiceUnavailable, ConfigurationError, ValueError, OSError) as e:
        # Missing settings, wrong password, database down, bad URI scheme...
        # The message never includes the exception text, so no credentials can leak.
        return _error(
            "connection_error",
            "Could not connect to the Neo4j database. Check that it is running and that "
            f"NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD are set correctly ({type(e).__name__}).",
        )
    except (Neo4jError, DriverError) as e:
        return _error("database_error", f"The database query failed ({type(e).__name__}).")
    except Exception as e:  # last safety net: the agent must never crash
        return _error("internal_error", f"Unexpected error in {TOOL_NAME} ({type(e).__name__}).")


if __name__ == "__main__":
    # Quick manual test:  python tools/graph_tool.py prerequisites "Calculus I"
    import json
    import sys

    qt, nm = (sys.argv[1], " ".join(sys.argv[2:])) if len(sys.argv) > 2 else ("prerequisites", "Calculus I")
    print(json.dumps(query_learning_graph(qt, nm), indent=2))
    close_driver()
