"""Tests for tools/graph_tool.py and the graph data.

Three layers, from "always runs" to "needs a real database":

  1. MOCK tests        - the tool runs against a fake Neo4j driver (no database needed).
                         They check the output contract, error handling and that queries are
                         fixed and parameterized. They do NOT check that the Cypher itself is
                         correct, because the fake driver returns canned rows.
  2. DATA tests        - check the CSV files and the generated setup.cypher (no database needed).
  3. INTEGRATION tests - run the real Cypher on a real Neo4j. Skipped automatically unless
                         NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD are set and the graph is loaded.

Run:  pytest tests/ -v
"""

import importlib.util
import os
from pathlib import Path

import pytest
from neo4j.exceptions import AuthError, ClientError, ServiceUnavailable, SessionExpired

from tools import graph_tool as gt
from tools.graph_tool import query_learning_graph

ROOT = Path(__file__).resolve().parent.parent

# The folder is called "neo4j" (like the driver package), so load our script by file path.
_spec = importlib.util.spec_from_file_location("load_graph", ROOT / "neo4j" / "load_graph.py")
load_graph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(load_graph)

ALL_QUERIES = {
    gt.FIND_COURSE, gt.FIND_TOPIC, gt.COURSE_PREREQ_COURSES, gt.COURSE_PREREQ_TOPICS,
    gt.TOPIC_PREREQUISITES, gt.TOPICS_OF_COURSE, gt.RESOURCES_FOR_TOPIC, gt.RELATED_COURSES,
}


# ======================================================================================
# Fake driver used by the mock tests
# ======================================================================================
class FakeSession:
    def __init__(self, responses, log):
        self.responses, self.log = responses, log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query, **params):
        self.log.append((query, params))
        assert query in ALL_QUERIES, "the tool ran a query that is not one of the fixed queries"
        return list(self.responses.get(query, []))  # unlisted query = no rows

    def execute_read(self, fn, *args):
        # The real driver passes a transaction object here; it also has .run(), so the fake
        # session can play that role too.
        return fn(self, *args)


class FakeDriver:
    def __init__(self, responses):
        self.responses, self.log = responses, []

    def session(self, **kwargs):
        return FakeSession(self.responses, self.log)


@pytest.fixture(autouse=True)
def reset_driver():
    """Every test starts with no cached driver and no leftover monkeypatching of it."""
    gt._driver = None
    yield
    gt._driver = None


def use_fake(monkeypatch, responses):
    driver = FakeDriver(responses)
    monkeypatch.setattr(gt, "_get_driver", lambda: driver)
    return driver


def names(*values):
    return [{"name": v} for v in values]


def assert_error(result, error_type):
    assert result["status"] == "error"
    assert result["tool"] == "query_learning_graph"
    assert result["error_type"] == error_type
    assert isinstance(result["message"], str) and result["message"]
    assert set(result) == {"status", "tool", "error_type", "message"}


# ======================================================================================
# 1. MOCK TESTS - output contract and behaviour
# ======================================================================================
def test_prerequisites_of_course_success_shape(monkeypatch):
    use_fake(monkeypatch, {
        gt.FIND_COURSE: names("Calculus I"),
        gt.COURSE_PREREQ_TOPICS: names("Algebra", "Functions", "Trigonometry"),
    })
    result = query_learning_graph("prerequisites", "Calculus I")
    # exactly the shape of the example in the task brief
    assert result == {
        "status": "success",
        "tool": "query_learning_graph",
        "query_type": "prerequisites",
        "name": "Calculus I",
        "results": ["Algebra", "Functions", "Trigonometry"],
    }


def test_prerequisites_multi_level_keeps_database_order(monkeypatch):
    # Multi-level: the database already returns every level; the tool must keep all of them
    # in the order given (deepest/most basic first) and put prerequisite courses first.
    use_fake(monkeypatch, {
        gt.FIND_COURSE: names("Machine Learning"),
        gt.COURSE_PREREQ_COURSES: names("Calculus I", "Programming Fundamentals", "Linear Algebra"),
        gt.COURSE_PREREQ_TOPICS: names("Algebra"),
    })
    result = query_learning_graph("prerequisites", "Machine Learning")
    assert result["results"] == ["Calculus I", "Programming Fundamentals", "Linear Algebra", "Algebra"]


def test_prerequisites_of_topic_uses_topic_query(monkeypatch):
    driver = use_fake(monkeypatch, {
        gt.FIND_COURSE: [],  # not a course ...
        gt.FIND_TOPIC: names("Backpropagation"),  # ... but a topic
        gt.TOPIC_PREREQUISITES: names("Algebra", "Derivatives", "Neural Networks"),
    })
    result = query_learning_graph("prerequisites", "backpropagation")
    assert result["status"] == "success"
    assert result["name"] == "Backpropagation"  # canonical spelling from the database
    assert result["results"] == ["Algebra", "Derivatives", "Neural Networks"]
    assert gt.TOPIC_PREREQUISITES in [q for q, _ in driver.log]


def test_prerequisites_existing_entity_without_prerequisites_is_success_with_empty_list(monkeypatch):
    use_fake(monkeypatch, {gt.FIND_COURSE: [], gt.FIND_TOPIC: names("Algebra")})
    result = query_learning_graph("prerequisites", "Algebra")
    assert result["status"] == "success" and result["results"] == []


def test_topics_of_course(monkeypatch):
    use_fake(monkeypatch, {
        gt.FIND_COURSE: names("Deep Learning"),
        gt.TOPICS_OF_COURSE: names("Backpropagation", "Neural Networks"),
    })
    result = query_learning_graph("topics_of_course", "Deep Learning")
    assert result["status"] == "success"
    assert result["query_type"] == "topics_of_course"
    assert result["results"] == ["Backpropagation", "Neural Networks"]


def test_resources_for_topic_are_strings_with_title_type_and_url(monkeypatch):
    use_fake(monkeypatch, {
        gt.FIND_TOPIC: names("Algebra"),
        gt.RESOURCES_FOR_TOPIC: [
            {"title": "Khan Academy - Algebra Basics", "type": "course", "url": "https://example.org/a"},
            {"title": "No Url Resource", "type": None, "url": None},
        ],
    })
    result = query_learning_graph("resources_for_topic", "Algebra")
    assert result["results"] == [
        "Khan Academy - Algebra Basics (course) - https://example.org/a",
        "No Url Resource",
    ]
    assert all(isinstance(r, str) for r in result["results"])


def test_related_courses_are_deduplicated_and_sorted(monkeypatch):
    use_fake(monkeypatch, {
        gt.FIND_COURSE: names("Machine Learning"),
        gt.RELATED_COURSES: names("linear Algebra", "Deep Learning", "Deep Learning"),
    })
    result = query_learning_graph("related_courses", "Machine Learning")
    assert result["results"] == ["Deep Learning", "linear Algebra"]


def test_case_insensitive_lookup_returns_canonical_name(monkeypatch):
    driver = use_fake(monkeypatch, {
        gt.FIND_COURSE: names("Calculus I"),
        gt.TOPICS_OF_COURSE: names("Derivatives", "Integrals", "Limits"),
    })
    result = query_learning_graph("TOPICS_OF_COURSE", "  cAlCuLuS    i ")
    assert result["status"] == "success"
    assert result["name"] == "Calculus I"
    # the user's text is tidied (trim + single spaces) and sent as a parameter; the real
    # case-insensitive comparison happens in Cypher (see test_lookup_queries_compare_lowercase)
    assert driver.log[0][1] == {"name": "cAlCuLuS i"}
    # the follow-up query uses the exact stored name
    assert driver.log[1][1] == {"name": "Calculus I"}


def test_lookup_queries_compare_lowercase():
    for query in (gt.FIND_COURSE, gt.FIND_TOPIC):
        assert "toLower(" in query


@pytest.mark.parametrize("bad_type", ["delete_everything", "", "prerequisite", None, 42, ["prerequisites"]])
def test_unknown_query_type(monkeypatch, bad_type):
    driver = use_fake(monkeypatch, {})
    result = query_learning_graph(bad_type, "Calculus I")
    assert_error(result, "invalid_query_type")
    assert "prerequisites" in result["message"]  # tells the caller which types exist
    assert driver.log == []  # the database was never touched


@pytest.mark.parametrize("bad_name", ["", "   ", None, 5, "x" * 500])
def test_invalid_name(monkeypatch, bad_name):
    driver = use_fake(monkeypatch, {})
    assert_error(query_learning_graph("prerequisites", bad_name), "invalid_input")
    assert driver.log == []


@pytest.mark.parametrize("query_type, missing", [
    ("prerequisites", "No course or topic named 'Calculus 9'"),
    ("topics_of_course", "No course named 'Calculus 9'"),
    ("resources_for_topic", "No topic named 'Calculus 9'"),
    ("related_courses", "No course named 'Calculus 9'"),
])
def test_nonexistent_entity_returns_not_found(monkeypatch, query_type, missing):
    use_fake(monkeypatch, {})  # every lookup returns no rows
    result = query_learning_graph(query_type, "Calculus 9")
    assert_error(result, "not_found")
    assert result["message"] == missing


def test_topic_name_is_not_accepted_as_a_course(monkeypatch):
    use_fake(monkeypatch, {gt.FIND_TOPIC: names("Algebra")})  # Algebra exists, but only as a topic
    assert_error(query_learning_graph("topics_of_course", "Algebra"), "not_found")


# ---- safety: fixed, parameterized queries ----------------------------------------------
INJECTION = "x'}) DETACH DELETE n //"


def test_name_is_only_ever_a_parameter_never_part_of_the_query(monkeypatch):
    driver = use_fake(monkeypatch, {})
    for query_type in gt.HANDLERS:
        query_learning_graph(query_type, INJECTION)
    assert driver.log, "expected the tool to run at least one query"
    for query, params in driver.log:
        assert query in ALL_QUERIES  # only fixed queries
        assert "DETACH DELETE" not in query and INJECTION not in query
        assert params == {"name": INJECTION}  # the text travelled as a parameter


def test_fixed_queries_are_read_only():
    forbidden = ("CREATE", "MERGE", "DELETE", "SET ", "REMOVE", "DROP", "CALL ")
    for query in ALL_QUERIES:
        assert not any(word in query.upper() for word in forbidden), query


def test_tool_opens_read_only_sessions(monkeypatch):
    seen = {}

    class Spy(FakeDriver):
        def session(self, **kwargs):
            seen.update(kwargs)
            return super().session(**kwargs)

    monkeypatch.setattr(gt, "_get_driver", lambda: Spy({gt.FIND_COURSE: names("Calculus I")}))
    query_learning_graph("topics_of_course", "Calculus I")
    assert seen["default_access_mode"] == gt.READ_ACCESS


# ---- failures: the tool must return an error dict, never raise -------------------------
@pytest.mark.parametrize("exc, expected", [
    (ServiceUnavailable("db down"), "connection_error"),
    (AuthError("bad password: secret123"), "connection_error"),
    (ClientError("boom"), "database_error"),
    (RuntimeError("something unexpected"), "internal_error"),
])
def test_database_failures_are_returned_as_errors(monkeypatch, exc, expected):
    class Broken:
        def session(self, **kwargs):
            raise exc

    monkeypatch.setattr(gt, "_get_driver", lambda: Broken())
    result = query_learning_graph("prerequisites", "Calculus I")
    assert_error(result, expected)
    assert "secret123" not in result["message"]  # driver messages (could contain secrets) are not echoed


# ---- managed transactions: retry on temporary errors -----------------------------------
class RetryingSession(FakeSession):
    """Like the real driver's execute_read: re-runs the function after a temporary error
    (SessionExpired / ServiceUnavailable) and lets every other exception through at once."""

    def __init__(self, responses, log, fail_first=0):
        super().__init__(responses, log)
        self.fail_first, self.attempts = fail_first, 0

    def execute_read(self, fn, *args):
        while True:
            self.attempts += 1
            try:
                if self.attempts <= self.fail_first:
                    raise SessionExpired("connection was closed by the server")
                return fn(self, *args)
            except (SessionExpired, ServiceUnavailable):
                if self.attempts > 3:
                    raise


def use_retrying(monkeypatch, responses, fail_first=0):
    session = RetryingSession(responses, [], fail_first)

    class Driver(FakeDriver):
        def session(self, **kwargs):
            return session

    monkeypatch.setattr(gt, "_get_driver", lambda: Driver({}))
    return session


def test_tool_reads_through_execute_read(monkeypatch):
    seen = []

    class Spy(FakeSession):
        def execute_read(self, fn, *args):
            seen.append(fn)
            return super().execute_read(fn, *args)

    class Driver(FakeDriver):
        def session(self, **kwargs):
            return Spy(self.responses, self.log)

    monkeypatch.setattr(gt, "_get_driver", lambda: Driver({gt.FIND_COURSE: names("Calculus I")}))
    query_learning_graph("topics_of_course", "Calculus I")
    assert seen == [gt.HANDLERS["topics_of_course"]]  # the handler runs inside a managed transaction


def test_temporary_session_expired_is_retried_and_succeeds(monkeypatch):
    session = use_retrying(monkeypatch, {
        gt.FIND_COURSE: names("Calculus I"),
        gt.TOPICS_OF_COURSE: names("Derivatives", "Integrals", "Limits"),
    }, fail_first=2)
    result = query_learning_graph("topics_of_course", "Calculus I")
    assert result["status"] == "success"
    assert result["results"] == ["Derivatives", "Integrals", "Limits"]
    assert session.attempts == 3  # failed twice, worked on the third try


def test_persistent_session_expired_becomes_a_clean_error(monkeypatch):
    use_retrying(monkeypatch, {}, fail_first=99)
    result = query_learning_graph("topics_of_course", "Calculus I")
    assert result["status"] == "error"  # no exception escapes the tool
    assert result["error_type"] == "database_error"  # SessionExpired is not a connection/config problem


def test_not_found_is_not_retried(monkeypatch):
    session = use_retrying(monkeypatch, {})  # lookups return no rows -> not found
    assert_error(query_learning_graph("topics_of_course", "Calculus 9"), "not_found")
    assert session.attempts == 1


def test_failure_in_the_middle_of_a_query_is_caught(monkeypatch):
    class FailingSession(FakeSession):
        def run(self, query, **params):
            raise ServiceUnavailable("connection lost")

    class Driver(FakeDriver):
        def session(self, **kwargs):
            return FailingSession(self.responses, self.log)

    monkeypatch.setattr(gt, "_get_driver", lambda: Driver({}))
    assert_error(query_learning_graph("topics_of_course", "Calculus I"), "connection_error")


def test_missing_environment_variables(monkeypatch):
    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    result = query_learning_graph("prerequisites", "Calculus I")
    assert_error(result, "connection_error")
    assert "NEO4J_URI" in result["message"]


def test_unreachable_database_with_real_driver(monkeypatch):
    # Uses the REAL driver against a port where nothing is listening (no Neo4j needed).
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "not-a-real-password")
    monkeypatch.setattr(gt, "MAX_RETRY_SECONDS", 1)  # keep the test fast (default retry cap is 10 s)
    try:
        assert_error(query_learning_graph("prerequisites", "Calculus I"), "connection_error")
    finally:
        gt.close_driver()


def test_invalid_uri_scheme_is_an_error_not_an_exception(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "not-a-valid-uri")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    assert query_learning_graph("prerequisites", "Calculus I")["status"] == "error"


# ======================================================================================
# 2. DATA TESTS - the CSV files and setup.cypher (no database needed)
# ======================================================================================
@pytest.fixture(scope="module")
def data():
    return load_graph.load_graph_data()  # also runs the built-in validation


def test_data_sizes_match_the_task(data):
    counts = load_graph.expected_counts(data)
    assert counts["subjects"] == 5
    assert counts["courses"] == 10
    assert 28 <= counts["topics"] <= 32
    assert counts["resources"] == 20


def test_every_course_belongs_to_a_subject_and_covers_topics(data):
    courses = {c["name"] for c in data["courses + BELONGS_TO"]}
    assert all(c["subject"] for c in data["courses + BELONGS_TO"])
    covered_by = {r["course"] for r in data["COVERS"]}
    assert courses == covered_by


def test_no_disconnected_topics_or_resources(data):
    covered = {r["topic"] for r in data["COVERS"]}
    in_requires = {r["topic"] for r in data["REQUIRES"]} | {r["requires"] for r in data["REQUIRES"]}
    taught = {r["topic"] for r in data["TEACHES"]}
    all_topics = {t["name"] for t in data["topics"]}
    assert all_topics <= covered | in_requires  # every topic is taught or linked to another topic
    assert all_topics <= taught  # every topic has at least one learning resource
    assert {r["resource"] for r in data["TEACHES"]} == {r["title"] for r in data["resources"]}


def test_course_and_topic_names_never_clash(data):
    courses = {c["name"].lower() for c in data["courses + BELONGS_TO"]} | {
        c["code"].lower() for c in data["courses + BELONGS_TO"]
    }
    topics = {t["name"].lower() for t in data["topics"]}
    assert courses.isdisjoint(topics)  # otherwise "prerequisites" could not tell them apart


def test_cycles_are_rejected(data):
    bad = dict(data)
    bad["REQUIRES"] = data["REQUIRES"] + [{"topic": "Algebra", "requires": "Derivatives"}]
    with pytest.raises(load_graph.DataError, match="cycle"):
        load_graph.validate(bad, [])


def test_unknown_names_are_rejected(data):
    bad = dict(data)
    bad["HAS_PREREQUISITE"] = [{"course": "Calculus I", "prerequisite": "Calculus 9"}]
    with pytest.raises(load_graph.DataError, match="unknown course"):
        load_graph.validate(bad, [])


def test_setup_cypher_is_in_sync_with_the_csv_files(data):
    on_disk = (ROOT / "neo4j" / "setup.cypher").read_text(encoding="utf-8")
    assert on_disk == load_graph.build_setup_cypher(data) + "\n", (
        "neo4j/setup.cypher is out of date. Regenerate it with: "
        "python neo4j/load_graph.py --export-cypher neo4j/setup.cypher"
    )


def test_cypher_literals_escape_quotes():
    assert load_graph._literal("Paul's notes") == "'Paul\\'s notes'"
    assert load_graph._literal({"a": 1, "b": ["x"]}) == "{a: 1, b: ['x']}"


def test_env_example_has_placeholders_only():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        assert key in text
    password_line = next(l for l in text.splitlines() if l.startswith("NEO4J_PASSWORD"))
    assert "your" in password_line.lower() or "change" in password_line.lower()


# ======================================================================================
# 3. INTEGRATION TESTS - real Neo4j (skipped when not configured)
#    Expected values below were worked out from data/graph/*.csv.
# ======================================================================================
def _live_graph_available():
    if not all(os.getenv(k) for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")):
        return "NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD are not set"
    try:
        driver = gt._get_driver()
        with driver.session() as s:
            if s.run("MATCH (c:Course) RETURN count(c) AS c").single()["c"] == 0:
                return "the graph is empty - run: python neo4j/load_graph.py"
    except Exception as e:
        return f"cannot reach Neo4j ({type(e).__name__})"
    return None


@pytest.fixture
def live():
    reason = _live_graph_available()
    if reason:
        pytest.skip(reason)
    yield
    gt.close_driver()


@pytest.mark.integration
def test_live_prerequisites_matches_the_contract_example(live):
    result = query_learning_graph("prerequisites", "Calculus I")
    assert result == {
        "status": "success", "tool": "query_learning_graph", "query_type": "prerequisites",
        "name": "Calculus I", "results": ["Algebra", "Functions", "Trigonometry"],
    }


@pytest.mark.integration
def test_live_multi_level_course_prerequisites(live):
    result = query_learning_graph("prerequisites", "Machine Learning")
    # Introduction to Data Science -> Probability and Statistics -> Calculus I is three levels deep
    assert set(result["results"]) == {
        "Calculus I", "Probability and Statistics", "Programming Fundamentals",
        "Introduction to Data Science", "Linear Algebra", "Algebra", "Functions", "Trigonometry",
    }
    order = result["results"]
    assert order.index("Calculus I") < order.index("Linear Algebra")  # basics come first
    assert order.index("Probability and Statistics") < order.index("Introduction to Data Science")


@pytest.mark.integration
def test_live_multi_level_topic_prerequisites(live):
    result = query_learning_graph("prerequisites", "Backpropagation")
    assert len(result["results"]) == 12
    assert result["results"][0] == "Algebra" and result["results"][-1] == "Neural Networks"
    assert query_learning_graph("prerequisites", "Algebra")["results"] == []


@pytest.mark.integration
def test_live_topics_of_course(live):
    result = query_learning_graph("topics_of_course", "deep learning")
    assert result["name"] == "Deep Learning"
    assert result["results"] == ["Backpropagation", "Neural Networks"]


@pytest.mark.integration
def test_live_resources_for_topic(live):
    result = query_learning_graph("resources_for_topic", "LINEAR REGRESSION")
    assert result["name"] == "Linear Regression"
    assert len(result["results"]) == 4
    assert any(r.startswith("StatQuest (video) - https://") for r in result["results"])


@pytest.mark.integration
def test_live_related_courses(live):
    result = query_learning_graph("related_courses", "Database Systems")
    assert result["results"] == ["Data Structures and Algorithms", "Programming Fundamentals"]


@pytest.mark.integration
def test_live_case_insensitive_and_course_code(live):
    assert query_learning_graph("topics_of_course", "calculus i")["name"] == "Calculus I"
    assert query_learning_graph("topics_of_course", "math101")["name"] == "Calculus I"


@pytest.mark.integration
def test_live_not_found(live):
    result = query_learning_graph("prerequisites", "Calculus 9")
    assert result == {
        "status": "error", "tool": "query_learning_graph", "error_type": "not_found",
        "message": "No course or topic named 'Calculus 9'",
    }


@pytest.mark.integration
def test_live_rebuild_creates_no_duplicates(live):
    # This DELETES and reloads the Course/Subject/Topic/Resource nodes, so it only runs
    # when you explicitly allow it: set NEO4J_ALLOW_REBUILD_TEST=1.
    if os.getenv("NEO4J_ALLOW_REBUILD_TEST") != "1":
        pytest.skip("set NEO4J_ALLOW_REBUILD_TEST=1 to run the rebuild test")
    data = load_graph.load_graph_data()
    driver = gt._get_driver()
    first = load_graph.load_into_neo4j(driver, data, reset=True)
    second = load_graph.load_into_neo4j(driver, data, reset=False)  # MERGE again: nothing new
    third = load_graph.load_into_neo4j(driver, data, reset=True)
    assert first == second == third == load_graph.expected_counts(data)
