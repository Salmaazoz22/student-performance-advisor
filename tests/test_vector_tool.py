from tools.vector_tool import search_study_resources


def test_sample_query_exam_prep():
    res = search_study_resources("how to prepare for an exam", top_k=3)
    assert res["status"] == "success"
    assert res["tool"] == "search_study_resources"
    assert isinstance(res["results"], list)
    assert len(res["results"]) > 0
    top = res["results"][0]
    assert "text" in top and isinstance(top["text"], str) and len(top["text"]) > 0
    assert "source" in top and isinstance(top["source"], str) and len(top["source"]) > 0
    assert "score" in top and isinstance(top["score"], (int, float))


def test_sample_query_note_taking():
    res = search_study_resources("effective note taking methods", top_k=2)
    assert res["status"] == "success"
    assert len(res["results"]) <= 2
    assert len(res["results"]) > 0


def test_sample_query_time_management():
    res = search_study_resources("time management and focus blocks", top_k=3)
    assert res["status"] == "success"
    assert len(res["results"]) > 0


def test_empty_query_returns_error():
    res = search_study_resources("")
    assert res["status"] == "error"
    assert res["tool"] == "search_study_resources"
    assert res["error_type"] == "invalid_input"
