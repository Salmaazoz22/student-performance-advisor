"""Tests for agent/logger.py: one console line and one JSON line per iteration."""

import json

from agent import logger


def test_log_iteration_prints_one_line_and_writes_one_json_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
    logger.start_new_run()

    tool_output = json.dumps({"status": "success", "predicted_score": 67.8})
    logger.log_iteration(1, "predict_performance", {"sleep_hours": 7}, tool_output, "user gave all values")

    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1
    assert "predict_performance" in printed[0] and "67.8" in printed[0]

    files = list(tmp_path.glob("run_*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["iteration"] == 1
    assert record["action"] == "predict_performance"
    assert record["reasoning"] == "user gave all values"
    assert record["tool_input"] == {"sleep_hours": 7}
    assert record["tool_output"]["predicted_score"] == 67.8  # stored as JSON, not as a string


def test_second_iteration_appends_to_the_same_file(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
    logger.start_new_run()
    logger.log_iteration(1, "search_study_resources", {"query": "exam"}, {"status": "success", "results": []})
    logger.log_iteration(2, "final_answer", None, None)
    files = list(tmp_path.glob("run_*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text(encoding="utf-8").strip().splitlines()) == 2


def test_logger_never_raises_when_the_file_cannot_be_written(tmp_path, monkeypatch, capsys):
    # LOG_DIR points to a FILE, so creating the folder fails; the agent must not crash.
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x")
    monkeypatch.setattr(logger, "LOG_DIR", blocker)
    logger.start_new_run()
    logger.log_iteration(1, "final_answer", None, None)
    assert "WARNING" in capsys.readouterr().out