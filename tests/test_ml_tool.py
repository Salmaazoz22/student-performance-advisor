"""
Tests for tools/ml_tool.py  (Member 1 - Saeid)

Run from the repo root:
    pytest tests/

These tests use the REAL saved model (artifacts/model.joblib), so the notebook
notebooks/01_ml_training.ipynb must have been run once before.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import pytest

# Make "from tools.ml_tool import ..." work no matter where pytest is started from
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import ml_tool
from tools.ml_tool import predict_performance

# One normal, valid student. Other tests copy it and change one value.
VALID_INPUT = {
    "study_hours_per_week": 20,
    "attendance_percent": 85,
    "previous_score": 70,
    "tutoring_sessions": 1,
    "sleep_hours": 7,
    "motivation_level": "Medium",
}

SUCCESS_KEYS = {"status", "tool", "predicted_score", "scale", "inputs"}
ERROR_KEYS = {"status", "tool", "error_type", "message"}


def call_with(**changes):
    """Call the tool with the valid student, but change some arguments."""
    arguments = dict(VALID_INPUT)
    arguments.update(changes)
    return predict_performance(**arguments)


# ----------------------------------------------------------------------------
# 1. Valid input
# ----------------------------------------------------------------------------

def test_valid_input_returns_success():
    result = predict_performance(**VALID_INPUT)

    assert result["status"] == "success"
    assert result["tool"] == "predict_performance"
    assert result["scale"] == "0-100"
    assert set(result.keys()) == SUCCESS_KEYS          # exactly these keys, nothing more
    assert isinstance(result["predicted_score"], float)
    assert 0 <= result["predicted_score"] <= 100
    assert result["predicted_score"] == round(result["predicted_score"], 1)  # 1 decimal
    assert result["inputs"] == VALID_INPUT             # all inputs are echoed back


def test_positional_call_works_like_the_contract():
    # The agent may call the function with positional arguments (same order as the signature)
    result = predict_performance(20, 85, 70, 1, 7, "Medium")
    assert result["status"] == "success"
    assert result["inputs"] == VALID_INPUT


def test_motivation_level_ignores_case_and_spaces():
    result = call_with(motivation_level="  hIGH ")
    assert result["status"] == "success"
    assert result["inputs"]["motivation_level"] == "High"


def test_whole_number_float_is_accepted_for_tutoring_sessions():
    result = call_with(tutoring_sessions=2.0)
    assert result["status"] == "success"
    assert result["inputs"]["tutoring_sessions"] == 2


def test_extreme_valid_inputs_stay_inside_0_100():
    lowest = predict_performance(0, 0, 0, 0, 0, "Low")
    highest = predict_performance(60, 100, 100, 10, 12, "High")
    assert lowest["status"] == "success" and highest["status"] == "success"
    assert 0 <= lowest["predicted_score"] <= 100
    assert 0 <= highest["predicted_score"] <= 100


# ----------------------------------------------------------------------------
# 2. Invalid input -> error dictionary (never an exception)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("argument, bad_value", [
    ("study_hours_per_week", -5),              # negative hours
    ("study_hours_per_week", 61),              # above the maximum
    ("attendance_percent", 101),               # attendance above 100
    ("attendance_percent", -1),                # attendance below 0
    ("previous_score", 150),                   # score above 100
    ("previous_score", -10),                   # score below 0
    ("tutoring_sessions", -1),                 # negative sessions
    ("tutoring_sessions", 2.5),                # not a whole number
    ("tutoring_sessions", 11),                 # above the maximum
    ("sleep_hours", 13),                       # above the maximum
    ("sleep_hours", -2),                       # negative sleep
    ("study_hours_per_week", "six"),           # wrong type: text
    ("attendance_percent", "85"),              # wrong type: number written as text
    ("previous_score", None),                  # None
    ("sleep_hours", float("nan")),             # NaN
    ("study_hours_per_week", float("inf")),    # infinity
    ("attendance_percent", True),              # bool
    ("previous_score", [70]),                  # list
    ("motivation_level", "Very high"),         # text that is not allowed
    ("motivation_level", 5),                   # number instead of text
    ("motivation_level", None),                # None
])
def test_invalid_input_returns_error_and_names_the_argument(argument, bad_value):
    result = call_with(**{argument: bad_value})

    assert result["status"] == "error"
    assert result["error_type"] == "invalid_input"
    assert argument in result["message"]               # the message names the bad argument
    assert "predicted_score" not in result             # no made-up prediction


def test_error_message_for_attendance_matches_the_contract():
    result = call_with(attendance_percent=150)
    assert result["message"] == "attendance_percent must be between 0 and 100"


def test_missing_arguments_return_error_instead_of_raising():
    assert predict_performance()["status"] == "error"                       # nothing given
    assert predict_performance(20, 85, 70)["status"] == "error"             # only 3 of 6
    # the OLD contract call (5 numbers, with past_failures) has no motivation_level
    old_style = predict_performance(6, 85, 70, 0, 7)
    assert old_style["status"] == "error"
    assert "motivation_level" in old_style["message"]


def test_extra_arguments_return_error_instead_of_raising():
    too_many = predict_performance(20, 85, 70, 1, 7, "Medium", 99)
    unknown_name = call_with(past_failures=0)

    for result in (too_many, unknown_name):
        assert result["status"] == "error"
        assert result["error_type"] == "invalid_input"


def test_error_output_has_exactly_the_contract_keys():
    result = call_with(attendance_percent=150)
    assert set(result.keys()) == ERROR_KEYS
    assert result["status"] == "error"
    assert result["tool"] == "predict_performance"
    assert result["error_type"] == "invalid_input"
    assert isinstance(result["message"], str) and result["message"] != ""


# ----------------------------------------------------------------------------
# 3. Non-input problems: model_not_found and model_error
# ----------------------------------------------------------------------------

def test_missing_model_file_returns_model_not_found():
    saved_path, saved_model = ml_tool.MODEL_PATH, ml_tool._model
    try:
        ml_tool.MODEL_PATH = Path("this/file/does/not/exist.joblib")
        ml_tool._model = None                      # force a fresh load
        result = predict_performance(**VALID_INPUT)
    finally:
        ml_tool.MODEL_PATH, ml_tool._model = saved_path, saved_model   # restore

    assert set(result.keys()) == ERROR_KEYS
    assert result["error_type"] == "model_not_found"


def test_failing_model_returns_model_error():
    class BrokenModel:
        def predict(self, rows):
            raise RuntimeError("simulated failure")

    saved_model = ml_tool._model
    try:
        ml_tool._model = BrokenModel()
        result = predict_performance(**VALID_INPUT)
    finally:
        ml_tool._model = saved_model

    assert set(result.keys()) == ERROR_KEYS
    assert result["error_type"] == "model_error"


# ----------------------------------------------------------------------------
# 4. What-if use: repeated calls, one model load
# ----------------------------------------------------------------------------

def test_repeated_calls_give_the_same_result():
    first = predict_performance(**VALID_INPUT)
    second = predict_performance(**VALID_INPUT)
    third = predict_performance(**VALID_INPUT)
    assert first == second == third


def test_what_if_more_study_hours_works():
    # Scenario from the team document: 4 hours vs 8 hours per week
    four_hours = call_with(study_hours_per_week=4, attendance_percent=70, previous_score=60)
    eight_hours = call_with(study_hours_per_week=8, attendance_percent=70, previous_score=60)

    assert four_hours["status"] == "success"
    assert eight_hours["status"] == "success"
    # In the training data more study hours go with higher scores, so the model should not
    # predict a LOWER score for more study.
    assert eight_hours["predicted_score"] >= four_hours["predicted_score"]


def test_model_is_loaded_only_once():
    real_load = ml_tool.joblib.load
    load_calls = []

    def counting_load(path, *args, **kwargs):
        load_calls.append(path)
        return real_load(path, *args, **kwargs)

    saved_model = ml_tool._model
    try:
        ml_tool.joblib.load = counting_load
        ml_tool._model = None                      # start with an empty cache
        for _ in range(5):
            predict_performance(**VALID_INPUT)
    finally:
        ml_tool.joblib.load = real_load
        ml_tool._model = saved_model

    assert len(load_calls) == 1                    # 5 predictions, but only 1 file read


def test_works_when_started_from_another_folder():
    # The model path is relative to the file, not to the current folder
    original_folder = os.getcwd()
    saved_model = ml_tool._model
    try:
        os.chdir(tempfile.gettempdir())
        ml_tool._model = None                      # force a load from the new folder
        result = predict_performance(**VALID_INPUT)
    finally:
        os.chdir(original_folder)
        ml_tool._model = saved_model

    assert result["status"] == "success"


# ----------------------------------------------------------------------------
# 5. JSON output
# ----------------------------------------------------------------------------

def test_success_result_is_json_serializable():
    result = predict_performance(**VALID_INPUT)
    text = json.dumps(result)                      # would raise if something is not serializable
    assert json.loads(text) == result


def test_error_result_is_json_serializable():
    result = call_with(attendance_percent=float("nan"))
    text = json.dumps(result)
    assert json.loads(text) == result


# ----------------------------------------------------------------------------
# 6. The tool matches the saved model
# ----------------------------------------------------------------------------

def test_feature_list_matches_the_saved_model():
    model = joblib.load(ml_tool.MODEL_PATH)
    assert list(model.feature_names_in_) == ml_tool.FEATURE_NAMES

    with open(REPO_ROOT / "artifacts" / "metrics.json") as f:
        metrics = json.load(f)
    assert metrics["feature_list"] == ml_tool.FEATURE_NAMES


def test_allowed_ranges_match_metrics_json():
    with open(REPO_ROOT / "artifacts" / "metrics.json") as f:
        metrics = json.load(f)

    for name, (low, high, _) in ml_tool.NUMERIC_RULES.items():
        assert metrics["allowed_ranges"][name] == [low, high]
    assert metrics["allowed_motivation_levels"] == ml_tool.MOTIVATION_LEVELS
