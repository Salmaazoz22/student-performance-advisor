"""
ML tool for the Student Performance Advisor agent  (Member 1 - Saeid)

predict_performance(...) predicts a student's final exam score (0-100) from six inputs
that a student can describe in a chat. The agent (LangGraph) calls this function as a tool.

How it works, in short:
  1. The function checks every input (type and allowed range).
  2. If an input is bad, it returns an error dictionary. It NEVER raises an exception.
  3. If all inputs are good, it sends them to the saved scikit-learn pipeline
     (artifacts/model.joblib = preprocessing + model) and returns the predicted score.

The model file is loaded only ONCE (the first call) and kept in memory, because the agent
may call this function several times in a row for what-if questions.

Quick self-test (run from the repo root):
    python -c "from tools.ml_tool import predict_performance; print(predict_performance(20, 85, 70, 1, 7, 'Medium'))"
"""

import math
import numbers
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

# ----------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------

TOOL_NAME = "predict_performance"
SCALE = "0-100"

# The model path is built from the location of THIS file (tools/ml_tool.py), not from the
# folder where Python was started. So it works from the repo root, from pytest, and from the agent.
MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.joblib"

# Rules for the numeric inputs:  name -> (minimum, maximum, must it be a whole number?)
# These are the "allowed ranges" of the feature guide (docs/ml_features.md).
NUMERIC_RULES = {
    "study_hours_per_week": (0, 60, False),
    "attendance_percent": (0, 100, False),
    "previous_score": (0, 100, False),
    "tutoring_sessions": (0, 10, True),
    "sleep_hours": (0, 12, False),
}

# The only text input and its allowed values
MOTIVATION_LEVELS = ["Low", "Medium", "High"]

# The exact column names AND order the pipeline was trained on (see the notebook).
FEATURE_NAMES = [
    "study_hours_per_week",
    "attendance_percent",
    "previous_score",
    "tutoring_sessions",
    "sleep_hours",
    "motivation_level",
]

# Cache for the loaded model. None means "not loaded yet".
_model = None


# ----------------------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------------------

def _error(error_type: str, message: str) -> dict:
    """Build the error dictionary exactly as the team contract defines it."""
    return {
        "status": "error",
        "tool": TOOL_NAME,
        "error_type": error_type,
        "message": message,
    }


def _load_model():
    """Load the saved pipeline the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)  # raises FileNotFoundError if the file is missing
    return _model


def _check_number(name: str, value):
    """
    Validate one numeric input.
    Returns (clean_value, None) if it is valid, or (None, error_message) if not.
    """
    low, high, must_be_whole = NUMERIC_RULES[name]

    if value is None:
        return None, f"{name} is required: give a number between {low} and {high}"

    # bool is a special case: in Python True == 1, but True/False is not a real number input
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None, f"{name} must be a number between {low} and {high} (not text, True/False or a list)"

    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None, f"{name} must be a finite number between {low} and {high}"

    # NaN ("not a number") and infinity pass the type check but are not usable values
    if not math.isfinite(number):
        return None, f"{name} must be a finite number between {low} and {high} (not NaN or infinity)"

    if number < low or number > high:
        return None, f"{name} must be between {low} and {high}"

    if must_be_whole:
        if not number.is_integer():
            return None, f"{name} must be a whole number between {low} and {high}"
        return int(number), None  # 2.0 is accepted and becomes 2

    if isinstance(value, numbers.Integral):
        return int(value), None  # keep whole numbers as int, cast numpy ints to plain Python ints
    return number, None


def _check_motivation(value):
    """Validate the text input motivation_level. Returns (clean_value, None) or (None, error_message)."""
    allowed_text = ", ".join(MOTIVATION_LEVELS)

    if value is None:
        return None, f"motivation_level is required: one of {allowed_text}"
    if not isinstance(value, str):
        return None, f"motivation_level must be text: one of {allowed_text}"

    cleaned = value.strip().capitalize()  # " medium " and "MEDIUM" both become "Medium"
    if cleaned not in MOTIVATION_LEVELS:
        return None, f"motivation_level must be one of: {allowed_text}"
    return cleaned, None


# ----------------------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------------------

def predict_performance(
    study_hours_per_week: Optional[float] = None,
    attendance_percent: Optional[float] = None,
    previous_score: Optional[float] = None,
    tutoring_sessions: Optional[int] = None,
    sleep_hours: Optional[float] = None,
    motivation_level: Optional[str] = None,
    *extra_args,
    **extra_kwargs,
) -> dict:
    """
    Predict a student's final exam score (scale 0-100) with the trained regression model.

    Arguments (all required):
        study_hours_per_week : hours studied per week, 0 to 60
        attendance_percent   : share of classes attended, 0 to 100
        previous_score       : score in the previous exam(s), 0 to 100
        tutoring_sessions    : tutoring sessions per month, WHOLE number 0 to 10
        sleep_hours          : average hours of sleep per night, 0 to 12
        motivation_level     : "Low", "Medium" or "High"

    Why do the arguments default to None and why is there *extra_args / **extra_kwargs?
        If the caller forgets an argument or passes too many, Python would raise a TypeError
        BEFORE our code runs. With these defaults the call always reaches our code, and we
        answer with a normal error dictionary instead of crashing the agent.

    Returns a dictionary, never raises:
        success: {"status": "success", "tool": "predict_performance",
                  "predicted_score": 67.8, "scale": "0-100", "inputs": {...}}
        error  : {"status": "error", "tool": "predict_performance",
                  "error_type": "invalid_input" | "model_not_found" | "model_error",
                  "message": "..."}
    """
    try:
        # --- 1. Unexpected arguments -----------------------------------------------------
        if extra_args or extra_kwargs:
            problems = []
            if extra_args:
                problems.append(f"{len(extra_args)} extra positional argument(s)")
            if extra_kwargs:
                problems.append("unknown argument(s): " + ", ".join(extra_kwargs.keys()))
            return _error(
                "invalid_input",
                "unexpected input: " + "; ".join(problems)
                + ". Valid arguments are: " + ", ".join(FEATURE_NAMES),
            )

        # --- 2. Validate every input (the first problem found is reported) ---------------
        given_values = {
            "study_hours_per_week": study_hours_per_week,
            "attendance_percent": attendance_percent,
            "previous_score": previous_score,
            "tutoring_sessions": tutoring_sessions,
            "sleep_hours": sleep_hours,
        }
        clean_inputs = {}

        for name in NUMERIC_RULES:
            clean_value, problem = _check_number(name, given_values[name])
            if problem is not None:
                return _error("invalid_input", problem)
            clean_inputs[name] = clean_value

        clean_value, problem = _check_motivation(motivation_level)
        if problem is not None:
            return _error("invalid_input", problem)
        clean_inputs["motivation_level"] = clean_value

        # --- 3. Load the model (only the first call really reads the file) ---------------
        try:
            model = _load_model()
        except FileNotFoundError:
            return _error(
                "model_not_found",
                "Model file artifacts/model.joblib was not found. "
                "Run notebooks/01_ml_training.ipynb to create it.",
            )
        except Exception as load_problem:
            return _error(
                "model_error",
                f"The model file could not be loaded ({type(load_problem).__name__}). "
                "Retrain it with the same scikit-learn version as in requirements.",
            )

        # --- 4. Predict ------------------------------------------------------------------
        # One-row table with the exact column names/order used in training.
        # The pipeline does the scaling and one-hot encoding by itself.
        one_student = pd.DataFrame([clean_inputs], columns=FEATURE_NAMES)
        prediction = float(model.predict(one_student)[0])  # float() turns numpy.float64 into a normal float

        if not math.isfinite(prediction):
            return _error("model_error", "The model returned an invalid prediction.")

        prediction = min(max(prediction, 0.0), 100.0)  # keep it on the declared 0-100 scale

        return {
            "status": "success",
            "tool": TOOL_NAME,
            "predicted_score": round(prediction, 1),
            "scale": SCALE,
            "inputs": clean_inputs,
        }

    except Exception as unexpected_problem:
        # Safety net: whatever goes wrong, the agent receives a dictionary, not a crash.
        return _error("model_error", f"Unexpected problem while predicting ({type(unexpected_problem).__name__}).")
