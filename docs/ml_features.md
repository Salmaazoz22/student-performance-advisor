# ML Tool — Feature Guide for `predict_performance`

**Owner:** Saeid (Member 1) · **Reader:** Rowayda (Member 5) and the LLM
This file explains every argument of the ML tool, so the tool description given to the LLM is correct. The allowed ranges here are exactly the ones enforced in `tools/ml_tool.py`.

---

## 1. What the tool does

`predict_performance` predicts a student's **final exam score on a 0–100 scale** from six facts about the student's study habits. The prediction comes from a trained scikit-learn regression model (`artifacts/model.joblib`). It is an **estimate**: on test data the prediction is off by about 1.2 points on average.

**Use it when** the student asks what score to expect, or asks a what-if question ("what if I study 8 hours instead of 4?"). For a what-if, call it once per scenario with the changed value and compare the results.

**Do not use it** to give study advice (use the vector tool) or to look up courses and prerequisites (use the graph tool).

## 2. Arguments (all six are required)

| Argument | Type | Meaning | Unit | Min | Max | Example |
|---|---|---|---|---|---|---|
| `study_hours_per_week` | number | Hours the student studies outside class in a normal week | hours per week | 0 | 60 | `10` |
| `attendance_percent` | number | Share of classes the student attends | percent | 0 | 100 | `85` |
| `previous_score` | number | The student's score in their previous exam(s) | points on a 0–100 scale | 0 | 100 | `70` |
| `tutoring_sessions` | **whole number** | Extra tutoring sessions the student attends per month | sessions per month | 0 | 10 | `1` |
| `sleep_hours` | number | Average hours of sleep per night | hours per night | 0 | 12 | `7` |
| `motivation_level` | text | How motivated the student says they are | — | — | — | `"Medium"` (allowed: `"Low"`, `"Medium"`, `"High"`) |

Typed signature (for the `@tool` wrapper):

```python
predict_performance(
    study_hours_per_week: float,
    attendance_percent: float,
    previous_score: float,
    tutoring_sessions: int,
    sleep_hours: float,
    motivation_level: Literal["Low", "Medium", "High"],   # plain str is also fine
) -> dict
```

### How to ask the student for each value (plain words)

| Argument | Question the agent can ask |
|---|---|
| `study_hours_per_week` | "About how many hours a week do you study outside class?" |
| `attendance_percent` | "Roughly what percentage of your classes do you attend?" |
| `previous_score` | "What was your score in your last exam, out of 100?" |
| `tutoring_sessions` | "How many tutoring sessions do you attend per month? (0 if none)" |
| `sleep_hours` | "On average, how many hours do you sleep per night?" |
| `motivation_level` | "Would you describe your motivation as low, medium or high?" |

## 3. Rules the agent must follow

1. **All six values are required.** If the student has not given one, **ask for it**. Never guess or invent a value, and do not call the tool with missing values.
2. Pass numbers as numbers (not as text like `"85"`). `tutoring_sessions` must be a whole number (`2`, not `2.5`).
3. If the student says "85%", pass `85`, not `0.85`.
4. Values outside the min–max above are rejected by the tool with an error message. When that happens, tell the student the valid range from the message and ask again.
5. `motivation_level` is not case sensitive (`"high"` works), but it must be one of the three words.
6. The old contract had `past_failures`. **It no longer exists** — the dataset has no such column. Do not ask the student about failed courses for this tool.

## 4. Output

**Success**

```json
{"status": "success", "tool": "predict_performance", "predicted_score": 67.8, "scale": "0-100", "inputs": {"study_hours_per_week": 20, "attendance_percent": 85, "previous_score": 70, "tutoring_sessions": 1, "sleep_hours": 7, "motivation_level": "Medium"}}
```

- `predicted_score` — the estimated final exam score, rounded to 1 decimal, always between 0 and 100.
- `scale` — always `"0-100"`.
- `inputs` — the values that were used (echoed back).

**Error** (the tool never raises an exception)

```json
{"status": "error", "tool": "predict_performance", "error_type": "invalid_input", "message": "attendance_percent must be between 0 and 100"}
```

| `error_type` | Meaning | What the agent should do |
|---|---|---|
| `invalid_input` | A value is missing, has the wrong type or is out of range. `message` names the argument. | Explain the valid range to the student and ask for a corrected value. |
| `model_not_found` | The file `artifacts/model.joblib` is missing. | Tell the student the prediction service is unavailable. Do not guess a score. |
| `model_error` | The model failed to load or to predict. | Same as above. |

## 5. How to present the result

- Say that the score is an **estimate**, not a guarantee. On test data it is off by about 1.2 points on average.
- Report only the number the tool returned. Never invent a score.
- For a what-if, call the tool twice (or more) and compare the real outputs. Example: with attendance 70, previous score 60, 1 tutoring session, 7 hours of sleep and medium motivation, **4 study hours → 59.7** and **8 study hours → 60.8**, a difference of 1.1 points.
- In this model each extra study hour adds about 0.29 points and each extra attendance percentage point about 0.20 points. `sleep_hours` has almost no effect (about -0.03 points per hour), so do not tell the student that sleeping more will raise their score based on this tool.

## 6. What the model has seen (training data)

The tool accepts the full ranges in section 2, but the model learned from students in these narrower ranges:

| Argument | Range in the training data |
|---|---|
| `study_hours_per_week` | 1 to 44 |
| `attendance_percent` | 60 to 100 |
| `previous_score` | 50 to 100 |
| `tutoring_sessions` | 0 to 8 |
| `sleep_hours` | 4 to 10 |

For values outside these ranges (for example attendance of 30%) the tool still answers, but the prediction is an extrapolation and less reliable.

## 7. Suggested tool description (copy into the `@tool` docstring)

> Predict a student's final exam score (0–100) from six facts: study_hours_per_week (0–60), attendance_percent (0–100), previous_score (0–100), tutoring_sessions (whole number 0–10, per month), sleep_hours (0–12, per night) and motivation_level ("Low", "Medium" or "High"). Use it when the student asks what score to expect, or for what-if questions (call it again with a changed value and compare). All six values are required: if one is missing, ask the student for it and never guess. Returns JSON: status "success" with predicted_score, or status "error" with a message that names the invalid argument. The score is an estimate (about 1.2 points off on average).
