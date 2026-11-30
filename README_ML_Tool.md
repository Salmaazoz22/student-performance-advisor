# ML Tool — Exam Score Prediction

> Part of the \*\*Student Performance Advisor\*\* (Introduction to Data Science, Project 5).
> Owner: Saeid (Member 1) · Branch: `feature/ml-tool` · Student ID: 212300663 · Repository: https://github.com/Salmaazoz22/student-performance-advisor
>
> This section is written to be pasted into the team `README.md`. If you paste it, move all headings one level down.

## Overview

The ML tool predicts a student's **final exam score (0–100)** from six facts that a student can say in a chat: weekly study hours, attendance, previous score, tutoring sessions, sleep and motivation. It is a scikit-learn regression model wrapped in one Python function, `predict\_performance(...)`, which returns a JSON-serializable dictionary.

**Where it fits in the agent:** the LangGraph agent's tool node calls `predict\_performance` when the user asks about an expected score or a what-if scenario ("what if I study 8 hours instead of 4?"). For a what-if the agent calls the function several times with changed inputs, so the model is loaded **once** and cached. The LLM then answers only from the JSON the tool returns.

The tool works completely on its own (no agent needed) and has its own tests.

## Dataset

|||
|-|-|
|**Name**|Student Performance Factors|
|**Link**|https://www.kaggle.com/datasets/lainguyn123/student-performance-factors|
|**File**|`data/raw/StudentPerformanceFactors.csv`|
|**Size**|6607 rows × 20 columns (one row per student)|

## Features and target

The agent has to ask a student for these values in a chat, so each one is something a student can state in a sentence. The dataset has no `past\_failures` column; `tutoring\_sessions` replaces it.

|Argument|Type|Meaning|Unit|Allowed range|
|-|-|-|-|-|
|`study\_hours\_per\_week`|number|Hours studied outside class per week|hours/week|0 – 60|
|`attendance\_percent`|number|Share of classes attended|percent|0 – 100|
|`previous\_score`|number|Score in the previous exam(s)|points (0–100)|0 – 100|
|`tutoring\_sessions`|whole number|Tutoring sessions per month|sessions/month|0 – 10|
|`sleep\_hours`|number|Average sleep per night|hours/night|0 – 12|
|`motivation\_level`|text|Student's motivation|—|`Low`, `Medium`, `High`|

**Target:** `Exam\_Score` — the final exam score (a number, so this is a **regression** problem).

The full feature guide (written for the LLM tool description) is in [`docs/ml\_features.md`](docs/ml_features.md).

## Preprocessing

All preprocessing is part of the scikit-learn `Pipeline`, so it is fitted on the training data only (no test-data leakage) and is saved inside `model.joblib`.

|Step|What we found / did|
|-|-|
|Missing values|3 columns of the original file have empty cells (`Teacher\_Quality`, `Parental\_Education\_Level`, `Distance\_from\_Home`), but none is used. 0 rows lost.|
|Duplicates|0 duplicate rows.|
|Impossible values|1 `Exam\_Score` was above 100 (a value of 101). It was **clipped to 100** instead of deleting the row. All features were inside their allowed ranges.|
|Numeric columns (5)|`StandardScaler`|
|Text column (`motivation\_level`)|`OneHotEncoder` (`handle\_unknown="ignore"`)|
|Split|80 % train (5285 rows) / 20 % test (1322 rows), `random\_state=42`|

## Models compared

|Model|Role|
|-|-|
|Linear Regression|Baseline|
|Random Forest Regressor (100 trees)|Stronger, more flexible model|

## Metrics

Measured on **unseen test students** (and on the training data, to check overfitting).

|Model|Data|MAE ↓|RMSE ↓|R² ↑|
|-|-|-|-|-|
|Linear Regression|train|1.30|2.49|0.60|
|**Linear Regression**|**test**|**1.24**|**2.22**|**0.65**|
|Random Forest|train|0.57|1.01|0.93|
|Random Forest|test|1.43|2.45|0.58|

**In plain words (final model, test set):**

* **MAE 1.24** — on average the prediction is off by about 1.24 points.
* **RMSE 2.22** — a typical error is about 2.22 points; it is larger than MAE because big misses count extra.
* **R² 0.65** — the model explains about 65 % of the differences between students' scores.
* For context, the scores of the test students vary by about 3.8 points.

## Final model: Linear Regression

The final model is chosen by the **lowest RMSE on the test set**: Linear Regression (2.22) beats Random Forest (2.45); it also has the lower MAE and the higher R².

The Random Forest **overfits**: R² is 0.93 on the training data but only 0.58 on the test data (a gap of 0.36). It memorised the training students. Linear Regression has similar scores on train and test (R² 0.60 vs 0.65), so it generalises. The simple model doing better suggests that the relationships in this data are close to a straight line, so extra flexibility does not help. It is also tiny and fast to load.

## Folder structure (my files)

```
student-performance-advisor/
├── data/raw/StudentPerformanceFactors.csv    # dataset
├── notebooks/01\_ml\_training.ipynb            # Steps 1-6: cleaning, training, evaluation, saving
├── artifacts/
│   ├── model.joblib                          # saved pipeline (preprocessing + model)
│   └── metrics.json                          # metrics, feature list, library versions, training date
├── tools/ml\_tool.py                          # predict\_performance(...)  <- the agent calls this
├── tests/test\_ml\_tool.py                     # pytest tests
├── docs/ml\_features.md                       # feature guide for the LLM tool description
└── requirements\_ml.txt                       # libraries needed by this part
```

## Using the tool

Run from the repo root:

```bash
python -c "from tools.ml\_tool import predict\_performance; print(predict\_performance(20, 85, 70, 1, 7, 'Medium'))"
```

Or in Python:

```python
from tools.ml\_tool import predict\_performance

result = predict\_performance(
    study\_hours\_per\_week=20,
    attendance\_percent=85,
    previous\_score=70,
    tutoring\_sessions=1,
    sleep\_hours=7,
    motivation\_level="Medium",
)
```

**Success**

```json
{"status": "success", "tool": "predict\_performance", "predicted\_score": 67.8, "scale": "0-100", "inputs": {"study\_hours\_per\_week": 20, "attendance\_percent": 85, "previous\_score": 70, "tutoring\_sessions": 1, "sleep\_hours": 7, "motivation\_level": "Medium"}}
```

**Error** (invalid input, here attendance above 100)

```json
{"status": "error", "tool": "predict\_performance", "error\_type": "invalid\_input", "message": "attendance\_percent must be between 0 and 100"}
```

Error types: `invalid\_input` (bad/missing value), `model\_not\_found` (`artifacts/model.joblib` missing), `model\_error` (the model failed). The function **never raises an exception**; it always returns a dictionary.

**What-if example** (two calls, everything equal except the study hours; attendance 70, previous score 60, 1 tutoring session, 7 h sleep, medium motivation):

|Study hours / week|Predicted score|
|-|-|
|4|59.7|
|8|60.8|

## Input validation rules

|Check|Rule|Result if it fails|
|-|-|-|
|All six arguments present|none may be missing or `None`|`invalid\_input` — "`<name>` is required ..."|
|Type|numbers only: no text (even `"85"`), no `True/False`, no lists|`invalid\_input`|
|Finite|no `NaN`, no infinity|`invalid\_input`|
|Range|inside the allowed range of the table above|`invalid\_input` — e.g. "attendance\_percent must be between 0 and 100"|
|Whole number|`tutoring\_sessions` must be a whole number (`2` or `2.0` is OK, `2.5` is not)|`invalid\_input`|
|Text|`motivation\_level` must be `Low`, `Medium` or `High` (case and spaces ignored)|`invalid\_input`|
|Extra arguments|unknown or additional arguments|`invalid\_input`|

The prediction is clipped to 0–100 so it always matches the declared scale.

## Run the tests

```bash
pip install pytest
pytest tests/
```

The tests cover a valid input, many invalid inputs (negative hours, attendance above 100 or below 0, text, `None`, `NaN`, missing/extra arguments), the exact error and success keys, repeated what-if calls, JSON serialization, loading the model only once, and that the tool's feature list matches the saved model.

## How to retrain

### On Google Colab (recommended — the saved model must match the library version you will use)

1. Open `notebooks/01\_ml\_training.ipynb` in Google Colab (*File → Upload notebook*, or open it from GitHub).
2. Click *Runtime → Run all*.
3. When asked, upload `StudentPerformanceFactors.csv`.
4. At the end, `ml\_artifacts.zip` is downloaded (`model.joblib` + `metrics.json`).
5. Unzip it and copy both files into the repo's `artifacts/` folder (replace the old ones).
6. Check the `sklearn\_version` in `artifacts/metrics.json` and install the same version locally: `pip install scikit-learn==<that version>`.
7. Run `pytest tests/`.

### Locally

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\\Scripts\\activate
pip install -r requirements\_ml.txt jupyter
jupyter notebook notebooks/01\_ml\_training.ipynb     # then Run All
```

The notebook creates `artifacts/model.joblib` and `artifacts/metrics.json` itself. `random\_state=42` is used everywhere, so the numbers are reproducible.

## Limitations and honest notes

* **The prediction is an estimate**, not a promise. On unseen students it is off by about 1.24 points on average, and the model explains about 65 % of the differences between students; the rest depends on things the model does not know.
* **Only six factors.** The model knows nothing about the course, the teacher, health or anything else that is not an input.
* **It only knows the range of its training data** (for example attendance 60 to 100, study hours 1 to 44). Values outside those ranges are accepted but are extrapolations and less reliable.
* **Predictions sit in a narrow band.** Most students in the dataset scored between 65 and 69 (average 67.2), and 90 % of the model's predictions on this dataset fall between 62.2 and 72.2. The model will not predict very low or very high scores.
* **Correlation, not proof of cause.** The what-if answers show what the model learned from past students; they do not guarantee that changing a habit will change the student's real result. `sleep\_hours` has almost no effect in this data (about -0.03 points per hour).
* **Dataset quality** was not the focus of the project; the dataset is a public Kaggle dataset used as is (after the cleaning above).
* The saved `model.joblib` only loads reliably with the **same scikit-learn version** that created it (stored in `metrics.json`).

## Contract changes

The agreed example signature was `predict\_performance(study\_hours\_per\_week, attendance\_percent, previous\_score, past\_failures, sleep\_hours)`. Because the dataset has no `past\_failures` column, the final contract is:

```python
predict\_performance(study\_hours\_per\_week: float, attendance\_percent: float,
                    previous\_score: float, tutoring\_sessions: int,
                    sleep\_hours: float, motivation\_level: str) -> dict
```

|Change|Reason|
|-|-|
|`past\_failures` → **`tutoring\_sessions`** (whole number 0–10)|The dataset has no failures column; tutoring sessions is the closest plain-words feature.|
|**New:** `motivation\_level` (`Low`/`Medium`/`High`)|A text feature a student can answer in one word; it gives the pipeline a real encoding step.|
|Unchanged|Function name, the other four arguments, the success/error JSON shape, `scale: "0-100"`.|

Impact: the agent must ask for **six** values instead of five. Test scenario 1 of the team document mentions a failed course; that detail is no longer used, so the agent should ask about tutoring sessions and motivation instead.

