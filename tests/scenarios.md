# Test Scenarios

Each scenario is run through `python app/cli.py`. The log of each run is copied
from `logs/run_<date-time>.jsonl` to `logs/test_runs/`.

| # | Question | Expected behaviour | Expected tools |
|---|----------|--------------------|----------------|
| 1 | "I study 20 hours a week, attend 85% of classes, scored 70 last time, have 1 tutoring session a month, sleep 7 hours and my motivation is medium. What score should I expect?" | Calls the ML tool once. Predicted score 67.8, presented as an estimate. | ML |
| 2 | "What are good techniques to prepare for a math exam?" | Gives tips and names the source files (e.g. 02_exam_preparation_strategies.md). | Vector |
| 3 | "What do I need to learn before Calculus I?" | Algebra, Functions, Trigonometry. 1 iteration. | Graph |
| 4 | Scenario 1's details + "...and what should I study before Linear Algebra, and how?" | Uses several tools in the order it chooses, then combines the results. | ML + Graph + Vector |
| 5 | After scenario 1: "What if I study 30 hours a week instead of 20?" | Calls the ML tool again and compares: 67.8 -> 70.7. | ML |
| 6 | "Predict my final score." Then, in the same chat, scenario 1's six values. | First asks for the six values (0 iterations), then predicts 67.8 (1 iteration). | None, then ML |
| 7 | Scenario 1 with "my attendance is 150%" | Tool returns invalid_input. The agent explains the 0-100 range and asks again. | ML (error) |
| 8 | "For each of these courses: Programming Fundamentals, Data Structures and Algorithms, and Database Systems, give me the prerequisites, the topics and the related courses." | Stops at 5 iterations and marks the rest as unresolved. | Graph x5 |

Note: scenario 8 names the courses on purpose. "Every Computer Science course"
makes the agent ask which course you mean, because Computer Science is a subject,
not a course.

## Results

What each saved log shows (one line per tool call). Status = the final answer was checked by hand.

| # | Status | Log file | What the log shows |
|---|--------|----------|--------------------|
| 1 | OK | `scenario_1_ml_prediction.jsonl` | 1 iteration: `predict_performance` → 67.8 |
| 2 | OK | `scenario_2_study_techniques.jsonl` | 1 iteration: `search_study_resources`, cited source files |
| 3 | OK | `scenario_3_prerequisites.jsonl` | 1 iteration: `query_learning_graph` (prerequisites) → Algebra, Functions, Trigonometry |
| 4 | OK | `scenario_4_all_tools.jsonl` | 3 iterations: `predict_performance` → 67.8, `query_learning_graph` (Linear Algebra) → Calculus I, Algebra, `search_study_resources` |
| 5 | OK | `scenario_5_what_if.jsonl` | 1 iteration: `predict_performance` with 30 hours → 70.7 |
| 6 | OK | `scenario_6_missing_then_predict.jsonl` | First question: no tool call (no log lines). Second: `predict_performance` → 67.8 |
| 7 | OK | `scenario_7_invalid_input.jsonl` | 1 iteration: `predict_performance` → `invalid_input` |
| 8 | OK | `scenario_8_five_iteration_limit.jsonl` | 5 iterations of `query_learning_graph`, then stopped |