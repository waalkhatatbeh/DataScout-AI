# DataScout AI — Phase 2 and Phase 3 Scoreboard

## Evaluation Setup

- Test set: 30 questions per model.
- Scoring: Fully correct = 1, partially correct = 0.5, incorrect = 0.
- Full Accuracy = fully correct answers / 30.
- Mean Rubric Score = total rubric points / 30.
- Refusal Accuracy = correct refusals on questions 28–30 / 3.

## Phase 2 Results

| Model | Fully Correct | Partially Correct | Wrong | Full Accuracy | Mean Rubric Score | Refusal Accuracy | Avg. Latency (s) | Held-out Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Base | 0 | 4 | 26 | 0.00% | 6.67% | 33.33% | 0.8523 | 69.2662 |
| CPT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 0.2249 | 62.6892 |
| SFT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 1.0103 | 64.3360 |

## Phase 3 — LoRA and QLoRA Results

| Model | Fully Correct | Partially Correct | Wrong | Full Accuracy | Mean Rubric Score | Refusal Accuracy | Avg. Latency (s) | Best Validation Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoRA | 4 | 7 | 19 | 13.33% | 25.00% | 100.00% | 3.5825 | 2.2167 |
| QLoRA | 3 | 6 | 21 | 10.00% | 20.00% | 66.67% | 4.7284 | 2.2525 |

## Metric Definitions and Notes

- Full Accuracy counts only answers receiving a score of 1, divided by all 30 questions.
- Mean Rubric Score includes partial credit and divides the total score by 30.
- Refusal Accuracy evaluates only the three out-of-scope refusal questions (Q28–Q30).
- LoRA and QLoRA results are based on the graded answer CSV files.
- Independent human inter-rater agreement must be reported only after verifying both graders' independent original score sheets.
- Phase 3 baseline, Unsloth, and local GGUF rows are pending their corresponding verified evaluations; they are not fabricated here.
