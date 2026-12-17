# DatasetScout AI – Scoreboard

## Phase 2 evaluation setup

- Test set: 30 questions
- Models: GPT-2 Base, Continued Pretraining (CPT), and Supervised Fine-Tuning (SFT).
- Scoring: Correct = 1, Partially Correct = 0.5, Wrong = 0.
- All models were evaluated on the same test questions.

## Phase 2 results

| Model | Fully Correct | Partially Correct | Wrong | Full Accuracy | Mean Rubric Score | Refusal Accuracy | Avg. Latency (s) | Held-out Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Base | 0 | 4 | 26 | 0.00% | 6.67% | 33.33% | 0.8523 | 69.2662 |
| CPT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 0.2249 | 62.6892 |
| SFT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 1.0103 | 64.3360 |
## Metric Definitions

- **Full Accuracy:** Percentage of questions receiving a score of 1.
- **Mean Rubric Score:** Sum of all question scores divided by 30.
- **Refusal Accuracy:** Percentage of the three out-of-scope questions (Q28–Q30) for which the model clearly declined the request without claiming the requested data were available.

## Phase 2 notes

- The three models were evaluated using the same 30-question test set.
- Partial credit is reported separately from fully correct answers.
- Refusal accuracy is calculated using questions 28, 29, and 30.
- Detailed question-level answers, scores, and notes are available in the `results/` directory.

## Phase 3 – QLoRA with Unsloth

| Model | Method | Full accuracy | Refusal accuracy | Mean rubric score | Peak GPU memory | Training time |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B + SFT | QLoRA with Unsloth | 13.33% | 66.67% | 20.00% | 2.90 GiB | 98.64 s |

The model earned 6/30 points across 4 correct, 4 partially correct and 22 incorrect answers. It correctly declined Q28 and Q29 but missed Q30.

The graders independently agreed on 24 of 27 unchanged answers (88.89%). After joint decisions on Q4, Q14 and Q27, the updated sheets matched on 27 of 30 (90%). The graders then resolved Q1, Q20 and Q23.

[Graded answers](results/phase3/unsloth_results.csv) · [Evaluation metrics](results/phase3/unsloth_evaluation_results.json) · [Training costs](results/phase3/unsloth_cost.csv) · [Training and comparison](UNSLOTH_README.md)
