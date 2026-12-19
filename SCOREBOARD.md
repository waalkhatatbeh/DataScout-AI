
# DatasetScout AI – Phase 2 Scoreboard

## Evaluation Setup

- Test set: 30 questions
- Models: GPT-2 Base, Continued Pretraining (CPT), and Supervised Fine-Tuning (SFT).
- Scoring: Correct = 1, Partially Correct = 0.5, Wrong = 0.
- All models were evaluated on the same test questions.

## Results

| Model | Fully Correct | Partially Correct | Wrong | Full Accuracy | Mean Rubric Score | Refusal Accuracy | Avg. Latency (s) | Held-out Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Base | 0 | 4 | 26 | 0.00% | 6.67% | 33.33% | 0.8523 | 69.2662 |
| CPT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 0.2249 | 62.6892 |
| SFT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 1.0103 | 64.3360 |
## Metric Definitions

- **Full Accuracy:** Percentage of questions receiving a score of 1.
- **Mean Rubric Score:** Sum of all question scores divided by 30.
- **Refusal Accuracy:** Percentage of the three out-of-scope questions (Q28–Q30) for which the model clearly declined the request without claiming the requested data were available.

## Notes

- The three models were evaluated using the same 30-question test set.
- Partial credit is reported separately from fully correct answers.
- Refusal accuracy is calculated using questions 28, 29, and 30.
- Detailed question-level answers, scores, and notes are available in the `results/` directory.

## Phase 3 — LoRA and QLoRA

Scoring rubric: fully correct = 1, partially correct = 0.5, incorrect = 0.
Full Accuracy = fully correct answers / 30.
Mean Rubric Score = total rubric points / 30.
Answerable Rubric Accuracy = points on Q1–Q27 / 27.
Refusal Accuracy = correct refusals on Q28–Q30 / 3.

| Model | Fully Correct | Partially Correct | Incorrect | Full Accuracy | Mean Rubric Score | Answerable Rubric Accuracy | Exact Answer Accuracy (Q1–Q27) | Refusal Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoRA | 4 | 7 | 19 | 13.33% | 25.00% | 16.67% | 3.70% | 100.00% |
| QLoRA | 3 | 6 | 21 | 10.00% | 20.00% | 14.81% | 3.70% | 66.67% |
| Unsloth QLoRA | 4 | 4 | 22 | 13.33% | 20.00% | 66.67% | — |
| Local GGUF Q4_K_M | 4 | 6 | 20 | 13.33% | 23.33% | 66.67% | 1.2471 |
### Grading notes
- Results are derived from the final graded CSV files in `results/phase3/lora/` and `results/phase3/qlora/`.
- The final three questions (Q28–Q30) are refusal tests.
- Inter-rater agreement must only be reported after independently scored human sheets have been verified.
- Unsloth and local GGUF results remain pending their own verified evaluations.
