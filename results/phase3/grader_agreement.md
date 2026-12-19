
# Phase 3 — Manual Grader Agreement

## 1. Evaluation Method

Two graders independently evaluated the same 30 test questions
for each model using the rubric:
- 1.0: Fully correct
- 0.5: Partially correct
- 0.0: Incorrect

Agreement was calculated by comparing the two graders'
original scores before resolving disagreements.

## 2. Grader Agreement Results

| Model | Total Questions | Agreements | Disagreements | Agreement Rate |
|---|---:|---:|---:|---:|
| LoRA | 30 | 22 | 8 | 73.33% |
| QLoRA | 30 | 21 | 9 | 70.00% |
| Overall | 60 | 43 | 17 | 71.67% |

## 3. Disputed Questions

### LoRA
Q1, Q14, Q17, Q19, Q20, Q22, Q23, Q27

### QLoRA
Q4, Q5, Q14, Q15, Q17, Q19, Q20, Q23, Q27

## 4. Final Resolution

All 17 disagreements were reviewed and final scores
were selected after comparing the model answers against
the expected answers and applying the grading rubric.

The final agreed scores were used in the updated
LoRA and QLoRA evaluation files.

## 5. Final Evaluation Results

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Accuracy | 16.67% | 14.81% |
| Refusal Accuracy | 100% | 66.67% |
| Answerable Score | 4.5/27 | 4/27 |
| Fully Correct | 4 | 3 |
| Partially Correct | 7 | 6 |
| Incorrect | 19 | 21 |

## 6. Conclusion

The overall raw agreement between the two graders
was 71.67%. LoRA achieved slightly higher agreement
than QLoRA.

The disagreements were resolved through manual review,
and the final scores were incorporated into the
corresponding evaluation results.
