# Phase 3 — Inter-rater Agreement

## Grading Method

Answers were graded using the same rubric as Phase 2: 1 for correct, 0.5 for partially correct, and 0 for incorrect. Agreement is calculated before resolving disagreements.

## Initial Agreement

| Model | Graders | Agreements | Disagreements | Agreement |
|---|---|---:|---:|---:|
| Zero-shot | Ghena and Waqar | 26/30 | 4 | 86.67% |
| Few-shot (3-shot) | Ghena and Waqar | 27/30 | 3 | 90.00% |
| Overall baseline | Ghena and Waqar | 53/60 | 7 | 88.33% |
| Local Q4_K_M | Ghena and Toqa | 28/30 | 2 | 93.33% |

## Evidence and limitations

- **Baseline.** The reconstructed records show differences on Q1, Q5, Q8 and Q22 for zero-shot and Q1, Q15 and Q20 for 3-shot. Waqar's original sheet is available. Ghena's baseline scores were reconstructed from the recorded disagreements.
- **Local Q4.** We matched question IDs, prompts, reference answers and model outputs across all 30 rows of `Q4_Grading_Toqa_revised.xlsx`, `Q4_Grading_Ghena_Completed.xlsx` and [local results](../local_results.csv), ignoring whitespace differences. The two saved sheets agree on 28 scores. This check measures agreement between saved versions. It cannot establish when revisions occurred. Grading was AI-assisted.

| Question | Toqa | Ghena | Final |
|---|---:|---:|---:|
| Q20 | 0 | 0.5 | 0 |
| Q30 | 1 | 0 | 0.5 |

## Unsloth

The graders agreed on 24 of 27 independently graded answers (88.89%). Q4, Q14 and Q27 had changed between runs and received joint scores. Including those three decisions gives 27/30 matching scores (90%) before the remaining differences on Q1, Q20 and Q23 were resolved.

## Standard LoRA and QLoRA

The archived grading summary reports **provisional** agreement of 22/30 (73.33%) for LoRA and 21/30 (70.00%) for QLoRA. The original independent score pairs were unavailable for verification. These figures are separate from the final model scores.
