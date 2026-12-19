# DatasetScout AI | Evaluation scoreboard

## Phases 2 and 3

All nine runs use the same 30 test questions. Phase 2 scores are reproduced from the original scoreboard without rescoring.

| Phase | Model | Method | Full accuracy | Refusal accuracy | Mean rubric score | Peak GPU (GiB) | Training time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| 2 | GPT-2 Base | No training | 0.00% | 33.33% | 6.67% | — | — |
| 2 | GPT-2 CPT | Full fine-tuning (CPT) | 0.00% | 0.00% | 8.33% | not recorded | not recorded |
| 2 | GPT-2 SFT | Full fine-tuning (CPT + SFT) | 0.00% | 0.00% | 8.33% | not recorded | not recorded |
| 3 | Qwen3-1.7B | Zero-shot | 0.00% | 0.00% | 13.33% | — | — |
| 3 | Qwen3-1.7B | 3-shot | 10.00% | 33.33% | 18.33% | — | — |
| 3 | Qwen3-1.7B + SFT | LoRA (16-bit base) | 13.33% | 100.00% | 25.00% | 4.439 | 190.38 |
| 3 | Qwen3-1.7B + SFT | QLoRA (4-bit base) | 10.00% | 66.67% | 20.00% | 3.769 | 231.91 |
| 3 | Qwen3-1.7B + SFT | QLoRA with Unsloth | 13.33% | 66.67% | 20.00% | 2.900 | 98.64 |
| 3 | Qwen3-1.7B LoRA GGUF | Local deployment (Q4_K_M) | 13.33% | 66.67% | 23.33% | — | — |

- **Full accuracy** counts answers awarded 1 point. **Mean rubric score** divides total points by 30, including half credit.
- **Phase 3 refusal accuracy** counts full-credit refusals on Q28–Q30. Zero-shot Q29 earned 0.5 for declining access without explaining the catalog limitation. This contributes to the mean score only.
- A dash indicates no separate training run. The original Phase 2 scoreboard did not record GPU memory or training time.

## Phase 3 grading breakdown

| Method | Correct | Partial | Wrong | Points / 30 | Correct refusals / 3 |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 0 | 8 | 22 | 4 | 0 |
| 3-shot | 3 | 5 | 22 | 5.5 | 1 |
| LoRA (16-bit base) | 4 | 7 | 19 | 7.5 | 3 |
| QLoRA (4-bit base) | 3 | 6 | 21 | 6 | 2 |
| QLoRA with Unsloth | 4 | 4 | 22 | 6 | 2 |
| Local deployment (Q4_K_M) | 4 | 6 | 20 | 7 | 2 |

## Grading records

The [Phase 3 results](results/phase3/) contain question-level scores. LoRA and QLoRA use the graded versions matching the cost table and evaluation summaries. See the [Unsloth grades](results/phase3/unsloth_results.csv) and [error analysis](results/phase3/ERROR_ANALYSIS.md).

Toqa and Waqar’s updated Unsloth grading sheets match on **27/30 questions (90%)**, including three jointly graded answers (Q4, Q14 and Q27). The other 27 answers had 24 independent matches (88.89%). The sheets differed on Q1, Q20 and Q23.

The two saved local Q4 grading sheets agreed on 28/30 (93.33%). Reconstructed agreement was 26/30 (86.67%) for zero-shot and 27/30 (90.00%) for 3-shot. LoRA and QLoRA agreement figures remain provisional. See [grading records](results/phase3/grading/GRADER_AGREEMENT.md) for sources and limitations.

## Original Phase 2 results

| Model | Fully Correct | Partially Correct | Wrong | Full Accuracy | Mean Rubric Score | Refusal Accuracy | Avg. Latency (s) | Held-out Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Base | 0 | 4 | 26 | 0.00% | 6.67% | 33.33% | 0.8523 | 69.2662 |
| CPT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 0.2249 | 62.6892 |
| SFT | 0 | 5 | 25 | 0.00% | 8.33% | 0.00% | 1.0103 | 64.3360 |
