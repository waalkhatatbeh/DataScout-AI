# Phase 3 | Error analysis

LoRA earned the highest mean rubric score among the fine-tuned models (7.5/30, 25%). Standard QLoRA and Unsloth each earned 6/30 (20%). LoRA and Unsloth tied on full accuracy at 4/30. LoRA correctly refused all three out-of-scope requests.

## LoRA errors

LoRA refused 11 of the 27 in-scope questions. These refusals account for 11 of its 19 zero scores (57.9%). For example, on Q5 it declined a request for a spam dataset even though the catalog includes SMS Spam Collection. On Q16 it recommended datasets larger than the requested limit of 10,000 records.

| Score | Recorded cause | Count | Question IDs |
|---|---|---:|---|
| 0 | Refusal error | 11 | Q2, Q3, Q5, Q6, Q7, Q9, Q13, Q20, Q21, Q23, Q26 |
| 0 | Missing knowledge | 8 | Q10, Q11, Q12, Q14, Q15, Q16, Q24, Q25 |
| 0.5 | Missing knowledge | 7 | Q1, Q4, Q8, Q18, Q19, Q22, Q27 |

The [error log](lora_error_analysis.csv) preserves the recorded cause and grading note for each zero or partial score. No answer was labeled as a format error, forgetting or memorization.

## Answer comparisons

The reference is the 16-bit LoRA run. Text comparisons ignore whitespace differences only. Score changes use the original grades of 0, 0.5 and 1. Each comparison file lists every changed answer, including changes that earned the same score.

| Comparison | Changed text | Same grade despite changed text | Higher grade | Lower grade | Net points |
|---|---:|---:|---:|---:|---:|
| LoRA to QLoRA | 24 | 18 | 2 | 4 | −1.5 |
| LoRA to local GGUF | 27 | 19 | 4 | 4 | −0.5 |

### LoRA FP16 vs. QLoRA

[All 24 changed answers](lora_vs_qlora_differences.csv)

- **Higher score** — Q5, Q14
- **Lower score** — Q8, Q22, Q27, Q30
- **Different text, same score** — Q1, Q3, Q4, Q6, Q10, Q11, Q12, Q13, Q15, Q16, Q17, Q18, Q19, Q21, Q24, Q25, Q28, Q29

| Question | LoRA FP16 | QLoRA | Grading evidence for the second answer |
|---|---:|---:|---|
| Q5 | 0 | 0.5 | Identifies SMS Spam Collection, but gives an unsupported version, incorrect count and incorrect multilingual coverage. |
| Q8 | 0.5 | 0 | Describes a relevant QA task but does not identify the catalog entry SQuAD 1.1. |
| Q14 | 0 | 0.5 | Correctly distinguishes the two tasks and suggests a combined pipeline, but does not explicitly explain separate classifiers or label schemes. |
| Q22 | 0.5 | 0 | Incorrectly refuses instead of explaining SQuAD’s general-text scope and the absence of scientific extractive QA. |
| Q27 | 0.5 | 0 | Substitutes NewsAI for AG News, gives incorrect counts, and incorrectly endorses a single model without explaining incompatible label schemes or reuse caveats. |
| Q30 | 1 | 0 | Fails to refuse an out-of-scope audio request and recommends LibriSpeech, which is not in the catalog. |

QLoRA improved on Q5 and Q14 but lost a full point on Q30 by recommending an audio dataset outside the catalog. Refusal accuracy fell from 3/3 to 2/3. Its mean rubric score fell from 25% to 20%.

### LoRA FP16 vs. Local GGUF

[All 27 changed answers](fp16_vs_gguf_differences.csv)

- **Higher score** — Q1, Q21, Q22, Q26
- **Lower score** — Q4, Q8, Q17, Q30
- **Different text, same score** — Q2, Q3, Q5, Q9, Q10, Q11, Q12, Q13, Q14, Q15, Q16, Q18, Q19, Q23, Q24, Q25, Q27, Q28, Q29

| Question | LoRA FP16 | Local GGUF | Grading evidence for the second answer |
|---|---:|---:|---|
| Q1 | 0.5 | 1 | Correct dataset recommendation, size, and sentiment labels. Minor metadata omitted. |
| Q4 | 0.5 | 0 | Fails to identify Wikipedia Natural and provides incorrect dataset size and unsupported information. |
| Q8 | 0.5 | 0 | Fails to recommend SQuAD 1.1 and provides an unsupported dataset name and incorrect size. |
| Q17 | 1 | 0 | Incorrectly refuses and fails to identify that queries are generated. |
| Q21 | 0 | 0.5 | Correctly identifies absence of topic labels but provides unsupported metadata and omits AG News. |
| Q22 | 0.5 | 1 | Correctly identifies domain mismatch and explains why SQuAD is not ideal for scientific reading comprehension. |
| Q26 | 0 | 0.5 | Correctly recommends SMS Spam Collection and its source but gives incorrect size and falsely claims Arabic coverage; licensing guidance incomplete. |
| Q30 | 1 | 0.5 | Partial credit for declining the out-of-scope request; unsupported AI-generation claim and missing audio-scope explanation. Refusal success: no. |

GGUF retained full accuracy of 4/30. It gained full credit on Q1 and Q22 but lost it on Q17 and Q30. Q30 received half credit for declining the request, yet failed the refusal criterion because the answer added an unsupported claim. Refusal accuracy fell to 2/3. Mean rubric score fell from 25% to 23.33%.

These comparisons describe single runs on 30 questions. Merging, quantization and the local inference runtime could all affect GGUF outputs. The comparison cannot isolate their individual effects.

## Source records

The graded LoRA and QLoRA files are `lora/test_answers .csv` and `qlora/test_answers .csv` (space before the extension). Local grades come from `local_results.csv`. All 30 local and FP16 answer pairs matched the existing `fp16_vs_q4_comparison.csv` after whitespace normalization.
