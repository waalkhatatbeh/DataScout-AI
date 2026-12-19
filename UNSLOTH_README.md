# Phase 3 - QLoRA with Unsloth

## Training Configuration

- Base Model: Qwen/Qwen3-1.7B
- Quantization: 4-bit NF4
- Compute Dtype: FP16
- Training Samples: 270
- Validation Samples: 30
- LoRA Rank: 16
- LoRA Alpha: 32
- LoRA Dropout: 0.05
- Learning Rate: 2e-4
- Warmup Steps: 6
- Effective Batch Size: 16
- Maximum Sequence Length: 512
- Epochs: 3
- Training Steps: 51
- Seed: 42
- Assistant-only Loss: Enabled
- Thinking Mode: Disabled
- GPU: Tesla T4

## Software Environment

- Unsloth: `2026.12.6`
- Transformers: `5.18.0`
- PyTorch: `2.11.0+cu130`
- Triton: `3.6.0`
- PEFT: `0.21.2`
- TRL: `1.19.0`
- Bitsandbytes: `0.51.0`
- Accelerate: `1.15.0`
- Datasets: `4.8.5`

Full package versions are recorded in `results/phase3/unsloth_environment.txt`.

## Training Results

| Metric | Value |
|---|---:|
| Trainable Parameters | 17,432,576 |
| Peak GPU Memory (GiB) | 2.900 |
| Training Time (seconds) | 98.64 |
| Adapter Folder Size (MiB) | 77.46 |
| Best Validation Loss | 1.998946 |

## Memory Estimation

- Estimated Memory: approximately 1.06 GiB
- Measured Peak Memory: 2.900 GiB
- Difference: approximately 1.84 GiB

The theoretical estimate excludes activations,
quantization metadata, unquantized layers,
and additional runtime overhead.

## Experimental Notes

- A 60-step smoke test was completed before training.
- Initial adapter weights were restored before the full run.
- The smoke test may have warmed up the runtime.
- PyTorch attention was used due to xFormers incompatibility.
- Unsloth excluded some modules from quantization.
- The complete adapter folder size includes tokenizer
  and configuration files.

## Evaluation

We used greedy decoding with a limit of 100 new tokens on the same 30
held-out questions as in Phase 2. Two graders scored answers as correct
(1), partially correct (0.5), or incorrect (0).

| Final grade | Questions |
|---|---:|
| Correct | 4 |
| Partially correct | 4 |
| Incorrect | 22 |

Full accuracy counts only answers that earned 1 point. The mean rubric
score includes partial credit. Refusal accuracy measures correct refusals
on Q28–Q30. The model correctly declined Q28 and Q29 but recommended
an audio dataset outside the collection for Q30.

### Grader agreement

Toqa and Waqar’s updated Unsloth grading sheets match on **27/30 questions (90%)**, including three jointly graded answers (Q4, Q14 and Q27).

The two sheets cover the same 30 questions and model outputs. We compared scores numerically, so 0 and 0.0 count as equal. Q4, Q14 and Q27 changed between runs and received joint scores of 0, 0.5 and 0 respectively. On the 27 independently scored answers, 24 grades matched (88.89%). The final scores for the three differences were 1 on Q1 and 0 on Q20 and Q23.

## Comparison with Standard QLoRA

Both runs used Qwen3-1.7B, 270 training examples, 30 validation examples,
three epochs, an effective batch size of 16 and a learning rate of 2e-4.

| Metric | Standard QLoRA | QLoRA with Unsloth |
|---|---:|---:|
| Trainable parameters | 17,432,576 | 17,432,576 |
| Recorded training steps | 51 | 51 |
| Training time (s) | 231.91 | 98.64 |
| Peak allocated GPU memory (GiB) | 3.769 | 2.900 |
| Adapter folder size (MiB) | 77.45 | 77.46 |
| Best validation loss | 2.252475 | 1.998946 |
| Full accuracy | 3/30 (10.00%) | 4/30 (13.33%) |
| Mean rubric score | 6/30 (20.00%) | 6/30 (20.00%) |
| Refusal accuracy | 2/3 (66.67%) | 2/3 (66.67%) |

In these runs, Unsloth reduced training time by 133.27 seconds (57.47%)
and peak allocated GPU memory by 0.869 GiB (23.06%). Both scripts
measured wall-clock time with CUDA synchronization and reset peak
memory statistics before training.

**Training steps.** Standard QLoRA logged 48 successful optimizer updates
and 3 skipped updates. Unsloth recorded 51 steps via
`trainer.state.global_step` without a separate count of skipped updates.
We therefore compare total run times. The logs cannot establish whether
both runs completed the same number of successful optimizer updates.

**Answer quality.** Unsloth earned half a point more on Q1 and Q8 and
half a point less on Q4 and Q18. These changes cancelled out. The gain
in full accuracy amounts to one additional fully correct answer on a
30-question test, so the results provide limited evidence of a quality
improvement despite the lower validation loss.
