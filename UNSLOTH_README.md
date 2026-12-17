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

- Test Questions: 30
- Decoding: Greedy
- Maximum New Tokens: 100
- Accuracy: Pending grading
- Refusal Accuracy: Pending grading

## Comparison with Standard QLoRA

Pending Task 2 results and verification of matching
training settings and measurement conditions.
