---
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- qlora
- datascout
- dataset-recommendation
---

# DataScout AI — QLORA

## Model Description

Parameter-efficient fine-tuning of Qwen3-1.7B
for dataset recommendation and question answering.

Developed by NeuraLabTeam for Phase 3.

## Training Configuration

- Base model: Qwen/Qwen3-1.7B
- Method: QLORA
- Quantization: 4-bit NF4, FP16 compute, no double quantization
- Training examples: 270
- Validation examples: 30
- Seed: 42
- Epochs: 3
- Learning rate: 2e-4
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Target modules: all-linear
- Micro batch size: 2
- Gradient accumulation: 8
- Effective batch size: 16
- Maximum sequence length: 512
- Assistant-only loss: enabled
- GPU: Tesla T4
- Thinking mode: disabled

## Training Results

| Metric | Value |
|---|---:|
| Trainable parameters | 17,432,576 |
| Best validation loss | 2.2525 |
| Best checkpoint step | 51 |
| Training time (seconds) | 231.91 |
| Peak GPU memory (GiB) | 3.7690 |
| Adapter folder size (MiB) | 77.45 |
| Attempted updates | 51 |
| Successful updates | 48 |
| Skipped updates | 3 |

## Evaluation

- Test questions: 30
- Decoding: greedy
- Maximum new tokens: 100
- Average latency: 4.7284 seconds
- Average tokens per second: 10.4393
- Full accuracy: 10.00% (3/30)
- Mean rubric score: 20.00% (6/30)
- Refusal accuracy: 66.67% (2/3)
- Correct / partial / wrong: 3 / 6 / 21

## Limitations

The model may produce incorrect dataset information,
unsupported recommendations, or inappropriate refusals.

Three optimizer updates were skipped during FP16 training.
Potential semantic overlap between training and test
questions requires further review.

## Intended Use

Academic research and dataset recommendation assistance.
Dataset information should be verified against original sources.

## Repository

https://github.com/waalkhatatbeh/DataScout-AI
