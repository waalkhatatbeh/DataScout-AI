---
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- datascout
- dataset-recommendation
---

# DataScout AI — LORA

## Model Description

Parameter-efficient fine-tuning of Qwen3-1.7B
for dataset recommendation and question answering.

Developed by NeuraLabTeam for Phase 3.

## Training Configuration

- Base model: Qwen/Qwen3-1.7B
- Method: LORA
- Quantization: FP16 base model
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
| Best validation loss | 2.2167 |
| Best checkpoint step | 51 |
| Training time (seconds) | 190.38 |
| Peak GPU memory (GiB) | 4.4386 |
| Adapter folder size (MiB) | 77.45 |
| Attempted updates | 51 |
| Successful updates | 48 |
| Skipped updates | 3 |

## Evaluation

- Test questions: 30
- Decoding: greedy
- Maximum new tokens: 100
- Average latency: 3.5825 seconds
- Average tokens per second: 13.1464
- Full accuracy: 13.33% (4/30)
- Mean rubric score: 25.00% (7.5/30)
- Refusal accuracy: 100.00% (3/3)
- Correct / partial / wrong: 4 / 7 / 19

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
