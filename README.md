# DatasetScout AI

DatasetScout AI is a dataset recommendation and question-answering assistant designed to help users discover relevant datasets based on their requirements.

[Scoreboard](SCOREBOARD.md) · [Training costs](results/phase3/cost_comparison.csv) · [Unsloth experiment](UNSLOTH_README.md)

## Setup

Run the commands from a writable checkout of the repository root. Use an isolated Python environment for each training stack. Install CUDA-compatible PyTorch, Transformers, Accelerate, PEFT, datasets, pandas, NumPy, PyYAML, scikit-learn, requests, tqdm and Matplotlib. QLoRA also needs bitsandbytes. The Unsloth environment is documented separately below. Private checkpoints require Hugging Face read access.

Use fresh output directories. Generation scripts write ungraded predictions. Preserve the committed scores and grade new runs separately.

## Phase 1 — Dataset catalog and test questions

The catalog covers nine English-language text datasets. The [30 test questions](tests/test_questions.csv) include dataset selection, task suitability and three out-of-scope requests. We reused the same test set in Phases 2 and 3.

## Phase 2 — GPT-2 adaptation

This project explores the adaptation of GPT-2 Small for dataset-related question answering through Continued Pretraining (CPT) and Supervised Fine-Tuning (SFT).

Phase 2 focuses on training, evaluating, and comparing three model versions:
- GPT-2 Base
- Continued Pretrained Model (CPT)
- Supervised Fine-Tuned Model (SFT)

## Training Pipeline

The training process follows this sequence:

GPT-2 Small → CPT → Best CPT Checkpoint → SFT

The SFT model was initialized from the best CPT checkpoint rather than the original GPT-2 model.

### 1. Continued Pretraining (CPT)

- Base model: GPT-2 Small (`openai-community/gpt2`)
- Training epochs: 2
- Sequence length: 512
- Learning rate: 5e-5
- Batch size: 2
- Gradient accumulation steps: 4
- Random seed: 42
- GPU: NVIDIA Tesla T4

Best CPT validation results:
- Validation loss: 3.9215
- Validation perplexity: 50.4783

### 2. Supervised Fine-Tuning (SFT)

The SFT stage used 300 question-answer pairs and started from the best CPT checkpoint.

- Training epochs: 3
- Effective batch size: 16
- Maximum sequence length: 512
- Training objective: Answer-only loss

## Evaluation

All three model versions were evaluated using the same held-out test set of 30 questions.

Scoring system:
- Correct: 1
- Partially correct: 0.5
- Wrong: 0

Evaluation included:
- Full accuracy
- Mean rubric score
- Refusal accuracy
- Question-level error analysis

See [SCOREBOARD.md](SCOREBOARD.md) for the evaluation results.

## Repository Structure

The repository includes the project configuration, test questions, evaluation results, and training-related files.

- `results/`: Model evaluation results for BASE, CPT, and SFT.
- `tests/`: Held-out test questions.
- `README.md`: Project documentation.
- `SCOREBOARD.md`: Evaluation summary.
- `config.yaml`: Training configuration.

## Results

Detailed predictions, expected answers, scores, and evaluation notes for each model are available in the `results/` directory.

## Team

NeuraLabTeam

## Model Checkpoints

The project uses three GPT-2 Small model versions:

- **Base:** `gpt2` (original pretrained model).
- **CPT:** `NeuraLabTeam/cpt-model` — [Hugging Face CPT Model](https://huggingface.co/NeuraLabTeam/cpt-model).
- **SFT:** `NeuraLabTeam/sft-model` — [Hugging Face SFT Model](https://huggingface.co/NeuraLabTeam/sft-model).

Model checkpoints are hosted on Hugging Face rather than committed to GitHub. Access to private repositories requires authorization.

### Reproduce Phase 2

To evaluate the published checkpoints, run the following command in a fresh environment with access to the team models. The script loads GPT-2, CPT and SFT and writes three prediction files.

```bash
python score.py tests/test_questions.csv ../phase2_predictions
```

To retrain, use a separate working copy. The CPT script writes checkpoints and training history into its own directory.

1. Run the preparation cells in `datascoutai-cpt version1.ipynb` through the train/validation CSV export. On Kaggle, enable internet for the data downloads and attach the catalog metadata text files under `/kaggle/input`. The notebook produces `cpt_train.csv` and `cpt_val.csv` under `/kaggle/working/datascout_cpt/`.
2. Copy those two CSVs into `data/cpt/` in the working copy. Both need a `text` column. The original CSVs are external inputs. The [CPT configuration](training/CPT/config.yaml) was reconstructed from the training notes and notebook. Its data paths are relative to `training/CPT/`.
3. Run CPT, then use the local best checkpoint for SFT. The following Bash commands override the original Kaggle paths. The prepared JSONL retains all 300 question and answer pairs used by the SFT reader.

```bash
python training/CPT/train_cpt.py
export CPT_CHECKPOINT="$PWD/training/CPT/best_checkpoint"
export SFT_DATA="$PWD/data/sft_pairs_messages.jsonl"
export SFT_OUTPUT="$PWD/../datascout_sft_run"
python training/SFT/train_sft.py
export SFT_CHECKPOINT="$SFT_OUTPUT/sft_checkpoint"
python score.py tests/test_questions.csv ../phase2_retrained_predictions
```

See the [CPT notes](training/CPT/README.md) and [SFT notes](training/SFT/README.md). The original training scripts and notebooks remain in place.

---

## Phase 3 — LoRA, QLoRA and Local Deployment

Phase 3 extends the project by adapting a larger
instruction-tuned language model using parameter-efficient
fine-tuning methods.

### Model Selection

- Model: Qwen/Qwen3-1.7B
- Parameters: 1.7B
- Model source: Hugging Face
- Language support: Multilingual

Qwen3 was selected for its multilingual capabilities,
manageable model size, and suitability for the planned
LoRA, QLoRA, and local deployment experiments.

### Task 1 — Baseline Evaluation

Baseline inference was performed before fine-tuning
using two prompting strategies:

- Zero-shot prompting.
- Few-shot prompting with three fixed examples.

Generated predictions are available in `results/phase3/`.

Both baseline files contain grades for all 30 questions. [Zero-shot](results/phase3/zero_shot_results.csv) earned 4/30 rubric points and [3-shot](results/phase3/few_shot_results.csv) earned 5.5/30. See the [scoreboard](SCOREBOARD.md) for full accuracy, refusal accuracy and the grading rules.

### Baseline environment

| Setting | Value |
|---|---|
| Platform | Kaggle |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 14.56 GiB |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| Precision | FP16 |
| Thinking mode | Disabled |
| Random seed | 42 |
| Decoding | Greedy |
| Maximum new tokens | 100 |
| Test questions | 30 |

### Data Preparation

The original Phase 2 SFT dataset was reused.

- Total SFT pairs: 300
- Training samples: 270
- Validation samples: 30
- Held-out test questions: 30
- Exact train-test question overlap: 0
- Few-shot example IDs: 191, 202, 149

The training-validation split is fixed and shared
across the Phase 3 training experiments.

### Phase 3 Files

| File | Description |
|---|---|
| `config.yaml` | Shared experiment configuration |
| `src/data_utils.py` | Data preparation and validation |
| `src/model_utils.py` | Model loading and inference |
| `src/phase3_score.py` | Baseline evaluation |
| `data/sft_pairs_messages.jsonl` | Prepared SFT dataset |
| `notebooks/phase3_baseline.ipynb` | Baseline experiment notebook |
| `results/phase3/split_ids.json` | Fixed training-validation split |
| `results/phase3/few_shot_examples.json` | Fixed prompting examples |
| `results/phase3/zero_shot_results.csv` | Zero-shot predictions |
| `results/phase3/few_shot_results.csv` | Few-shot predictions |
| `src/local_model_utils.py` | Ollama local inference |
| `src/local_score.py` | Local model evaluation |
| `merge_and_convert.py` | Adapter merging and GGUF conversion |
| `Modelfile` | Ollama model configuration |
| `score.py` | Shared evaluation entry point |

### Reproducing the Baseline Experiment

Run the baseline on a CUDA GPU with a new output directory.

```bash
python score.py --baseline --output-dir ../datascout_baseline
```

The command reads the checked-in message pairs and test questions. It recreates the split and three prompt examples under the output directory, then saves zero-shot and 3-shot predictions in its `results/phase3/` subdirectory.

For the original Kaggle notebook, set `CONFIG_PATH`, `SFT_PATH` and `TEST_PATH` to the attached copies of `config.yaml`, `data/sft_pairs_messages.jsonl` and `tests/test_questions.csv`. Choose a fresh writable `OUTPUT_ROOT`. Use the script above to avoid account-specific notebook paths.

### Shared Training Requirements

All Phase 3 training experiments should use:

- The same Qwen3-1.7B base model.
- The shared configuration.
- The fixed training-validation split.
- The model's native chat template.
- Assistant-only loss.
- Identical evaluation settings.

### Task 2 — LoRA and QLoRA

Run each command from the repository root in a fresh CUDA session with PyTorch, Transformers, PEFT, Accelerate, bitsandbytes, datasets, pandas, PyYAML, tqdm and Matplotlib. Use separate output directories to preserve the graded results.

```bash
python train_lora.py --repo . --method lora --output ../datascout_lora
python train_lora.py --repo . --method qlora --output ../datascout_qlora
```

The runs use three epochs, a learning rate of 0.0002, an effective batch size of 16 (2 × 8) and a maximum sequence length of 512. The 16-bit LoRA and 4-bit QLoRA runs use the same split. We selected checkpoints by validation loss.

[LoRA loss curve](results/phase3/lora/loss_curve.png) · [QLoRA loss curve](results/phase3/qlora/loss_curve.png)

The training script generates `test_answers.csv` in the selected method directory. For the published grades use [LoRA](results/phase3/lora/test_answers%20.csv) and [QLoRA](results/phase3/qlora/test_answers%20.csv). Their filenames include a space before the extension. The numbered copies contain different scores and are excluded from the scoreboard.

### Task 3 — QLoRA with Unsloth

Use a separate CUDA environment and a new output directory. The script restores the adapter after the smoke test. See the [environment record](results/phase3/unsloth_environment.txt) and [training notes](UNSLOTH_README.md).

```bash
python -m pip install unsloth==2026.12.6 transformers==5.18.0
python train_unsloth.py --repo . --output-dir ../unsloth_run
```

[Graded answers](results/phase3/unsloth_results.csv) · [Evaluation metrics](results/phase3/unsloth_evaluation_results.json) · [Loss curves](results/phase3/unsloth_loss_curves.png)

### Training cost and answer quality

| Method | Peak GPU (GiB) | Time (s) | Best validation loss | Full accuracy | Mean rubric score |
|---|---:|---:|---:|---:|---:|
| LoRA | 4.439 | 190.38 | 2.2167 | 13.33% | 25.00% |
| QLoRA | 3.769 | 231.91 | 2.2525 | 10.00% | 20.00% |
| QLoRA with Unsloth | 2.900 | 98.64 | 1.9989 | 13.33% | 20.00% |

In these runs, Unsloth used 23.06% less peak GPU memory and took 57.47% less time than standard QLoRA. Both earned 6/30 rubric points. Unsloth gained half a point on Q1 and Q8 and lost half a point on Q4 and Q18.

Both QLoRA runs recorded 51 steps. Standard QLoRA skipped three optimizer updates. Unsloth did not record a separate skipped-update count. The Unsloth memory estimate excludes activations, while the other estimates include them. Compare measured peak memory across runs.

[Cost table (CSV)](results/phase3/cost_comparison.csv) · [Cost table (JSON)](results/phase3/cost_comparison.json) · [Score changes](results/phase3/unsloth_comparison.csv)



## Phase 3 — Task 4: Local Deployment

### Selected Model

LoRA earned the highest mean rubric score among the three fine-tuned models (25%) and correctly refused all three out-of-scope requests. We selected it for local deployment.

- Base model: Qwen/Qwen3-1.7B
- Fine-tuning method: LoRA
- Merge precision: FP16
- Quantization format: Q4_K_M
- Deployment tool: Ollama
- Local model name: datascout-ai

### Model Repositories

- [LoRA Adapter](https://huggingface.co/NeuraLabTeam/datascout-lora)
- [QLoRA Adapter](https://huggingface.co/NeuraLabTeam/datascout-qlora)
- [Quantized GGUF Model](https://huggingface.co/NeuraLabTeam/datascout-gguf)

### 1. Merge the Adapter

The LoRA adapter was merged into the FP16 base model
using PEFT.

Download the adapter into `~/datascout-adapters/lora`.

```bash
python merge_and_convert.py --stage merge \
  --adapter ~/datascout-adapters/lora \
  --output-dir ~/datascout-deployment
```

Three questions were tested before and after merging.
Two answers matched exactly, while one differed in
numerical details. Dataset selection and refusal
behavior remained consistent across all three questions.

### 2. GGUF Conversion and Quantization

The merged model was converted to F16 GGUF and
quantized to Q4_K_M using llama.cpp.

```bash
python merge_and_convert.py --stage convert \
  --output-dir ~/datascout-deployment \
  --llama-cpp ~/llama.cpp
```

| Format | File size |
|---|---:|
| F16 GGUF | 3.21 GiB |
| Q4_K_M GGUF | 1.03 GiB |
| Size reduction | 67.88% |

The final GGUF file was successfully uploaded to
the team's private Hugging Face organization.

### 3. Local Deployment Environment

| Specification | Value |
|---|---|
| Device | MacBook Air |
| Processor | Apple M5 |
| CPU cores | 10 |
| Unified memory | 24 GB |
| GPU | Apple M5, 10 cores |
| Metal support | Metal 4 |
| Runtime | Ollama |

### 4. Running the Model Locally

Download `model-Q4_K_M.gguf` from Hugging Face
and place it next to the Modelfile.

Start the Ollama server if it is not already running.

```bash
ollama create datascout-ai -f Modelfile
ollama run datascout-ai --think=false --verbose
```

The tested Modelfile uses Qwen3 message formatting,
an empty thinking block, temperature 0,
and explicit stop tokens.

Interactive commands:

- `/clear`: Clear conversation history.
- `/bye`: Exit the interactive session.

Verbose mode displays generation speed, response
duration, and generated token count.

### 5. Local Evaluation

From the project root, run:

```bash
python score.py --local --model datascout-ai --output-dir ../datascout_local
```

The command reads the original test questions and writes predictions to `../datascout_local/local_results.csv`. Choose another directory for each run. The script refuses to overwrite an existing results file.

Evaluation settings:

- Test questions: 30
- Temperature: 0
- Decoding: Greedy
- Random seed: 42
- Maximum new tokens: 100
- Thinking mode: Disabled

### Local Inference Results

| Metric | Result |
|---|---:|
| Test questions | 30 |
| Generated answers | 30 |
| Missing answers | 0 |
| Average generation speed | 44.32 tokens/s |
| Average latency | 1.2471 s |
| Average generated tokens | 50.0 |
| Total inference time | 37.41 s |

Results file:

`results/phase3/local_results.csv`

### Local Grading Results

| Metric | Result |
|---|---:|
| Fully Correct | 4 |
| Partially Correct | 6 |
| Incorrect | 20 |
| Full Accuracy | 13.33% |
| Mean Rubric Score | 23.33% |
| Answerable Rubric Accuracy | 16.67% |
| Exact Answer Accuracy (Q1–Q27) | 7.41% |
| Refusal Accuracy | 66.67% |

Scoring rubric: correct = 1, partially correct = 0.5,
incorrect = 0.

Q30 received partial credit but was not counted
as a successful refusal due to an unsupported claim.

[Detailed graded results](results/phase3/local_results.csv)

### 6. FP16 vs. Q4_K_M Comparison

The original LoRA FP16 answers were compared with
the local Q4_K_M answers using the same 30 questions.

All question IDs, question texts, and expected
answers were verified before comparison.

| Metric | Result |
|---|---:|
| Questions compared | 30 |
| Identical answers | 3 (10%) |
| Different answers | 27 (90%) |

Identical answer IDs: 6, 7, 20.

Different answer IDs: 1, 2, 3, 4, 5, 8, 9, 10,
11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22,
23, 24, 25, 26, 27, 28, 29, 30.

[Detailed comparison results](results/phase3/fp16_vs_q4_comparison.csv)

The comparison ignores whitespace differences.
Textual differences do not necessarily indicate
changes in answer correctness.

Differences may arise from quantization, model
merging, or the inference runtime.

### Evaluation Status

Local inference and textual comparison are complete.

Local grading is complete, and accuracy and refusal
accuracy are reported above.

Grading was AI-assisted. The two saved grading sheets matched on 28 of 30 scores (93.33%). Both sheets cover the same questions and model answers as the final local results. The final scores for the two disagreements were 0 on Q20 and 0.5 on Q30.

See the [agreement records](results/phase3/grading/GRADER_AGREEMENT.md) and [error analysis](results/phase3/ERROR_ANALYSIS.md).

### Model Storage

Model weights and GGUF files are hosted on
Hugging Face rather than committed to GitHub.

Authentication tokens must not be committed
to the repository.

Access to private Hugging Face repositories
requires authorization.
