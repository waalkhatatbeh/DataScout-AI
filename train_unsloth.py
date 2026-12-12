"""DataScout-AI Phase 3: QLoRA with Unsloth.

Derived from the final Phase 3 Unsloth notebook. Install the notebook's
dependencies in a compatible CUDA environment before running:
    python -m pip install unsloth==2026.12.6 transformers==5.18.0
See results/phase3/unsloth_environment.txt for the recorded environment.

Example from the repository root:
    python train_unsloth.py --repo . --output-dir ../unsloth_run

The output directory must not already exist. Results are written under
its results/phase3 directory; checkpoints and adapter stay outside the
source repository by default. The 60-step smoke test is followed by an
adapter reset and a fresh Trainer, as in the original notebook.
"""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(),
                        help="DataScout-AI repository root")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="New directory for this run (default: ../unsloth_run)")
    args = parser.parse_args()
    repo = args.repo.resolve()
    run_dir = (args.output_dir or (repo.parent / "unsloth_run")).resolve()
    for relative in ("data/sft_pairs_messages.jsonl",
                     "results/phase3/split_ids.json", "config.yaml",
                     "tests/test_questions.csv", "src/model_utils.py"):
        if not (repo / relative).is_file():
            parser.error(f"Missing repository file: {repo / relative}")
    if run_dir.exists():
        parser.error(f"Output directory already exists: {run_dir}; choose a new one.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    results_dir = run_dir / "results" / "phase3"
    results_dir.mkdir(parents=True, exist_ok=False)

    from unsloth import FastLanguageModel
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="Qwen/Qwen3-1.7B",
        max_seq_length=512,
        dtype=torch.float16,
        load_in_4bit=True
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42
    )

    model.print_trainable_parameters()

    print(model.config.quantization_config)

    import json

    with open(repo / "data/sft_pairs_messages.jsonl") as f:
        data = [json.loads(line) for line in f if line.strip()]

    with open(repo / "results/phase3/split_ids.json") as f:
        split_ids = json.load(f)

    print("Total samples:", len(data))
    print("Split keys:", list(split_ids.keys()))

    from datasets import Dataset

    train_ids = set(split_ids["train_ids"])
    val_ids = set(split_ids["validation_ids"])

    train_dataset = Dataset.from_list([
        {"messages": item["messages"]}
        for item in data if item["id"] in train_ids
    ])

    val_dataset = Dataset.from_list([
        {"messages": item["messages"]}
        for item in data if item["id"] in val_ids
    ])

    assert len(train_dataset) == 270
    assert len(val_dataset) == 30
    assert train_ids.isdisjoint(val_ids)

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    def format_chat(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
        }

    train_dataset = train_dataset.map(format_chat)
    val_dataset = val_dataset.map(format_chat)

    print(repr(train_dataset[0]["text"]))

    def tokenize_example(example):
        text = example["text"]

        marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        answer_start = text.index(marker) + len(marker)

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True
        )

        offsets = encoded.pop("offset_mapping")

        encoded["labels"] = [
            token if start >= answer_start else -100
            for token, (start, end) in zip(
                encoded["input_ids"], offsets
            )
        ]

        return encoded

    train_dataset = train_dataset.map(
        tokenize_example,
        remove_columns=train_dataset.column_names
    )

    val_dataset = val_dataset.map(
        tokenize_example,
        remove_columns=val_dataset.column_names
    )

    print(tokenizer.decode([
        token for token in train_dataset[0]["labels"]
        if token != -100
    ]))

    for name, dataset in [
        ("Train", train_dataset),
        ("Validation", val_dataset)
    ]:
        print(name)
        print("Max length:", max(len(x["input_ids"]) for x in dataset))
        print("Samples at limit:", sum(len(x["input_ids"]) == 512 for x in dataset))
        print("Empty labels:", sum(all(t == -100 for t in x["labels"]) for x in dataset))

    # Same pre-training estimate as the notebook; excludes activations and overhead.
    # Use PEFT's logical parameter counts (including quantized weights).
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    estimated_memory_gib = ((total_parameters - trainable_parameters) * 0.5
                            + trainable_parameters * 16) / 1024**3
    print("Estimated memory before activations (GiB):", round(estimated_memory_gib, 2))

    from transformers import (
        Trainer,
        TrainingArguments,
        DataCollatorForSeq2Seq
    )

    training_args = TrainingArguments(
        output_dir=str(run_dir / "unsloth_checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_steps=6,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        fp16=True,
        bf16=False,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=25,
        logging_steps=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        seed=42,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=-100
        )
    )

    print("GPU count:", trainer.args.n_gpu)
    print("Effective batch size:", trainer.args.train_batch_size * trainer.args.gradient_accumulation_steps)
    print("Warmup steps:", trainer.args.warmup_steps)
    print("Micro-batches per epoch:", len(trainer.get_train_dataloader()))

    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from copy import deepcopy

    initial_weights = {
        k: v.detach().cpu().clone()
        for k, v in get_peft_model_state_dict(model).items()
    }

    smoke_args = deepcopy(training_args)
    smoke_args.max_steps = 60
    smoke_args.eval_strategy = "no"
    smoke_args.save_strategy = "no"
    smoke_args.load_best_model_at_end = False

    smoke_trainer = Trainer(
        model=model,
        args=smoke_args,
        train_dataset=train_dataset,
        data_collator=trainer.data_collator
    )

    smoke_trainer.train()

    set_peft_model_state_dict(model, initial_weights)

    del smoke_trainer
    del trainer
    del initial_weights

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("Adapter reset completed.")

    from transformers import set_seed

    set_seed(42)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=-100
        )
    )

    import time
    from transformers import TrainerCallback

    class FinalEvalSave(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

    trainer.add_callback(FinalEvalSave())

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    train_result = trainer.train()

    torch.cuda.synchronize()
    training_time = time.perf_counter() - start_time

    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    print("Training steps:", trainer.state.global_step)
    print("Training time (seconds):", round(training_time, 2))
    print("Peak GPU memory (GiB):", round(peak_memory, 3))
    print("Best validation loss:", trainer.state.best_metric)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)

    adapter_path = run_dir / "unsloth_adapter"

    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    adapter_size = sum(
        f.stat().st_size
        for f in adapter_path.rglob("*")
        if f.is_file()
    ) / 1024**2

    print("Adapter folder size (MiB):", round(adapter_size, 2))

    import csv
    import yaml
    import sys

    sys.path.insert(0, str(repo / "src"))
    from model_utils import generate_answer

    with open(repo / "config.yaml") as f:
        config = yaml.safe_load(f)

    with open(repo / "tests/test_questions.csv",
              encoding="utf-8-sig") as f:
        tests = list(csv.DictReader(f))

    assert len(tests) == 30

    FastLanguageModel.for_inference(model)
    model.eval()

    output_path = results_dir / "unsloth_results.csv"

    fields = [
        "id", "question", "expected_answer",
        "difficulty", "model_answer", "raw_answer",
        "score", "note", "latency"
    ]

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for index, row in enumerate(tests, start=1):

            messages = [
                {"role": "user", "content": row["question"]}
            ]

            result = generate_answer(
                model, tokenizer, messages, config
            )

            writer.writerow({
                "id": row["id"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "difficulty": row["difficulty"],
                **result,
                "score": "",
                "note": ""
            })

            f.flush()
            print(f"Unsloth: {index}/{len(tests)}")

    print("Results saved:", output_path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logs = trainer.state.log_history

    train_logs = [x for x in logs if "loss" in x]
    val_logs = [x for x in logs if "eval_loss" in x]

    plt.figure(figsize=(9, 5))

    plt.plot(
        [x["step"] for x in train_logs],
        [x["loss"] for x in train_logs],
        label="Training Loss"
    )

    plt.plot(
        [x["step"] for x in val_logs],
        [x["eval_loss"] for x in val_logs],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.title("QLoRA with Unsloth - Loss Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "unsloth_loss_curves.png",
        dpi=300
    )

    plt.close()

    import pandas as pd

    cost = pd.DataFrame([{
        "method": "QLoRA + Unsloth",
        "trainable_parameters": trainable_parameters,
        "peak_gpu_memory_gib": round(peak_memory, 3),
        "training_time_seconds": round(training_time, 2),
        "adapter_size_mib": round(adapter_size, 2),
        "best_validation_loss": trainer.state.best_metric,
        "training_steps": trainer.state.global_step,
        "epochs": 3,
        "gpu": torch.cuda.get_device_name(0)
    }])

    cost.to_csv(
        results_dir / "unsloth_cost.csv",
        index=False
    )

    print(cost.to_string(index=False))

    with open(results_dir / "unsloth_training_logs.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    print("Training logs saved successfully.")

    import subprocess

    with open(results_dir / "unsloth_environment.txt", "w") as f:
        subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            stdout=f,
            check=True
        )

    print("Environment saved successfully.")


if __name__ == "__main__":
    main()
