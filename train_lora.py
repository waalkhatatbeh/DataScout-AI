
import argparse
import json
import math
import gc
import time
from pathlib import Path

import yaml
import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tqdm.auto import tqdm
from datasets import Dataset
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
    set_seed
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    get_peft_model_state_dict,
    set_peft_model_state_dict
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--method",
    choices=["lora", "qlora"],
    default="lora"
)

parser.add_argument("--4bit", dest="four_bit", action="store_true")
parser.add_argument("--repo", default=".")
parser.add_argument("--output", default="results/phase3")

args = parser.parse_args()

METHOD = "QLoRA" if args.four_bit or args.method == "qlora" else "LoRA"

ROOT = Path(args.repo).resolve()
OUTPUT_DIR = Path(args.output).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(ROOT / "config.yaml") as f:
    config = yaml.safe_load(f)

training_config = config["phase3"]["training"]

MODEL_ID = "Qwen/Qwen3-1.7B"
SEED = config["seed"]
DEVICE = torch.device("cuda:0")
BYTES_PER_GIB = 1024 ** 3

assert torch.cuda.is_available(), "CUDA GPU required"

torch.cuda.set_device(0)
set_seed(SEED)

batch_size = 2
grad_accum = 8
MAX_LENGTH = training_config["max_seq_length"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "right"

with open(ROOT / "data/sft_pairs_messages.jsonl") as f:
    sft_data = [json.loads(line) for line in f if line.strip()]

with open(ROOT / "results/phase3/split_ids.json") as f:
    split_ids = json.load(f)

test_df = pd.read_csv(ROOT / "tests/test_questions.csv")


def tokenize_with_assistant_mask(example):

    messages = example["messages"]

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    prompt_length = len(prompt_ids)

    # Verify exact token-level prefix
    if full_ids[:prompt_length] != prompt_ids:
        raise ValueError(
            f"Prompt mismatch for example {example['id']}"
        )

    # Keep the answer and its EOS token
    answer_ids = full_ids[prompt_length:]

    if tokenizer.eos_token_id not in answer_ids:
        raise ValueError(
            f"Missing EOS for example {example['id']}"
        )

    eos_position = answer_ids.index(tokenizer.eos_token_id)
    answer_ids = answer_ids[:eos_position + 1]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * prompt_length + answer_ids.copy()

    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            f"Example {example['id']} exceeds MAX_LENGTH"
        )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels
    }


def assistant_only_collator(features):

    max_len = max(
        len(f["input_ids"]) for f in features
    )

    # Pad to a multiple of 8 for GPU efficiency
    max_len = ((max_len + 7) // 8) * 8

    batch = {
        "input_ids": [],
        "attention_mask": [],
        "labels": []
    }

    for f in features:

        pad_length = max_len - len(f["input_ids"])

        batch["input_ids"].append(
            f["input_ids"] +
            [tokenizer.pad_token_id] * pad_length
        )

        batch["attention_mask"].append(
            f["attention_mask"] +
            [0] * pad_length
        )

        batch["labels"].append(
            f["labels"] +
            [-100] * pad_length
        )

    return {
        key: torch.tensor(value, dtype=torch.long)
        for key, value in batch.items()
    }



train_ids = set(split_ids["train_ids"])
val_ids = set(split_ids["validation_ids"])

assert not train_ids.intersection(val_ids)
assert len(sft_data) == 300
assert len(test_df) == 30

records = []

for example in sft_data:
    record = tokenize_with_assistant_mask(example)
    record["id"] = example["id"]
    records.append(record)

train_dataset = Dataset.from_list([
    r for r in records if r["id"] in train_ids
]).remove_columns("id")

val_dataset = Dataset.from_list([
    r for r in records if r["id"] in val_ids
]).remove_columns("id")

assert len(train_dataset) == 270
assert len(val_dataset) == 30

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
    task_type="CAUSAL_LM"
)

model_kwargs = {
    "dtype": torch.float16,
    "device_map": {"": 0}
}

if METHOD == "QLoRA":
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False
    )

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, **model_kwargs
)

model.config.use_cache = False

if METHOD == "QLoRA":
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

model = get_peft_model(model, lora_config)

if METHOD == "LoRA":
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()

model.print_trainable_parameters()


def train_adapter(model, method):

    set_seed(SEED)

    run_dir = OUTPUT_DIR / method.lower()
    run_dir.mkdir(parents=True, exist_ok=True)

    best_dir = run_dir / "best_adapter"

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=assistant_only_collator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=assistant_only_collator
    )

    epochs = int(training_config["num_train_epochs"])
    lr = training_config["lr"]
    eval_interval = training_config["eval_steps"]

    planned_steps = (
        math.ceil(len(train_loader) / grad_accum)
        * epochs
    )

    warmup = math.ceil(
        planned_steps * training_config["warmup_ratio"]
    )

    trainable = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    assert all(
        p.device == DEVICE for p in trainable
    )

    optimizer = torch.optim.AdamW(
        trainable,
        lr=lr,
        weight_decay=training_config.get(
            "weight_decay", 0.0
        )
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup,
        num_training_steps=planned_steps
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    def evaluate_loss():

        model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = {
                    k: v.to(DEVICE)
                    for k, v in batch.items()
                }

                tokens = (
                    batch["labels"][:, 1:] != -100
                ).sum().item()

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):
                    loss = model(**batch).loss

                total_loss += loss.item() * tokens
                total_tokens += tokens

        model.train()

        return total_loss / total_tokens

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    torch.cuda.synchronize(0)
    start_time = time.perf_counter()

    global_step = 0
    skipped_updates = 0
    best_val_loss = float("inf")
    best_step = None
    best_state = None

    train_history = []
    val_history = []

    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(
        total=planned_steps,
        desc=f"{method} Training"
    )

    for epoch in range(epochs):

        model.train()

        epoch_loss_sum = 0.0
        epoch_tokens = 0

        window_loss = 0.0
        window_tokens = 0

        for batch_idx, batch in enumerate(train_loader):

            batch = {
                k: v.to(DEVICE)
                for k, v in batch.items()
            }

            tokens = (
                batch["labels"][:, 1:] != -100
            ).sum().item()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                loss = model(**batch).loss

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss detected"
                )

            raw_loss = loss.item()

            # Token-weighted gradient accumulation
            scaler.scale(loss * tokens).backward()

            window_loss += raw_loss * tokens
            window_tokens += tokens

            epoch_loss_sum += raw_loss * tokens
            epoch_tokens += tokens

            update_now = (
                (batch_idx + 1) % grad_accum == 0
                or batch_idx + 1 == len(train_loader)
            )

            if update_now:

                scaler.unscale_(optimizer)

                for param in trainable:
                    if param.grad is not None:
                        param.grad.div_(window_tokens)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable,
                    max_norm=1.0
                )

                current_lr = optimizer.param_groups[0]["lr"]
                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                skipped = scaler.get_scale() < old_scale

                if skipped:
                    skipped_updates += 1
                else:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                global_step += 1

                step_loss = window_loss / window_tokens

                train_history.append({
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": step_loss,
                    "learning_rate": current_lr,
                    "skipped_update": skipped
                })

                window_loss = 0.0
                window_tokens = 0

                progress.update(1)

                progress.set_postfix({
                    "epoch": epoch + 1,
                    "loss": f"{step_loss:.4f}"
                })

                if (
                    global_step % eval_interval == 0
                    or global_step == planned_steps
                ):

                    val_loss = evaluate_loss()

                    if not math.isfinite(val_loss):
                        raise RuntimeError(
                            "Non-finite validation loss"
                        )

                    val_history.append({
                        "step": global_step,
                        "epoch": epoch + 1,
                        "val_loss": val_loss
                    })

                    print(
                        f"\nStep {global_step} | "
                        f"Validation loss: {val_loss:.4f}"
                    )

                    if val_loss < best_val_loss:

                        best_val_loss = val_loss
                        best_step = global_step

                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in
                            get_peft_model_state_dict(
                                model
                            ).items()
                        }

                        model.save_pretrained(
                            best_dir,
                            safe_serialization=True
                        )

                        tokenizer.save_pretrained(best_dir)

                        print("Best adapter saved!")

            del loss, batch

        print(
            f"\nEpoch {epoch + 1}/{epochs} | "
            f"Training loss: "
            f"{epoch_loss_sum / epoch_tokens:.4f}"
        )

    progress.close()

    torch.cuda.synchronize(0)

    duration = time.perf_counter() - start_time

    peak_allocated = (
        torch.cuda.max_memory_allocated(0)
        / BYTES_PER_GIB
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(0)
        / BYTES_PER_GIB
    )

    assert best_state is not None

    # Restore the best validation checkpoint
    set_peft_model_state_dict(model, best_state)

    model.eval()

    # Save training history
    train_df = pd.DataFrame(train_history)
    val_df = pd.DataFrame(val_history)

    train_df.to_csv(
        run_dir / "training_history.csv",
        index=False
    )

    val_df.to_csv(
        run_dir / "validation_history.csv",
        index=False
    )

    # Plot loss curves
    plt.figure(figsize=(10, 5))

    plt.plot(
        train_df["step"],
        train_df["train_loss"],
        label="Training Loss",
        alpha=0.65
    )

    plt.plot(
        val_df["step"],
        val_df["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title(f"{method} Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        run_dir / "loss_curve.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    adapter_files = list(
        best_dir.glob("adapter_model*")
    )

    adapter_size_mb = sum(
        p.stat().st_size
        for p in adapter_files
    ) / (1024 ** 2)

    trainable_count = sum(
        p.numel() for p in trainable
    )

    # Use logical parameter count for fair comparison
    logical_total = 1_738_007_552

    results = {
        "method": method,
        "base_model": MODEL_ID,
        "seed": SEED,
        "epochs": epochs,
        "learning_rate": lr,
        "micro_batch_size": batch_size,
        "gradient_accumulation": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "training_examples": len(train_dataset),
        "validation_examples": len(val_dataset),
        "planned_steps": planned_steps,
        "attempted_updates": global_step,
        "successful_updates": global_step - skipped_updates,
        "skipped_updates": skipped_updates,
        "warmup_steps": warmup,
        "trainable_parameters": trainable_count,
        "logical_total_parameters": logical_total,
        "trainable_percentage": (
            100 * trainable_count / logical_total
        ),
        "best_validation_loss": best_val_loss,
        "best_checkpoint_step": best_step,
        "training_time_seconds": duration,
        "training_time_minutes": duration / 60,
        "peak_gpu_allocated_gib": peak_allocated,
        "peak_gpu_reserved_gib": peak_reserved,
        "adapter_size_mib": adapter_size_mb,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "FP16 compute",
        "gradient_checkpointing": True,
        "assistant_only_loss": True,
        "best_adapter_path": str(best_dir),
        "timing_scope": (
            "Training, validation and best checkpoint saving. "
            "Excludes model loading and smoke test."
        )
    }

    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    del optimizer, scheduler, scaler, best_state

    model.zero_grad(set_to_none=True)

    gc.collect()
    torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print(f"{method.upper()} FINAL TRAINING RESULTS")
    print("=" * 60)

    print(json.dumps(results, indent=2))

    print("\nAll results saved successfully!")
    print("=" * 60)

    return results


def evaluate_adapter(model, method):

    model.eval()
    model.config.use_cache = True

    run_dir = OUTPUT_DIR / method.lower()
    run_dir.mkdir(parents=True, exist_ok=True)

    MAX_NEW_TOKENS = 100

    answers = []

    torch.cuda.synchronize(0)
    evaluation_start = time.perf_counter()

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc=f"{method} Evaluation"
    ):

        question = str(row["question"])

        messages = [
            {
                "role": "user",
                "content": question
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False
        ).to(DEVICE)

        input_length = inputs["input_ids"].shape[1]

        torch.cuda.synchronize(0)
        start = time.perf_counter()

        with torch.inference_mode():

            generated = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True
            )

        torch.cuda.synchronize(0)

        latency = time.perf_counter() - start

        new_tokens = generated[0, input_length:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        ).strip()

        token_count = new_tokens.numel()

        reached_eos = (
            token_count > 0
            and new_tokens[-1].item()
            == tokenizer.eos_token_id
        )

        answers.append({
            "id": row["id"],
            "question": question,
            "expected_answer": row["expected_answer"],
            "model_answer": answer,
            "source": row["source"],
            "difficulty": row["difficulty"],
            "generated_tokens": token_count,
            "latency_seconds": latency,
            "tokens_per_second": (
                token_count / latency
                if latency > 0 else 0
            ),
            "reached_eos": reached_eos,
            "hit_token_limit": (
                token_count >= MAX_NEW_TOKENS
                and not reached_eos
            ),
            "score": "",
            "error_category": "",
            "grader_notes": ""
        })

        del inputs, generated, new_tokens

    total_time = (
        time.perf_counter() - evaluation_start
    )

    answers_df = pd.DataFrame(answers)

    assert len(answers_df) == 30
    assert answers_df["id"].is_unique

    answers_df.to_csv(
        run_dir / "test_answers.csv",
        index=False,
        encoding="utf-8-sig"
    )

    answers_df.to_json(
        run_dir / "test_answers.json",
        orient="records",
        indent=2,
        force_ascii=False
    )

    # Readable text file for manual grading
    with open(
        run_dir / "test_answers.txt",
        "w",
        encoding="utf-8"
    ) as f:

        for item in answers:

            f.write("=" * 70 + "\n")
            f.write(f"Question {item['id']}\n\n")
            f.write(f"Question:\n{item['question']}\n\n")

            f.write(
                f"Expected Answer:\n"
                f"{item['expected_answer']}\n\n"
            )

            f.write(
                f"Model Answer:\n"
                f"{item['model_answer']}\n\n"
            )

            f.write("Score:\n")
            f.write("Error Category:\n")
            f.write("Notes:\n\n")

    evaluation_results = {
        "method": method,
        "test_questions": len(answers_df),
        "decoding": "greedy",
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "thinking_enabled": False,
        "evaluation_time_seconds": total_time,
        "average_latency_seconds": float(
            answers_df["latency_seconds"].mean()
        ),
        "average_tokens_per_second": float(
            answers_df["tokens_per_second"].mean()
        ),
        "average_generated_tokens": float(
            answers_df["generated_tokens"].mean()
        ),
        "answers_hitting_token_limit": int(
            answers_df["hit_token_limit"].sum()
        ),
        "accuracy": None,
        "refusal_accuracy": None,
        "grading_status": "Pending manual grading"
    }

    with open(
        run_dir / "evaluation_results.json",
        "w"
    ) as f:
        json.dump(
            evaluation_results,
            f,
            indent=2
        )

    print("\n" + "=" * 60)
    print(f"{method.upper()} EVALUATION RESULTS")
    print("=" * 60)

    print(json.dumps(
        evaluation_results,
        indent=2
    ))

    print("\nSAMPLE ANSWERS:")

    for item in answers[:3]:

        print("\nQuestion:", item["question"])
        print("Expected:", item["expected_answer"])
        print("Generated:", item["model_answer"])

    print("\nAll 30 answers saved successfully!")
    print("Output directory:", run_dir)

    model.config.use_cache = False

    return answers_df, evaluation_results



training_results = train_adapter(model, METHOD)
answers, evaluation_results = evaluate_adapter(model, METHOD)
