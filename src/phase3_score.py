
import csv
from pathlib import Path
from model_utils import generate_answer


def run_baseline(model, tokenizer, tests,
                 examples, config, output_root):

    settings = config["phase3"]
    output_root = Path(output_root)

    # Prepare few-shot conversation
    few_shot_messages = []

    for example in examples:
        few_shot_messages.extend(example["messages"])

    # Evaluation modes
    modes = {
        "zero_shot": [],
        "few_shot": few_shot_messages
    }

    result_paths = {
        "zero_shot": settings["results"]["zero_shot_file"],
        "few_shot": settings["results"]["few_shot_results_file"]
    }

    fields = [
        "id",
        "question",
        "expected_answer",
        "difficulty",
        "model_answer",
        "raw_answer",
        "score",
        "note",
        "latency"
    ]

    # Prevent overwriting previous results
    for relative_path in result_paths.values():
        path = output_root / relative_path

        if path.exists():
            raise FileExistsError(path)

    # Run evaluation
    for mode, prefix in modes.items():

        print(f"\nStarting {mode} evaluation")

        output_path = output_root / result_paths[mode]
        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with open(
            output_path, "x",
            encoding="utf-8-sig", newline=""
        ) as f:

            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for index, row in enumerate(tests, start=1):

                messages = prefix + [
                    {
                        "role": "user",
                        "content": row["question"]
                    }
                ]

                result = generate_answer(
                    model,
                    tokenizer,
                    messages,
                    config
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

                print(f"{mode}: {index}/{len(tests)}")

        print("Results saved:", output_path)

    print("\nBaseline evaluation completed.")
