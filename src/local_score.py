
import csv
import argparse
import yaml

from pathlib import Path
from local_model_utils import generate_local_answer


def run_local(model_name, config, output_root, output_dir=None):

    output_root = Path(output_root)

    # Load the same test questions
    test_path = output_root / config["evaluation"]["test_file"]

    with open(test_path, encoding="utf-8-sig") as f:
        tests = list(csv.DictReader(f))

    assert len(tests) == config["evaluation"]["number_of_questions"]
    assert len({row["id"] for row in tests}) == len(tests)

    # Keep the test input rooted in the repository even for external runs.
    if output_dir is None:
        output_dir = output_root / config["phase3"]["results"]["phase3_output_dir"]
    output_path = Path(output_dir).expanduser() / "local_results.csv"

    # Prevent overwriting previous results
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Choose a fresh --output-dir.")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    fields = [
        "id",
        "question",
        "expected_answer",
        "difficulty",
        "model_answer",
        "raw_answer",
        "score",
        "note",
        "latency",
        "generated_tokens",
        "tokens_per_second"
    ]

    with open(
        output_path, "x",
        encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for index, row in enumerate(tests, start=1):

            messages = [
                {
                    "role": "user",
                    "content": row["question"]
                }
            ]

            result = generate_local_answer(
                model_name,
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

            print(f"Local evaluation: {index}/{len(tests)}")

    print("Results saved:", output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--output-dir", type=Path,
        help="Write local_results.csv here without replacing existing scores.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]

    with open(root / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    run_local(args.model, config, root, args.output_dir)
