
import csv
import json
import random
import yaml

from pathlib import Path
from collections import defaultdict


def prepare_data(config_path, sft_path, test_path, output_root):

    # 1. Load configuration
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    phase3 = config["phase3"]
    seed = config["seed"]
    output_root = Path(output_root)

    # 2. Load datasets
    with open(sft_path, encoding="utf-8-sig") as f:
        pairs = [
            json.loads(line)
            for line in f if line.strip()
        ]

    with open(test_path, encoding="utf-8-sig") as f:
        tests = list(csv.DictReader(f))

    # 3. Validate datasets
    assert len(pairs) == phase3["data"]["expected_pairs"]
    assert len(tests) == config["evaluation"]["number_of_questions"]

    assert len({r["id"] for r in pairs}) == len(pairs)
    assert len({r["id"] for r in tests}) == len(tests)

    assert all(
        r["question"].strip() and r["answer"].strip()
        for r in pairs
    )

    assert all(
        r["question"].strip() and r["expected_answer"].strip()
        for r in tests
    )

    def normalize(text):
        return " ".join(text.casefold().split())

    train_questions = {
        normalize(r["question"]) for r in pairs
    }

    test_questions = {
        normalize(r["question"]) for r in tests
    }

    assert len(train_questions) == len(pairs)

    overlap = train_questions & test_questions

    assert not overlap, "Train-test overlap detected"

    # 4. Prepare messages format
    for row in pairs:

        messages = [
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": row["answer"]}
        ]

        assert row.get("messages", messages) == messages

        row["messages"] = messages
        row.pop("text", None)

    # 5. Stratified train-validation split
    groups = defaultdict(list)

    for row in pairs:
        key = (row["difficulty"], row["answer_type"])
        groups[key].append(row)

    rng = random.Random(seed)

    train = []
    validation = []

    fraction = phase3["training"]["validation_fraction"]

    for key, group in sorted(groups.items()):
        rng.shuffle(group)

        n_val = max(1, round(len(group) * fraction))

        validation.extend(group[:n_val])
        train.extend(group[n_val:])

    rng.shuffle(train)
    rng.shuffle(validation)

    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in validation}

    assert not train_ids & val_ids
    assert train_ids | val_ids == {r["id"] for r in pairs}

    # 6. Select fixed few-shot examples
    example_rng = random.Random(seed)

    answerable = [
        r for r in train if r["answer_type"] == "answer"
    ]

    refusals = [
        r for r in train if r["answer_type"] == "refusal"
    ]

    n_shots = phase3["evaluation"]["few_shot_examples"]

    examples = example_rng.sample(answerable, n_shots - 1)
    examples.append(example_rng.choice(refusals))

    # 7. Save prepared data
    def save_json(relative_path, data):
        path = output_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    messages_path = (
        output_root / phase3["data"]["messages_file"]
    )

    messages_path.parent.mkdir(parents=True, exist_ok=True)

    with open(messages_path, "w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    save_json(
        phase3["data"]["split_ids_file"],
        {
            "seed": seed,
            "train_ids": sorted(train_ids),
            "validation_ids": sorted(val_ids)
        }
    )

    save_json(
        phase3["evaluation"]["few_shot_file"],
        [
            {"id": r["id"], "messages": r["messages"]}
            for r in examples
        ]
    )

    # 8. Print summary
    print("SFT pairs:", len(pairs))
    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Test questions:", len(tests))
    print("Train-test overlaps:", len(overlap))
    print("Few-shot example IDs:", [r["id"] for r in examples])
    print("Data preparation completed.")

    return train, validation, tests, examples
