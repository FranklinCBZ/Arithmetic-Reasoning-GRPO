
import json
import csv

from pathlib import Path
from collections import Counter


V6_PATH = Path(
    "experiments/v6_reasoning_grpo/best_validation.jsonl"
)

V9_PATH = Path(
    "experiments/v9_mixed_grpo/best_validation.jsonl"
)

OUTPUT_DIR = Path("experiments/v6_vs_v9")


def load_predictions(path):

    records = {}

    with path.open("r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)
            row_id = str(row["id"])

            if row_id in records:
                raise ValueError(f"Duplicate ID: {row_id}")

            records[row_id] = row

    return records


def main():

    v6 = load_predictions(V6_PATH)
    v9 = load_predictions(V9_PATH)

    if set(v6) != set(v9):
        raise ValueError(
            "V6 and V9 validation IDs do not match."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    categories = Counter()

    comparisons = []

    for row_id in v6:

        old = v6[row_id]
        new = v9[row_id]

        if (
            old["expression"] != new["expression"]
            or int(old["target"]) != int(new["target"])
        ):
            raise ValueError(
                f"Validation data mismatch: {row_id}"
            )

        target = int(new["target"])

        old_prediction = int(old["prediction"])
        new_prediction = int(new["prediction"])

        old_correct = old_prediction == target
        new_correct = new_prediction == target

        if old_correct and new_correct:

            status = "both_correct"

        elif not old_correct and new_correct:

            status = "corrected_by_v9"

        elif old_correct and not new_correct:

            status = "new_error_in_v9"

        else:

            status = "both_incorrect"

        categories[status] += 1

        comparisons.append({

            "id": row_id,

            "difficulty": new["difficulty"],

            "expression": new["expression"],

            "ground_truth": target,

            "v6_prediction": old_prediction,

            "v9_prediction": new_prediction,

            "v6_correct": old_correct,

            "v9_correct": new_correct,

            "v6_error": old_prediction - target,

            "v9_error": new_prediction - target,

            "status": status,

            "v6_completion": old["completion"],

            "v9_completion": new["completion"],
        })

    # ========================================================
    # Display comparison summary
    # ========================================================

    print("\n" + "=" * 80)
    print("V6 vs V9 VALIDATION COMPARISON")
    print("=" * 80)

    print(f"Total questions: {len(comparisons)}")

    for category in (
        "both_correct",
        "corrected_by_v9",
        "new_error_in_v9",
        "both_incorrect",
    ):

        print(f"{category:25s}: {categories[category]}")

    # ========================================================
    # Separate error categories
    # ========================================================

    v6_errors = [
        r for r in comparisons
        if not r["v6_correct"]
    ]

    v9_errors = [
        r for r in comparisons
        if not r["v9_correct"]
    ]

    corrected = [
        r for r in comparisons
        if r["status"] == "corrected_by_v9"
    ]

    new_errors = [
        r for r in comparisons
        if r["status"] == "new_error_in_v9"
    ]

    persistent_errors = [
        r for r in comparisons
        if r["status"] == "both_incorrect"
    ]

    # ========================================================
    # Print all current V9 errors
    # ========================================================

    print("\n" + "=" * 80)
    print("ALL INCORRECT V9 PREDICTIONS")
    print("=" * 80)

    print(
        f"{'Expression':25s}"
        f"{'Target':>10s}"
        f"{'V6':>10s}"
        f"{'V9':>10s}"
        f"{'V9 error':>12s}"
    )

    for row in v9_errors:

        print(
            f"{row['expression']:25s}"
            f"{row['ground_truth']:10d}"
            f"{row['v6_prediction']:10d}"
            f"{row['v9_prediction']:10d}"
            f"{row['v9_error']:12d}"
        )

    # ========================================================
    # Display reasoning for corrected and faulty predictions
    # ========================================================

    groups = {

        "CORRECTED BY V9": corrected,

        "NEW ERRORS IN V9": new_errors,

        "PERSISTENT ERRORS": persistent_errors,
    }

    for title, records in groups.items():

        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)

        if not records:

            print("None")
            continue

        for row in records:

            print("\n" + "-" * 80)

            print(f"ID: {row['id']}")
            print(f"Expression: {row['expression']}")
            print(f"Difficulty: {row['difficulty']}")
            print(f"Ground truth: {row['ground_truth']}")

            print("\nV6 completion:")
            print(row["v6_completion"])

            print("\nV9 completion:")
            print(row["v9_completion"])

    # ========================================================
    # Save all results
    # ========================================================

    def save_csv(filename, records):

        path = OUTPUT_DIR / filename

        with path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(comparisons[0].keys()),
            )

            writer.writeheader()
            writer.writerows(records)

        print(f"Saved: {path}")

    save_csv("all_comparisons.csv", comparisons)
    save_csv("v6_errors.csv", v6_errors)
    save_csv("v9_errors.csv", v9_errors)
    save_csv("corrected_by_v9.csv", corrected)
    save_csv("new_errors_in_v9.csv", new_errors)
    save_csv("persistent_errors.csv", persistent_errors)

    summary = {

        "total_questions": len(comparisons),

        "v6_accuracy": (
            1 - len(v6_errors) / len(comparisons)
        ),

        "v9_accuracy": (
            1 - len(v9_errors) / len(comparisons)
        ),

        "v6_error_count": len(v6_errors),

        "v9_error_count": len(v9_errors),

        "comparison_categories": dict(categories),

        "v6_errors_by_difficulty": dict(
            Counter(r["difficulty"] for r in v6_errors)
        ),

        "v9_errors_by_difficulty": dict(
            Counter(r["difficulty"] for r in v9_errors)
        ),
    }

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    (OUTPUT_DIR / "comparison_details.json").write_text(
        json.dumps(
            comparisons,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":

    main()
