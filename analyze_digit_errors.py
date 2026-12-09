
import argparse
import json

from collections import Counter


def analyze(path):

    with open(path, encoding="utf-8") as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    incorrect = [
        row for row in rows
        if row["prediction"] != row["target"]
    ]

    valid = [
        row for row in rows
        if row["valid"]
    ]

    valid_errors = [
        row for row in incorrect
        if row["valid"]
    ]

    errors = [
        abs(
            int(row["prediction"])
            - int(row["target"])
        )
        for row in valid_errors
    ]

    def modulo_accuracy(modulo):

        return sum(

            int(row["prediction"]) % modulo
            == int(row["target"]) % modulo

            for row in valid

        ) / max(len(valid), 1)

    stats = {

        "questions": len(rows),

        "exact_accuracy": (
            1 - len(incorrect) / len(rows)
        ),

        "total_errors": len(incorrect),

        "valid_errors": len(valid_errors),

        "invalid_answers": (
            len(rows) - len(valid)
        ),

        "errors_divisible_by_10": sum(
            error % 10 == 0
            for error in errors
        ),

        "errors_divisible_by_100": sum(
            error % 100 == 0
            for error in errors
        ),

        "units_digit_accuracy_among_valid": (
            modulo_accuracy(10)
        ),

        "last_two_digits_accuracy_among_valid": (
            modulo_accuracy(100)
        ),

        "last_three_digits_accuracy_among_valid": (
            modulo_accuracy(1000)
        ),

        "mean_absolute_error_among_valid_errors": (
            sum(errors) / max(len(errors), 1)
        ),

        "absolute_error_distribution": dict(
            sorted(Counter(errors).items())
        ),
    }

    print(json.dumps(stats, indent=2))

    print("\nIncorrect predictions:\n")

    for row in incorrect:

        print(
            f"{row['expression']:25s}"
            f"Target={row['target']:6}"
            f" Prediction={row['prediction']}"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        required=True,
    )

    args = parser.parse_args()

    analyze(args.file)
