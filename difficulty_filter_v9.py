
import argparse
import sys

from pathlib import Path

import difficulty_filter as base_filter

from reward_v8 import messages


PROMPT_MODES = (
    "reasoning",
    "decompose_minimal",
)


def main():

    parser = argparse.ArgumentParser(
        description="V9 prompt-specific difficulty estimation"
    )

    parser.add_argument(
        "--prompt",
        choices=PROMPT_MODES,
        required=True,
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(
            "experiments/v7_refinement/best_adapter"
        ),
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("train.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    selected_prompt = args.prompt

    # Reuse the existing difficulty estimator but replace
    # its prompt builder within this Python process only.

    original_messages = base_filter.messages

    def selected_messages(expression, mode=None):

        return messages(
            expression,
            mode=selected_prompt,
        )

    base_filter.messages = selected_messages

    try:

        base_filter.estimate_difficulty(args)

    finally:

        base_filter.messages = original_messages

    # Correct the prompt metadata inherited from V6.

    import json

    summary_path = args.output / "summary.json"

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    summary["prompt_mode"] = selected_prompt

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nV9 difficulty estimation prompt: "
        f"{selected_prompt}"
    )


if __name__ == "__main__":

    main()
