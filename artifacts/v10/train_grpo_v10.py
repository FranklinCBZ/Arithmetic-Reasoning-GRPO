
import argparse
import json

import train_grpo_v6 as base_trainer

from reward_v10 import (
    reward_v10,
    reward_v5,
    PROXIMITY_BONUS,
    ERROR_SCALE,
)


def main():

    # Parse V10-specific arguments while allowing
    # the existing V6 parser to handle everything else.

    parser = argparse.ArgumentParser(
        add_help=False
    )

    parser.add_argument(
        "--reward-mode",
        choices=["original", "precision"],
        default="precision",
    )

    extra_args, remaining_args = (
        parser.parse_known_args()
    )

    import sys

    original_argv = sys.argv.copy()

    try:

        sys.argv = [
            original_argv[0],
            *remaining_args,
        ]

        args = base_trainer.parse_args()

    finally:

        sys.argv = original_argv

    # Preserve the original reward function.
    original_reward = base_trainer.reward_v5

    # Select the experimental reward.
    if extra_args.reward_mode == "precision":

        selected_reward = reward_v10

    else:

        selected_reward = reward_v5

    print("=" * 65)
    print("V10: Numerical Precision-Aware GRPO")
    print("=" * 65)

    print(
        f"Reward mode: "
        f"{extra_args.reward_mode}"
    )

    if extra_args.reward_mode == "precision":

        print(
            f"Proximity bonus: "
            f"{PROXIMITY_BONUS}"
        )

        print(
            f"Error scale: "
            f"{ERROR_SCALE}"
        )

    # Replace the reward function only within
    # this Python process.

    base_trainer.reward_v5 = selected_reward

    try:

        base_trainer.train(args)

    finally:

        base_trainer.reward_v5 = original_reward

    # ========================================================
    # Update experiment metadata
    # ========================================================

    reward_metadata = {

        "reward_mode": extra_args.reward_mode,

        "reward_function": (
            selected_reward.__name__
        ),

        "proximity_bonus": (
            PROXIMITY_BONUS
            if extra_args.reward_mode == "precision"
            else 0.0
        ),

        "error_scale": (
            ERROR_SCALE
            if extra_args.reward_mode == "precision"
            else None
        ),

        "training_prompt_mode": "reasoning",

        "validation_prompt_mode": "reasoning",

        "validation_max_new_tokens": 128,

        "inference_uses_reward": False,
    }

    for filename in (
        "config.json",
        "stats.json",
    ):

        path = args.output / filename

        if not path.exists():
            continue

        content = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        content.update(
            reward_metadata
        )

        content["method"] = (
            "Numerical precision-aware GRPO"
            if extra_args.reward_mode == "precision"
            else "Original-reward GRPO control"
        )

        path.write_text(
            json.dumps(
                content,
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\nV10 experiment metadata saved.")


if __name__ == "__main__":

    main()
