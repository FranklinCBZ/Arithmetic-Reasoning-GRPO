
import math

from reward_v5 import (
    messages,
    parse_answer,
    INVALID,
    reward_v5,
)


# ============================================================
# Reward configuration
# ============================================================

CORRECT_REWARD = 1.0
VALID_REWARD = 0.1
INVALID_REWARD = 0.0

PROXIMITY_BONUS = 0.2
ERROR_SCALE = 50.0


# ============================================================
# Numerical precision-aware reward
# ============================================================

def numerical_reward(
    prediction,
    target,
    bonus=PROXIMITY_BONUS,
    scale=ERROR_SCALE,
):

    # Invalid answer format
    if prediction == INVALID:
        return INVALID_REWARD

    # Exact answer
    if prediction == target:
        return CORRECT_REWARD

    # Numerical error using official training label
    absolute_error = abs(prediction - target)

    # Conservative partial credit
    proximity = math.exp(
        -absolute_error / scale
    )

    reward = (
        VALID_REWARD
        + bonus * proximity
    )

    return float(reward)


# ============================================================
# GRPO-compatible reward function
# ============================================================

def reward_v10(completions, answer, **kwargs):

    if len(completions) != len(answer):
        raise ValueError(
            "Completion and answer counts do not match."
        )

    rewards = []

    for completion, target in zip(
        completions,
        answer,
    ):

        if isinstance(completion, list):

            text = completion[0]["content"]

        else:

            text = completion

        prediction = parse_answer(text)

        target = int(target)

        reward = numerical_reward(
            prediction,
            target,
        )

        rewards.append(reward)

    return rewards


# ============================================================
# Reward testing
# ============================================================

if __name__ == "__main__":

    target = 2467

    predictions = [
        2467,
        2477,
        2447,
        2507,
        2407,
        2547,
        2567,
        2587,
        3467,
        INVALID,
    ]

    print("=" * 65)
    print("V10 Numerical Precision-Aware Reward")
    print("=" * 65)

    print(f"Target answer: {target}")
    print(f"Proximity bonus: {PROXIMITY_BONUS}")
    print(f"Error scale: {ERROR_SCALE}")

    print(
        f"\n{'Prediction':>12s}"
        f"{'Error':>12s}"
        f"{'Original':>12s}"
        f"{'V10':>12s}"
    )

    for prediction in predictions:

        if prediction == INVALID:

            error = "INVALID"
            original_reward = 0.0

        else:

            error = str(
                abs(prediction - target)
            )

            original_reward = (
                1.0
                if prediction == target
                else 0.1
            )

        new_reward = numerical_reward(
            prediction,
            target,
        )

        print(
            f"{prediction:12d}"
            f"{error:>12s}"
            f"{original_reward:12.6f}"
            f"{new_reward:12.6f}"
        )

    # Basic correctness checks

    assert numerical_reward(target, target) == 1.0

    assert numerical_reward(INVALID, target) == 0.0

    assert (
        numerical_reward(target + 10, target)
        > numerical_reward(target + 100, target)
    )

    assert (
        numerical_reward(target + 1, target)
        < 1.0
    )

    print("\nAll reward tests passed.")
