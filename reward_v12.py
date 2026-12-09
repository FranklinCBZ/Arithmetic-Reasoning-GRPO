
from reward_v5 import (
    messages as original_messages,
    parse_answer,
    INVALID,
    reward_v5,
)


PROMPT_MODES = (
    "direct",
    "reasoning",
    "foil",
)


def messages(expression, mode="foil"):

    if mode in ("direct", "reasoning"):

        return original_messages(
            expression,
            mode=mode,
        )

    if mode != "foil":

        raise ValueError(
            f"Unknown prompt mode: {mode}"
        )

    prompt = (

        f"Calculate {expression}.\n"

        "Use standard order of operations.\n"

        "Write compact arithmetic equations only, "
        "one per line. No prose or LaTeX.\n"

        "Split multi-digit multiplication into "
        "place-value products, each involving "
        "only one nonzero digit per factor.\n"

        "For two-digit factors, calculate the "
        "tens-tens, tens-ones, ones-tens and "
        "ones-ones products separately.\n"

        "Add partial products sequentially.\n"

        "For simple addition and subtraction, "
        "calculate tens and ones separately.\n"

        "End with a separate line containing FINAL: "
        "followed by the integer answer."
    )

    return [
        {
            "role": "user",
            "content": prompt,
        }
    ]


# Preserve the original exact-match reward.

def reward_v12(completions, answer, **kwargs):

    return reward_v5(
        completions=completions,
        answer=answer,
        **kwargs,
    )


if __name__ == "__main__":

    for mode in PROMPT_MODES:

        print("\n" + "=" * 60)

        print(f"Prompt mode: {mode}")

        print(
            messages(
                "a * b - c",
                mode=mode,
            )[0]["content"]
        )
