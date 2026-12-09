
from reward_v12 import (

    messages as previous_messages,

    parse_answer,

    INVALID,

    reward_v12,
)


PROMPT_MODES = (

    "direct",

    "reasoning",

    "foil",

    "regrouping",
)


def messages(expression, mode="regrouping"):

    if mode in (

        "direct",

        "reasoning",

        "foil",
    ):

        return previous_messages(

            expression,

            mode=mode,
        )

    if mode != "regrouping":

        raise ValueError(
            f"Unknown prompt mode: {mode}"
        )

    prompt = (

        f"Calculate {expression}.\n"

        "Use standard order of operations.\n"

        "Write compact arithmetic equations only.\n"

        "Split multi-digit multiplication into "
        "single-digit place-value products.\n"

        "For difficult multiplication, use "
        "easy multiples of 5 or 10 and "
        "addition or subtraction when useful.\n"

        "Break difficult sums into smaller "
        "place-value additions.\n"

        "When borrowing is needed, subtract "
        "in smaller steps.\n"

        "Keep the calculation concise.\n"

        "End with a separate line containing FINAL: "
        "followed by the integer answer."
    )

    return [

        {
            "role": "user",
            "content": prompt,
        }
    ]


def reward_v13(completions, answer, **kwargs):

    return reward_v12(

        completions=completions,

        answer=answer,

        **kwargs,
    )
