
from reward_v5 import (
    messages as previous_messages,
    parse_answer,
    INVALID,
    reward_v5,
)


PROMPT_MODES = (
    "direct",
    "reasoning",
    "fewshot_foil",
)


FOIL_EXAMPLE = """23 * 14 - 37
20*10=200
20*4=80
3*10=30
3*4=12
200+80=280
280+30=310
310+12=322
322-37=285
FINAL: 285"""


def messages(expression, mode="fewshot_foil"):

    if mode in ("direct", "reasoning"):

        return previous_messages(
            expression,
            mode=mode,
        )

    if mode != "fewshot_foil":

        raise ValueError(
            f"Unknown prompt mode: {mode}"
        )

    prompt = (
        "Solve the arithmetic expression using "
        "standard order of operations.\n"

        "Write short equation lines only. "
        "No words or LaTeX.\n"

        "For two-digit multiplication, split both "
        "factors into tens and ones. Calculate "
        "the four partial products separately "
        "and add them step by step.\n"

        "For simpler arithmetic, calculate directly.\n"

        "End with a separate line containing "
        "FINAL: followed by the integer answer.\n\n"

        f"Example:\n{FOIL_EXAMPLE}\n\n"

        f"Expression: {expression}"
    )

    return [
        {
            "role": "user",
            "content": prompt,
        }
    ]


def reward_v15(completions, answer, **kwargs):

    return reward_v5(
        completions=completions,
        answer=answer,
        **kwargs,
    )


if __name__ == "__main__":

    print(
        messages(
            "32 * 46 - 19",
            mode="fewshot_foil",
        )[0]["content"]
    )
