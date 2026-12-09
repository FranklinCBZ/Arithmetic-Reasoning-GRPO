
from reward_v5 import (
    messages as previous_messages,
    parse_answer,
    INVALID,
    reward_v5,
)


PROMPT_MODES = (
    "direct",
    "reasoning",
    "decompose",
    "grid",
    "partial_products",
    "decompose_minimal",
)


def messages(expression, mode="decompose"):

    # Preserve existing prompts for reproducibility.
    if mode in ("direct", "reasoning"):

        return previous_messages(
            expression,
            mode=mode,
        )

    # ========================================================
    # V8a: Single-operand decomposition
    # ========================================================

    if mode == "decompose":

        prompt = (
            f"Calculate {expression}.\n"
            "Solve the expression step by step.\n"
            "Evaluate parentheses first, then multiplication, "
            "then addition and subtraction.\n"
            "For every two-digit multiplication, split the "
            "second factor into tens and ones.\n"
            "Use the distributive property to calculate "
            "the partial products separately, "
            "then add them together.\n"
            "Do not calculate two-digit products directly.\n"
            "Check your intermediate calculations.\n"
            "End with a separate line containing FINAL: "
            "followed by the integer answer."
        )

    # ========================================================
    # V8b: Two-operand decomposition
    # ========================================================

    elif mode == "grid":

        prompt = (
            f"Calculate {expression}.\n"
            "Use standard order of operations.\n"
            "For two-digit multiplication, split both factors "
            "into tens and ones.\n"
            "Calculate the four partial products separately "
            "and add them together.\n"
            "Then complete the remaining operations.\n"
            "Show compact intermediate calculations.\n"
            "Check addition and subtraction carefully.\n"
            "End with a separate line containing FINAL: "
            "followed by the integer answer."
        )

    # ========================================================
    # V8c: Compact partial-product method
    # ========================================================

    elif mode == "partial_products":

        prompt = (
            f"Calculate {expression}.\n"
            "Use standard order of operations.\n"
            "For two-digit multiplication, multiply the first "
            "factor by each digit of the second factor "
            "separately.\n"
            "Multiply the tens-digit product by ten, "
            "then add the ones-digit product.\n"
            "Check each partial product before continuing.\n"
            "Keep the working concise.\n"
            "End with a separate line containing FINAL: "
            "followed by the integer answer."
        )

    elif mode == "decompose_minimal":

        prompt = (
            f"Calculate {expression}.\n"
            "Solve the expression step by step.\n"
            "Evaluate parentheses first, then multiplication, "
            "then addition and subtraction.\n"
            "For multi-digit multiplication, split the second "
            "factor into tens and ones, calculate the partial "
            "products separately, and add them together.\n"
            "Check your intermediate calculations.\n"
            "End with a separate line containing FINAL: "
            "followed by the integer answer."
        )

    else:

        raise ValueError(
            f"Unknown prompt mode: {mode}"
        )

    return [
        {
            "role": "user",
            "content": prompt,
        }
    ]


# ============================================================
# Keep the original reward unchanged
# ============================================================

def reward_v8(completions, answer, **kwargs):

    return reward_v5(
        completions=completions,
        answer=answer,
        **kwargs,
    )


# ============================================================
# Display prompt templates
# ============================================================

if __name__ == "__main__":

    expression = "a * b - c"

    for mode in PROMPT_MODES:

        print("\n" + "=" * 60)
        print(f"Prompt mode: {mode}")
        print("=" * 60)

        print(
            messages(
                expression,
                mode=mode,
            )[0]["content"]
        )
