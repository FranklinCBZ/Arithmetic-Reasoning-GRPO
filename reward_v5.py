
from reward import (
    messages as original_messages,
    parse_answer,
    arithmetic_reward,
    INVALID,
)


def messages(expression, mode="direct"):

    if mode == "direct":
        return original_messages(expression)

    if mode == "reasoning":

        prompt = (
            f"Calculate {expression}.\n"
            "Solve the expression step by step.\n"
            "Evaluate parentheses first, then multiplication, "
            "then addition and subtraction.\n"
            "For multi-digit multiplication, break it into "
            "simpler products when useful.\n"
            "Check your intermediate calculations.\n"
            "End with a separate line containing FINAL: "
            "followed by the integer answer."
        )

        return [
            {
                "role": "user",
                "content": prompt,
            }
        ]

    raise ValueError(f"Unknown prompt mode: {mode}")


def reward_v5(completions, answer, **kwargs):

    # Keep the teacher's correctness-based reward
    # for our first V5 experiment.
    return arithmetic_reward(
        completions=completions,
        answer=answer,
        **kwargs,
    )


if __name__ == "__main__":

    print("Direct prompt:")
    print(messages("(43 - 17) * 6", "direct")[0]["content"])

    print("\nReasoning prompt:")
    print(messages("(43 - 17) * 6", "reasoning")[0]["content"])

    assert parse_answer("FINAL: 156") == 156

    assert parse_answer(
        "43 - 17 = 26\n"
        "26 * 6 = 156\n"
        "FINAL: 156"
    ) == 156

    assert parse_answer("156") == INVALID

    assert reward_v5(
        ["FINAL: 156", "FINAL: 155", "156"],
        [156, 156, 156],
    ) == [1.0, 0.1, 0.0]

    print("\nV5 parser and reward tests passed.")
