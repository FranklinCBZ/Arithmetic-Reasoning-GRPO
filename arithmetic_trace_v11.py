
import ast


def integer_multiply_trace(a, b):

    lines = []

    # Handle zero and negative values safely.
    if a == 0 or b == 0:

        return 0, [f"{a} * {b} = 0"]

    if a < 0 or b < 0:

        result, lines = integer_multiply_trace(
            abs(a),
            abs(b),
        )

        if (a < 0) != (b < 0):

            result = -result

        lines.append(
            f"{a} * {b} = {result}"
        )

        return result, lines

    # Single-digit multiplication.
    if a < 10 and b < 10:

        result = a * b

        return result, [
            f"{a} * {b} = {result}"
        ]

    # Keep the larger number as the first operand.
    if a < b:
        a, b = b, a

    # --------------------------------------------------------
    # Multiply a multi-digit number by one digit.
    # Explicitly calculate carry values.
    # --------------------------------------------------------

    if b < 10:

        carry = 0
        digits = []

        for digit in reversed(str(a)):

            d = int(digit)

            previous_carry = carry

            total = d * b + previous_carry

            output_digit = total % 10
            carry = total // 10

            digits.append(str(output_digit))

            lines.append(
                f"{d}*{b}+{previous_carry}"
                f"={total}; "
                f"digit {output_digit}, carry {carry}"
            )

        if carry:

            digits.append(str(carry))

        result = int(
            "".join(reversed(digits))
        )

        lines.append(
            f"{a} * {b} = {result}"
        )

        assert result == a * b

        return result, lines

    # --------------------------------------------------------
    # Multi-digit multiplication using partial products.
    # --------------------------------------------------------

    parts = []

    for position, digit in enumerate(
        reversed(str(b))
    ):

        d = int(digit)

        if d == 0:
            continue

        partial, partial_lines = (
            integer_multiply_trace(a, d)
        )

        place_value = 10 ** position

        shifted = partial * place_value

        lines.extend(partial_lines)

        if position > 0:

            lines.append(
                f"{partial} * {place_value}"
                f" = {shifted}"
            )

        parts.append(shifted)

    result = sum(parts)

    if len(parts) > 1:

        addition = " + ".join(
            str(value) for value in parts
        )

        lines.append(
            f"{addition} = {result}"
        )

    lines.append(
        f"{a} * {b} = {result}"
    )

    assert result == a * b

    return result, lines


def evaluate_node(node, lines):

    # Integer constant
    if isinstance(node, ast.Constant):

        if type(node.value) is not int:

            raise ValueError(
                "Only integer constants are supported."
            )

        return node.value

    # Unary minus / plus
    if isinstance(node, ast.UnaryOp):

        value = evaluate_node(
            node.operand,
            lines,
        )

        if isinstance(node.op, ast.USub):
            return -value

        if isinstance(node.op, ast.UAdd):
            return value

        raise ValueError(
            "Unsupported unary operation."
        )

    if not isinstance(node, ast.BinOp):

        raise ValueError(
            f"Unsupported expression: {type(node)}"
        )

    left = evaluate_node(
        node.left,
        lines,
    )

    right = evaluate_node(
        node.right,
        lines,
    )

    if isinstance(node.op, ast.Add):

        result = left + right

        lines.append(
            f"{left} + {right} = {result}"
        )

    elif isinstance(node.op, ast.Sub):

        result = left - right

        lines.append(
            f"{left} - {right} = {result}"
        )

    elif isinstance(node.op, ast.Mult):

        result, multiplication_lines = (
            integer_multiply_trace(
                left,
                right,
            )
        )

        lines.extend(
            multiplication_lines
        )

    else:

        raise ValueError(
            f"Unsupported operator: {type(node.op)}"
        )

    return result


def build_trace(expression, official_answer):

    official_answer = int(official_answer)

    tree = ast.parse(
        expression.strip(),
        mode="eval",
    )

    lines = []

    calculated_answer = evaluate_node(
        tree.body,
        lines,
    )

    if calculated_answer != official_answer:

        raise ValueError(
            f"Official answer mismatch: "
            f"{expression}, "
            f"expected {official_answer}, "
            f"calculated {calculated_answer}"
        )

    lines.append(
        f"FINAL: {official_answer}"
    )

    return "\n".join(lines)


if __name__ == "__main__":

    # Unit tests only, not additional training examples.
    examples = [
        ("23 * 45 - 17", 1018),
        ("27 * 6", 162),
        ("(20 - 7) * 4", 52),
        ("14 + 3 * 6", 32),
    ]

    for expression, answer in examples:

        print("=" * 60)
        print(f"Expression: {expression}")
        print(build_trace(expression, answer))

    print("\nAll arithmetic trace tests passed.")
