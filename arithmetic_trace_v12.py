
import ast


# ============================================================
# Place-value decomposition
# ============================================================

def place_parts(value):

    value = int(value)

    if value == 0:
        return [0]

    sign = -1 if value < 0 else 1

    digits = str(abs(value))

    parts = []

    for i, digit in enumerate(digits):

        power = len(digits) - i - 1

        part = (
            sign
            * int(digit)
            * 10 ** power
        )

        if part != 0:
            parts.append(part)

    return parts


# ============================================================
# Sequential addition
# ============================================================

def sum_parts(parts, lines):

    if not parts:
        return 0

    total = parts[0]

    for part in parts[1:]:

        result = total + part

        if part < 0:
            lines.append(
                f"{total}-{abs(part)}={result}"
            )
        else:
            lines.append(
                f"{total}+{part}={result}"
            )

        total = result

    return total


# ============================================================
# FOIL multiplication
# ============================================================

def multiply_trace(a, b, lines):

    parts_a = place_parts(a)
    parts_b = place_parts(b)

    products = []

    # Four products for two nonzero two-digit factors.
    # More generally, multiply every nonzero place-value
    # component of the first operand by each component
    # of the second operand.

    for part_a in parts_a:

        for part_b in parts_b:

            product = part_a * part_b

            lines.append(
                f"{part_a}*{part_b}={product}"
            )

            products.append(product)

    result = sum_parts(
        products,
        lines,
    )

    assert result == a * b

    return result


# ============================================================
# Addition with place-value decomposition
# ============================================================

def addition_trace(a, b, lines):

    tens_a = (a // 10) * 10
    units_a = a % 10

    tens_b = (b // 10) * 10
    units_b = b % 10

    tens_sum = tens_a + tens_b
    units_sum = units_a + units_b

    result = tens_sum + units_sum

    lines.append(
        f"{tens_a}+{tens_b}={tens_sum}"
    )

    lines.append(
        f"{units_a}+{units_b}={units_sum}"
    )

    lines.append(
        f"{tens_sum}+{units_sum}={result}"
    )

    assert result == a + b

    return result


# ============================================================
# Subtraction with place-value decomposition
# ============================================================

def subtraction_trace(a, b, lines):

    tens_a = (a // 10) * 10
    units_a = a % 10

    tens_b = (b // 10) * 10
    units_b = b % 10

    tens_diff = tens_a - tens_b
    units_diff = units_a - units_b

    lines.append(
        f"{tens_a}-{tens_b}={tens_diff}"
    )

    lines.append(
        f"{units_a}-{units_b}={units_diff}"
    )

    result = sum_parts(
        [tens_diff, units_diff],
        lines,
    )

    assert result == a - b

    return result


# ============================================================
# Evaluate supported arithmetic expressions
# ============================================================

def evaluate_node(node, lines, root=False):

    if isinstance(node, ast.Constant):

        if type(node.value) is not int:
            raise ValueError(
                "Only integer constants are supported."
            )

        return node.value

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

    # Apply place-value addition/subtraction only
    # to standalone simple arithmetic questions.
    # Keep intermediate sums compact.

    simple_expression = (
        root
        and isinstance(node.left, ast.Constant)
        and isinstance(node.right, ast.Constant)
        and 0 <= left <= 99
        and 0 <= right <= 99
    )

    if isinstance(node.op, ast.Add):

        if simple_expression:

            return addition_trace(
                left,
                right,
                lines,
            )

        result = left + right

        lines.append(
            f"{left}+{right}={result}"
        )

    elif isinstance(node.op, ast.Sub):

        if simple_expression:

            return subtraction_trace(
                left,
                right,
                lines,
            )

        result = left - right

        lines.append(
            f"{left}-{right}={result}"
        )

    elif isinstance(node.op, ast.Mult):

        return multiply_trace(
            left,
            right,
            lines,
        )

    else:

        raise ValueError(
            f"Unsupported operator: {type(node.op)}"
        )

    return result


# ============================================================
# Construct a verified supervised target
# ============================================================

def build_trace(expression, official_answer):

    tree = ast.parse(
        expression.strip(),
        mode="eval",
    )

    lines = []

    result = evaluate_node(
        tree.body,
        lines,
        root=True,
    )

    official_answer = int(official_answer)

    if result != official_answer:

        raise ValueError(
            f"Answer mismatch: {expression}; "
            f"computed={result}, "
            f"official={official_answer}"
        )

    lines.append(
        f"FINAL: {official_answer}"
    )

    return "\n".join(lines)


# ============================================================
# Unit tests only
# ============================================================

if __name__ == "__main__":

    examples = [

        ("23 * 45 - 17", 1018),

        ("27 * 6", 162),

        ("(20 - 7) * 4", 52),

        ("14 + 3 * 6", 32),

        ("37 + 85", 122),

        ("52 - 38", 14),

        ("40 * 70", 2800),

        ("(-12) * 34", -408),

        ("0 * 35", 0),
    ]

    for expression, answer in examples:

        print("\n" + "=" * 60)

        print(f"Expression: {expression}")

        print(build_trace(expression, answer))

    print("\nAll arithmetic trace tests passed.")
