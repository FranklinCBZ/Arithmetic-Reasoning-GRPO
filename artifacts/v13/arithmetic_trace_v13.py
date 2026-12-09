
import ast


TRACE_STYLES = (
    "full",
    "compact",
    "minimal",
)


# ============================================================
# Place-value decomposition
# ============================================================

def place_parts(value):

    value = int(value)

    if value == 0:
        return [0]

    sign = -1 if value < 0 else 1

    parts = []

    for i, digit in enumerate(reversed(str(abs(value)))):

        part = sign * int(digit) * 10 ** i

        if part:
            parts.append(part)

    return list(reversed(parts))


def digit_and_scale(value):

    value = abs(int(value))

    if value == 0:
        return 0, 1

    scale = 1

    while value % 10 == 0:

        value //= 10
        scale *= 10

    return value, scale


# ============================================================
# Regrouping detection
# ============================================================

def addition_requires_carry(a, b):

    if a < 0 or b < 0:
        return False

    while a or b:

        if a % 10 + b % 10 >= 10:
            return True

        a //= 10
        b //= 10

    return False


def subtraction_requires_borrow(a, b):

    if a < 0 or b < 0 or a < b:
        return False

    while a or b:

        if a % 10 < b % 10:
            return True

        a //= 10
        b //= 10

    return False


# ============================================================
# Regrouping-aware addition
# ============================================================

def add_trace(a, b, lines, style="full"):

    result = a + b

    if (
        style != "full"
        or a < 0
        or b < 0
        or not addition_requires_carry(a, b)
    ):

        lines.append(f"{a}+{b}={result}")

        return result

    # Decompose the second operand by place value.

    parts = place_parts(b)

    current = a

    for part in parts:

        updated = current + part

        lines.append(
            f"{current}+{part}={updated}"
        )

        current = updated

    assert current == result

    return current


# ============================================================
# Regrouping-aware subtraction
# ============================================================

def subtract_trace(a, b, lines, style="full"):

    result = a - b

    if (
        style != "full"
        or a < 0
        or b < 0
        or a < b
        or not subtraction_requires_borrow(a, b)
    ):

        lines.append(f"{a}-{b}={result}")

        return result

    tens = (b // 10) * 10
    units = b % 10

    current = a

    if tens:

        updated = current - tens

        lines.append(
            f"{current}-{tens}={updated}"
        )

        current = updated

    if units:

        last_digit = current % 10

        # Bridge to the nearest lower multiple of ten.

        if 0 < last_digit < units:

            updated = current - last_digit

            lines.append(
                f"{current}-{last_digit}={updated}"
            )

            current = updated

            remaining = units - last_digit

            updated = current - remaining

            lines.append(
                f"{current}-{remaining}={updated}"
            )

            current = updated

        else:

            updated = current - units

            lines.append(
                f"{current}-{units}={updated}"
            )

            current = updated

    assert current == result

    return current


# ============================================================
# Elementary place-value multiplication
# ============================================================

def elementary_product(a, b, lines, style="full"):

    result = a * b

    if (
        style == "minimal"
        or a <= 0
        or b <= 0
    ):

        lines.append(f"{a}*{b}={result}")

        return result

    digit_a, scale_a = digit_and_scale(a)
    digit_b, scale_b = digit_and_scale(b)

    if digit_a > 9 or digit_b > 9:

        lines.append(f"{a}*{b}={result}")

        return result

    # Prefer the larger elementary digit.

    if digit_a < digit_b:

        digit_a, digit_b = digit_b, digit_a

    scale = scale_a * scale_b

    scaled_b = digit_b * scale

    # --------------------------------------------------------
    # Easy multiplication facts.
    # --------------------------------------------------------

    if (
        digit_a * digit_b < 10
        or digit_a in (1, 2, 5)
        or digit_b in (1, 2, 5)
    ):

        lines.append(f"{a}*{b}={result}")

        return result

    # --------------------------------------------------------
    # Nine: use 10 - 1.
    # Example: 9 * 60 = 600 - 60.
    # --------------------------------------------------------

    if digit_a == 9:

        anchor = 10 * scaled_b

        lines.append(
            f"10*{scaled_b}={anchor}"
        )

        lines.append(
            f"{anchor}-{scaled_b}={result}"
        )

        return result

    # --------------------------------------------------------
    # Six: use 5 + 1.
    # --------------------------------------------------------

    if digit_a == 6:

        anchor = 5 * scaled_b

        lines.append(
            f"5*{scaled_b}={anchor}"
        )

        lines.append(
            f"{anchor}+{scaled_b}={result}"
        )

        return result

    # --------------------------------------------------------
    # Seven: use 5 + 2.
    # --------------------------------------------------------

    if digit_a == 7:

        first = 5 * scaled_b
        second = 2 * scaled_b

        lines.append(
            f"5*{scaled_b}={first}"
        )

        lines.append(
            f"2*{scaled_b}={second}"
        )

        lines.append(
            f"{first}+{second}={result}"
        )

        return result

    # --------------------------------------------------------
    # Eight: use 10 - 2.
    # --------------------------------------------------------

    if digit_a == 8:

        first = 10 * scaled_b
        second = 2 * scaled_b

        lines.append(
            f"10*{scaled_b}={first}"
        )

        lines.append(
            f"2*{scaled_b}={second}"
        )

        lines.append(
            f"{first}-{second}={result}"
        )

        return result

    # Other cases retain direct elementary multiplication.

    lines.append(f"{a}*{b}={result}")

    return result


# ============================================================
# Multi-digit multiplication
# ============================================================

def multiply_trace(a, b, lines, style="full"):

    parts_a = place_parts(a)
    parts_b = place_parts(b)

    products = []

    for part_a in parts_a:

        for part_b in parts_b:

            product = elementary_product(

                part_a,

                part_b,

                lines,

                style=style,
            )

            products.append(product)

    current = products[0]

    for product in products[1:]:

        if product >= 0:

            current = add_trace(

                current,

                product,

                lines,

                style=style,
            )

        else:

            current = subtract_trace(

                current,

                abs(product),

                lines,

                style=style,
            )

    assert current == a * b

    return current


# ============================================================
# Safe expression-tree evaluation
# ============================================================

def evaluate_node(node, lines, style="full"):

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

            style=style,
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
            f"Unsupported node: {type(node)}"
        )

    left = evaluate_node(

        node.left,

        lines,

        style=style,
    )

    right = evaluate_node(

        node.right,

        lines,

        style=style,
    )

    if isinstance(node.op, ast.Add):

        return add_trace(

            left,

            right,

            lines,

            style=style,
        )

    if isinstance(node.op, ast.Sub):

        return subtract_trace(

            left,

            right,

            lines,

            style=style,
        )

    if isinstance(node.op, ast.Mult):

        return multiply_trace(

            left,

            right,

            lines,

            style=style,
        )

    raise ValueError(
        f"Unsupported operator: {type(node.op)}"
    )


# ============================================================
# Generate a verified training trace
# ============================================================

def build_trace(
    expression,
    official_answer,
    style="full",
):

    if style not in TRACE_STYLES:

        raise ValueError(
            f"Unsupported trace style: {style}"
        )

    tree = ast.parse(

        expression.strip(),

        mode="eval",
    )

    lines = []

    result = evaluate_node(

        tree.body,

        lines,

        style=style,
    )

    official_answer = int(official_answer)

    if result != official_answer:

        raise ValueError(

            f"Official answer mismatch: {expression}; "

            f"computed={result}, "

            f"expected={official_answer}"
        )

    lines.append(
        f"FINAL: {official_answer}"
    )

    return "\n".join(lines)


# ============================================================
# Unit tests -- not additional training examples
# ============================================================

if __name__ == "__main__":

    examples = [

        ("23 * 45 - 17", 1018),

        ("27 * 6", 162),

        ("(20 - 7) * 4", 52),

        ("14 + 3 * 6", 32),

        ("37 + 85", 122),

        ("52 - 38", 14),

        ("48 * 76 - 37", 3611),

        ("(-12) * 34", -408),

        ("0 * 35", 0),
    ]

    for expression, answer in examples:

        for style in TRACE_STYLES:

            print("\n" + "=" * 60)

            print(f"Expression: {expression}")

            print(f"Trace style: {style}")

            print(
                build_trace(
                    expression,
                    answer,
                    style=style,
                )
            )

    print("\nAll arithmetic trace tests passed.")
