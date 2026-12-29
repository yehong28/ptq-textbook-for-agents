"""Fit a step, then try two ways of decoding the same byte.

Run with python levels.py. Change copies_of_v to any integer from 0 to 10.
Fractions keep the arithmetic exact until we print the results.
"""

from fractions import Fraction

copies_of_v = 7


def decode(codes, step, zero):
    return tuple(step * (c - zero) for c in codes)


def fit_step(weights, codes, zero):
    """Find a positive step for fixed codes when the votes allow it."""
    q = [c - zero for c in codes]
    votes = sum(value**2 for value in q)
    total = sum(w * value for w, value in zip(weights, q))
    if votes == 0 or total <= 0:
        raise ValueError("These votes give no unique positive step.")
    return Fraction(total, votes)


def weight_error(weights, row):
    return sum((w - value)**2 for w, value in zip(weights, row))


def predict(row, inputs):
    return sum(w * x for w, x in zip(row, inputs))


def main():
    weights = (1, 1, 1, 4)
    codes = (1, 1, 1, 3)
    print("Step and total squared weight error")
    for step in (Fraction(4, 3), fit_step(weights, codes, 0)):
        row = decode(codes, step, 0)
        print(f"Step {step} gives error {weight_error(weights, row)}")

    weights = (-1, Fraction("-0.40"), Fraction("0.25"), 2)
    codes = (0, 1, 1, 3)
    half = Fraction(1, 2)
    shared = decode(codes, half, 1)
    split = decode(codes[:2], half, 2) + decode(codes[2:], 1, 1)

    u = (1, 1, 1, 1)
    v = (1, 1, -1, 1)
    batch = [u] * (10 - copies_of_v) + [v] * copies_of_v
    targets = [predict(weights, x) for x in batch]
    mean = sum(targets) / len(batch)
    print(f"\nWith {copies_of_v} copies of v, the best constant is {float(mean):.2f}.")
    print("Layout       On u   On v   Mean squared output error")
    for name, row in [("26 bits", shared), ("44 bits", split)]:
        errors = [y - predict(row, x) for y, x in zip(targets, batch)]
        loss = sum(error**2 for error in errors) / len(batch)
        a, b = predict(row, u), predict(row, v)
        print(f"{name:12} {float(a):.2f}   {float(b):.2f}   {float(loss):.4f}")


if __name__ == "__main__":
    main()
