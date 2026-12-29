"""Two bits and two possible orders. Run with python repair.py.

Swap the weights or try 58 copies of (1, 1) and 42 copies of (1, -1).
Fractions keep the arithmetic exact. We round only for display.
"""

from fractions import Fraction
from itertools import product

weights = (Fraction("0.44"), Fraction("0.42"))
inputs = [(1, 1)] * 9 + [(1, -1)]


def predict(row, x):
    return row[0] * x[0] + row[1] * x[1]


def loss(row):
    misses = [predict(weights, x) - predict(row, x) for x in inputs]
    return sum(miss**2 for miss in misses) / len(inputs)


def nearest(weight):
    """The only legal values are 0 and 1. Send ties to zero."""
    return int(weight > Fraction(1, 2))


def repair(first, damping=0):
    """Fit one input from the other, then use the fit to repair the row."""
    other = 1 - first
    cross = sum(x[first] * x[other] for x in inputs)
    energy = sum(x[other] ** 2 for x in inputs)
    denominator = energy + len(inputs) * damping
    multiplier = Fraction(cross, denominator) if denominator else 0

    bit = nearest(weights[first])
    shortfall = weights[first] - bit
    temporary = list(weights)
    temporary[first] = bit
    temporary[other] += shortfall * multiplier
    stored = tuple(nearest(w) for w in temporary)
    return multiplier, temporary, stored


def main():
    print("Bits    Mean squared output error")
    for row in product((0, 1), repeat=2):
        print(f"{row[0]}{row[1]}      {float(loss(row)):.6f}")

    for first, name in enumerate(("Left", "Right")):
        multiplier, temporary, stored = repair(first)
        print(f"\n{name} first, multiplier {float(multiplier):.4f}")
        print(f"  Temporary {tuple(map(float, temporary))}   error {float(loss(temporary)):.6f}")
        print(f"  Stored    {stored}       error {float(loss(stored)):.6f}")

    _, temporary, _ = repair(0, damping=Fraction("0.10"))
    print("\nLeft first with damping 0.10, before the second bit")
    print(f"  Temporary {tuple(map(float, temporary))}   error {float(loss(temporary)):.6f}")


if __name__ == "__main__":
    main()
