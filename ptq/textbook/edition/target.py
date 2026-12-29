"""Compare two layer decisions with fitting a whole block.

Run with python target.py. Try Fraction(15, 13) for the last weight.
"""

from fractions import Fraction
from itertools import product

levels = range(4)
last_weight = Fraction(20, 13)


def nearest(value):
    """Choose the smaller level in an exact tie."""
    return min(levels, key=lambda level: abs(value - level))


def best_pairs(arriving, target):
    outputs = {(a, b): arriving * a * b for a, b in product(levels, repeat=2)}
    errors = {pair: (target - y)**2 for pair, y in outputs.items()}
    best = min(errors.values())
    return [pair for pair, error in errors.items() if error == best]


def fit(inputs, targets):
    """Fit a real multiplier and round it to the nearest legal value."""
    products = sum(x * y for x, y in zip(inputs, targets))
    multiplier = Fraction(products, sum(x**2 for x in inputs))
    return nearest(multiplier)


def main():
    first = Fraction("1.3")
    middle = 2
    target = first * middle * last_weight
    arriving = nearest(first)
    print(f"First layer gives {arriving}. Final target is {target}.")
    for a in (middle, nearest(first * middle / arriving)):
        current = arriving * a
        b = nearest(target / current)
        print(f"Middle gives {current}. Last weight {b} gives {current * b}.")
    print("Best pairs for the whole block", best_pairs(arriving, target))

    inputs = [1, 2]
    targets = [2, 3]
    print("\nScoring both fits on the original token pairs")
    for order in (inputs, inputs[::-1]):
        weight = fit(order, targets)
        errors = [y - weight * x for x, y in zip(inputs, targets)]
        loss = sum(e**2 for e in errors) / len(errors)
        print(f"Fitted on {order}, stored {weight}, mean squared error {loss:g}")


if __name__ == "__main__":
    main()
