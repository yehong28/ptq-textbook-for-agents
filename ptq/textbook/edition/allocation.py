"""Run python allocation.py. Change the clue counts to try another sample."""

from fractions import Fraction as F
from itertools import combinations


sizes = {"A": 16, "B": 24, "C": 24}
weights = {name: [F("0.40")] + [1] * (n - 1) for name, n in sizes.items()}
counts = {"A": 3, "B": 1, "C": 2, "AB": 2, "BC": 4}
budget = 6


def example(clues, strong, needs_period):
    inputs = {name: [0] * n for name, n in sizes.items()}
    for name in clues:
        inputs[name][0] = 1
    inputs["A"][1] = int(strong)
    return inputs, needs_period


def sample():
    yield from [example("", False, False)] * 5
    yield from [example("", True, True)] * 3
    for clues, n in counts.items():
        for _ in range(n):
            yield example(clues, False, True)


def quantize(row, bits):
    step = F(1, 2) if bits == 3 else F(1)
    limit = 2**bits - 1
    codes = [max(0, min(limit, round(w / step))) for w in row]
    return [step * c for c in codes]


def correct(model, cases):
    total = 0
    for inputs, label in cases:
        score = sum(w * x for name, row in model.items()
                    for w, x in zip(row, inputs[name]))
        total += (score > F("0.25")) == label
    return total


def run(upgrades, cases):
    model = {k: quantize(row, 3 if k in upgrades else 2) for k, row in weights.items()}
    return correct(model, cases)


def cost(upgrades):
    # Every layer in this example occupies a whole number of bytes.
    return sum(sizes[k] // 8 for k in upgrades)


def gain_table(gains):
    previous = [0] * (budget + 1)
    for layer in sizes:
        price = cost(layer)
        current = previous.copy()
        for available in range(price, budget + 1):
            take = previous[available - price] + gains[layer]
            current[available] = max(previous[available], take)
        print(f"Through {layer}  {current}")
        previous = current
    return previous


def main():
    cases = list(sample())
    baseline = run("", cases)
    gains = {layer: run(layer, cases) - baseline for layer in sizes}
    print(f"Full precision {correct(weights, cases)}/{len(cases)}")
    print(f"Two bits       {baseline}/{len(cases)}")
    print("\nPredicted gains by budget, starting at zero extra bytes")
    table = gain_table(gains)
    print("\nUpgrades   Bytes   Predicted gain   Actual gain   Correct")
    choices = []
    for size in range(len(sizes) + 1):
        for group in combinations(sizes, size):
            name = "".join(group)
            if cost(name) > budget:
                continue
            predicted = sum(gains[k] for k in name)
            actual = run(name, cases)
            print(f"{name or 'None':8} {cost(name):7} {predicted:16} "
                  f"{actual - baseline:13} {actual:9}")
            choices.append((actual, predicted, name or "None"))
    assert max(p for _, p, _ in choices) == table[-1]
    best = max(n for n, _, _ in choices)
    print("Best tested choice:", ", ".join(k for n, _, k in choices if n == best))


if __name__ == "__main__":
    main()
