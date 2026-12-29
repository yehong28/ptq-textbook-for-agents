"""Run python sample.py to compare direct and second-moment scores."""

from fractions import Fraction
from itertools import product


original = (-1, Fraction("-0.40"), Fraction("0.25"), 2)
A = (-1, 0, 0, 2)
B = (-1, -1, 0, 2)
C = (-1, 0, 0, 1)
repair = (-1, 0, 1, 2)

u = (1, 1, 1, 1)
v = (1, 1, -1, 1)
h = (0, 1, 0, -1)
x = (0, 1, 0, 0)


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def second_moment(inputs):
    # Each column lists the values at one position over the whole sample.
    columns = list(zip(*inputs))
    return [[Fraction(dot(i, j), len(inputs)) for j in columns] for i in columns]


def score(e, H):
    return dot(e, [dot(row, e) for row in H])


def compare(label, inputs):
    H = second_moment(inputs)
    losses = {}
    for row in product((-1, 0, 1, 2), repeat=4):
        e = [w - q for w, q in zip(original, row)]
        direct = sum((dot(original, t) - dot(row, t)) ** 2 for t in inputs)
        losses[row] = score(e, H)
        assert losses[row] == direct / len(inputs)

    gap = score([b - c for b, c in zip(B, C)], H)
    values = [losses[A], losses[B], losses[C], losses[repair], gap]
    print(f"{label:18}" + "".join(f"{float(value):9.4f}" for value in values))


def main():
    sample = [u] * 2 + [v] * 8
    print("Input second moments for two u and eight v")
    for row in second_moment(sample):
        print(" ".join(f"{float(value):5.1f}" for value in row))

    print("\nMean squared error for each row and mean squared disagreement of B and C")
    print(f"{'Inputs':18}{'A':>9}{'B':>9}{'C':>9}{'Repair':>9}{'B vs C':>9}")
    compare("Original ten", sample)
    compare("Four u, six v", [u] * 4 + [v] * 6)
    compare("Add h to ten", sample + [h])
    compare("One u, nine v", [u] + [v] * 9)
    compare("Add x, x, h to ten", sample + [x, x, h])


if __name__ == "__main__":
    main()
