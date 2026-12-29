"""Numerical checks for Mixed precision and sparse exceptions.

Run with Python 3.10 or newer.

    python mixed_precision.py

Only the Python standard library is required. The examples are constructed
problems. The final arithmetic check uses the reported RampQ table, without
rerunning the authors' model experiment.
"""

from fractions import Fraction as F
from itertools import combinations, product
from math import exp, isclose, log2, sqrt
from random import Random
from struct import pack, unpack


def allocate(menus, budget):
    states = {0: (0, ())}
    for menu in menus:
        new = {}
        for used, (gain, path) in states.items():
            for name, cost, delta in menu:
                total = used + cost
                if total > budget:
                    continue
                score = gain + delta
                if total not in new or score > new[total][0]:
                    new[total] = score, path + (name,)
        states = new
    best = max(states, key=lambda t: (states[t][0], -t))
    return best, states[best]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def loss(u, rare_weight=1):
    """Evaluate on tokens directly, independently of the quadratic form."""
    w = (F(7, 5), F(3, 4))
    inputs = [(1, 2)] * 19 + [(1, -2)]
    importance = [1] * 19 + [rare_weight]
    residuals = [dot(w, x) - dot(u, x) for x in inputs]
    error = dot(importance, [v * v for v in residuals]) / sum(importance)
    return residuals[0], residuals[-1], error


def projection_checks():
    cases = [
        ((1, 1), (-10, 90, 500)),
        ((F(7, 5), 1), (-50, 50, 2500)),
        ((1, F(3, 4)), (40, 40, 1600)),
        ((1, F(93, 100)), (4, 76, 304)),
    ]
    print("Weights                  common     rare     mean squared error")
    for u, (common, rare, expected) in cases:
        result = loss(u)
        assert result == (F(common, 100), F(rare, 100), F(expected, 10000))
        name = "(" + ", ".join(f"{float(z):.2f}" for z in u) + ")"
        print(f"{name:<22} {float(result[0]):8.2f} {float(result[1]):8.2f}"
              f" {float(result[2]):17.4f}")

    inputs = [(1, 2)] * 19 + [(1, -2)]
    a = F(sum(x * x for x, y in inputs), len(inputs))
    b = F(sum(x * y for x, y in inputs), len(inputs))
    c = F(sum(y * y for x, y in inputs), len(inputs))
    assert (a, b, c) == (1, F(9, 5), 4)
    e1, e2 = F(2, 5), F(-1, 4)
    assert (a * e1**2, c * e2**2, 2 * b * e1 * e2) == (
        F(16, 100), F(25, 100), F(-36, 100)
    )
    inv11 = c / (a * c - b * b)
    optimal = F(3, 4) + b * e1 / c
    assert optimal == F(93, 100)
    assert e1**2 / inv11 == loss((1, optimal))[2]
    assert loss((1, optimal), 19)[2] == F(2896, 10000)
    assert loss((1, F(3, 4)), 19)[2] == F(16, 100)
    for importance, expected in [(1, 93), (19, 75)]:
        best = min(range(201), key=lambda j: loss((1, F(j, 100)), importance)[2])
        assert best == expected

    # A real side entry has a dtype. The decimal optimum above precedes casting.
    half = unpack("e", pack("e", float(optimal)))[0]
    half_loss = loss((1, F(half)))[2]
    assert loss((1, optimal))[2] <= half_loss < loss((1, 1))[2]
    print(f"FP16 compensated entry {half:.9f}, loss {float(half_loss):.9f}")


def curvature_checks():
    # The two eigenvalues are 1 and 99. Enumerate every sign probe.
    K = ((50, 49), (49, 50))
    quad = lambda v: dot(v, [dot(row, v) for row in K])
    assert quad((1, -1)) / 2 == 1
    assert quad((1, 1)) / 2 == 99
    samples = [quad(v) for v in product((-1, 1), repeat=2)]
    assert sum(samples) / len(samples) == 100
    assert sum(samples) / len(samples) / 2 == 50

    # Check the derivative of a score before softmax using scalar values.
    scores = [0.4, -0.6, 0.2]
    values = [0.5, -1.1, 2.3]

    def attention(logits):
        masses = [exp(x) for x in logits]
        probs = [mass / sum(masses) for mass in masses]
        return probs, dot(probs, values)

    weights, y = attention(scores)
    h = 1e-5
    for j, val in enumerate(values):
        plus, minus = scores.copy(), scores.copy()
        plus[j] += h
        minus[j] -= h
        fd = (attention(plus)[1] - attention(minus)[1]) / (2 * h)
        assert isclose(fd, weights[j] * (val - y), abs_tol=1e-9)


def dictionary_and_rate_checks():
    w, f = [0, 0, 3], [1, 1, 8]
    unweighted = F(sum(w), len(w))
    weighted = F(dot(w, f), sum(f))
    score = lambda v: dot(f, [(x - v) ** 2 for x in w])
    assert (unweighted, weighted) == (1, F(12, 5))
    assert (score(unweighted), score(weighted)) == (34, F(72, 5))
    assert dot(w[:2], f[:2]) == 0

    m, d = 1024, 4096
    count = m * d
    groups = count // 128
    assert count == 4194304 and groups == 32768
    codes, metadata = count // 2, groups * (2 + 1)
    assert (codes, metadata) == (2097152, 98304)
    assert (codes + metadata) * 8 / count == 4.1875
    sparse_count, protected_columns = 32768, 64
    sparse_values = sparse_count * 2
    sparse_index = sparse_count * 2 + 4 * (m + 1)
    column_values = protected_columns * m * 2
    column_index = protected_columns * 2
    assert (sparse_values, sparse_index) == (65536, 69636)
    assert (column_values, column_index) == (131072, 128)
    assert sparse_values + sparse_index == 135172
    assert column_values + column_index == 131200
    assert 4 * 512 < 2 * m + 2 < 4 * 513
    print("Extra bytes for scattered entries and columns",
          sparse_values + sparse_index, column_values + column_index)

    assert 128 * (2 * 4 + 6 * 3 + 2 * 2) == 3840
    assert (30 * 4 + 70 * 3) / 100 == 3.3
    assert (8 + 7 * 4) / 8 == 4.5
    x1, x2 = 2.1, 1.9
    z1, z2 = (x1 + x2) / sqrt(2), (x1 - x2) / sqrt(2)
    assert isclose(x1 * x1 + x2 * x2, z1 * z1 + z2 * z2)
    assert z1 * z1 > z2 * z2

    # Continuous equal-loss solution and exhaustive legal bit splits.
    def distortion(pair):
        return 16 * 4.0 ** (-pair[0]) + 4.0 ** (-pair[1])

    optimum = min([(i, 6 - i) for i in range(7)], key=distortion)
    assert optimum == (4, 2)
    assert optimum[0] - optimum[1] == log2(16) / 2
    assert distortion(optimum) == 0.125
    assert distortion((3, 3)) == 17 / 64


def allocation_checks():
    recovered = {"A": set("abcgh"), "B": set("dghijkl"), "C": set("efijkl")}
    one_mib = 2**20
    units = {"A": 16, "B": 24, "C": 24}
    costs = {k: n * 2**20 // 8 // one_mib for k, n in units.items()}
    assert costs == {"A": 2, "B": 3, "C": 3}
    menus = [[("keep", 0, 0), (name, costs[name], len(items))]
             for name, items in recovered.items()]
    assert allocate(menus, 6) == (6, (13, ("keep", "B", "C")))
    rank = sorted(costs, key=lambda k: -len(recovered[k]) / costs[k])
    assert rank == ["A", "B", "C"]
    assert sum(costs[k] for k in rank[:2]) == 5
    assert sum(len(recovered[k]) for k in rank[:2]) == 12
    totals = {a + b: 80 + len(recovered[a] | recovered[b])
              for a, b in combinations(recovered, 2)}
    assert totals == {"AB": 90, "AC": 91, "BC": 89}
    assert totals["BC"] - 80 - 7 - 6 == -4
    print("Additive optimum", allocate(menus, 6))
    print("Actual correct answers for each pair", totals)

    # Cross-check the dynamic program on menus with ties and negative gains.
    rng = Random(2026)
    for _ in range(30):
        menus = [[("keep", 0, 0)] + [
            (j, rng.randint(1, 6), rng.randint(-2, 9)) for j in range(3)
        ] for _ in range(4)]
        for budget in range(9):
            candidates = [(sum(v[2] for v in p), -sum(v[1] for v in p))
                          for p in product(*menus)]
            brute = max((gain, neg) for gain, neg in candidates if -neg <= budget)
            used, (score, _) = allocate(menus, budget)
            assert brute == (score, -used)


def recovery_checks():
    # A diagonal matrix with nonnegative diagonal has exactly these singular values.
    for sigma, initial, repaired in [((4, 0), 16, 0), ((2, 2), 8, 4)]:
        assert dot(sigma, sigma) == initial
        assert initial - max(sigma)**2 == repaired
    # Reported C4 perplexities from RampQ, Table 10, kept in hundredths.
    for before, after, final, changes in [
        (786, 781, 756, (5, 25)),
        (749, 715, 712, (34, 3)),
        (726, 698, 687, (28, 11)),
    ]:
        assert (before - after, after - final) == changes


if __name__ == "__main__":
    projection_checks()
    curvature_checks()
    dictionary_and_rate_checks()
    allocation_checks()
    recovery_checks()
    print("All checks passed.")
