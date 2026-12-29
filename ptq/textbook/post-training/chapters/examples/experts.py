"""Numerical checks for Mixture-of-experts quantization.

Run with Python and NumPy. All examples are synthetic. This script does
not require a model checkpoint or reproduce benchmark measurements.
"""

from itertools import permutations, product

import numpy as np
from numpy.testing import assert_allclose


def route(scores, k=2, keep=None):
    """Normalize logits on the selected experts. Ties favor lower indices."""
    scores = np.asarray(scores, dtype=float)
    if keep is None:
        keep = np.argsort(-scores, kind="stable")[:k]
    weights = np.zeros_like(scores)
    weights[keep] = np.exp(scores[keep] - scores[keep].max())
    return weights / weights.sum()


def replay():
    f = np.array([5., 0., 7.])
    quant = np.array([4., 3., 6.])
    old, new = np.log([3., 1., .9]), np.log([3., 2., 3.])
    g = route(old)
    same_pair = route(new, keep=np.flatnonzero(g))
    changed = route(new)
    answers = [g @ f, g @ quant, same_pair @ quant, changed @ quant]
    assert_allclose(answers, [3.75, 3.75, 3.6, 5.])
    assert_allclose(np.diff(answers), [0., -.15, 1.4])
    assert_allclose(g @ [5., 3., 6.], 4.5)
    errors = g * (f - quant)
    isolated = errors @ errors
    cross = errors.sum() ** 2 - isolated
    assert_allclose([isolated, cross], [1.125, -1.125])
    assert_allclose((g @ (f - [4., -3., 6.])) ** 2, 2.25)

    # Add an input shift as a third intervention.
    shifted = quant + np.array([.25, -.2, .1])
    terms = [g @ (f - quant), (g - changed) @ quant,
             changed @ (quant - shifted)]
    assert_allclose(sum(terms), g @ f - changed @ shifted)
    # A replacement expert receives its own renormalized coefficient.
    replace_b = route(old, keep=[0, 2]) @ quant
    zero_b = g @ [4., 0., 6.]
    assert_allclose([replace_b, zero_b], [58 / 13, 3.])
    print("Four replay outputs", np.round(answers, 3))
    print("Isolated and interaction terms", isolated, cross)
    print("Replace B or zero B", round(replace_b, 4), zero_b)


def weighted_moment(X, g, n, power=1):
    g = np.asarray(g, dtype=float)
    assert g.shape == (X.shape[1],) and np.all(g >= 0)
    assert n > 0 and X.shape[1] <= n and power in (1, 2)
    Z = X * (g ** (power / 2))[None, :]
    return (Z @ Z.T) / n


def calibration():
    X = np.eye(2)
    E = np.array([0., 10.])
    assert_allclose([(E @ X[:, 0]) ** 2, np.mean((E @ X) ** 2)], [0, 50])
    p = np.array([.05, .90, .05])
    entropy = -p @ np.log2(p)
    assert_allclose(entropy, .569, atol=.0001)
    g = np.array([.8, .2])
    candidates = np.array([[0., 3.], [1., 0.]])
    for power, expected in [(1, [1.8, .8]), (2, [.36, .64])]:
        H = weighted_moment(X, g, 2, power)
        empty = weighted_moment(X[:, :0], [], 3, power)
        assert_allclose(empty, np.zeros((2, 2)))
        assert_allclose((2 * H + 3 * empty) / 5, weighted_moment(X, g, 5, power))
        # Undo the common divisor to match the chapter's loss sums.
        costs = 2 * np.diag(candidates @ H @ candidates.T)
        assert_allclose(costs, expected)
        assert_allclose(costs, (candidates @ X) ** 2 @ g ** power)
        print(f"Affinity power {power}, candidate loss sums", costs)

    # MoPEQ's printed proxy is ||w||, without the square.
    w = np.array([1., 2., -3.])
    norm = np.linalg.norm(w)
    K = np.eye(w.size) / norm - np.outer(w, w) / norm**3
    probes = np.array(list(product([-1., 1.], repeat=w.size)))
    trace = np.mean(np.sum((probes @ K) * probes, axis=1))
    assert_allclose(trace, (w.size - 1) / norm)
    assert_allclose(K @ w, 0., atol=1e-15)


def allocation():
    table = np.array([[30, 4, 3], [12, 9, 1], [5, 4, 3]])

    def cost(bits):
        return sum(row[b - 1] for row, b in zip(table, bits))

    feasible = list(permutations((1, 2, 3)))
    winner = min(feasible, key=cost)
    assert winner == (2, 3, 1)
    assert cost(winner) == 10 and cost((3, 2, 1)) == 17
    print("Best allocation and cost", winner, cost(winner))
    gains = np.array([2, 5])
    assert (gains * [2, 1]).argmax() == 1
    assert (gains * [4, 1]).argmax() == 0
    costs = np.array([[8, 7], [10, 1]])
    assert costs.sum(axis=1).argmin() == 1
    assert costs.max(axis=1).argmin() == 0


def check_vector_identities():
    rng = np.random.default_rng(12)
    g = route(rng.normal(size=7), k=4)
    delta = rng.normal(size=(7, 5))
    gap = g @ np.sum(delta**2, axis=1) - np.linalg.norm(g @ delta)**2
    pairwise = sum(g[i] * g[j] * np.linalg.norm(delta[i] - delta[j])**2
                   for i in range(7) for j in range(i))
    assert_allclose(gap, pairwise)
    assert gap >= 0

    X = rng.normal(size=(3, 7))
    scale = np.exp(rng.normal(size=3))
    # Both the router and the experts consume the rescaled inputs.
    for rows in (7, 5):
        W = rng.normal(size=(rows, 3))
        assert_allclose((W * scale) @ (X / scale[:, None]), W @ X)
    router = np.array([[1., 0.], [0., 0.], [2., 1.]])
    direction = router[0] - router[1]
    assert_allclose(router @ direction, [1., 0., 2.])

    # A single spectral direction gives a rank-one error matrix.
    eps = rng.normal(size=5)
    phi = rng.normal(size=3)
    phi /= np.linalg.norm(phi)
    E = 2 * np.outer(eps, phi)
    H = weighted_moment(X, g, 7)
    direct = np.sum(g * np.sum((E @ X)**2, axis=0)) / 7
    assert_allclose(direct, np.trace(E @ H @ E.T))
    assert_allclose(direct, 4 * (phi @ H @ phi) * (eps @ eps))

    residual = np.diag([3., 2.])
    H = np.diag([.01, 1.])
    costs = []
    for correction in (np.diag([3., 0.]), np.diag([0., 2.])):
        E = residual - correction
        costs.append(np.trace(E @ H @ E.T))
    assert_allclose(costs, [4., .09])
    print("Output costs of the two rank-one corrections", costs)


if __name__ == "__main__":
    replay()
    calibration()
    allocation()
    check_vector_identities()
    print("All expert checks passed.")
