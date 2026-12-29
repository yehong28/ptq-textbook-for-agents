"""Small independent checks for scaling, rotations, codebooks and allocation.

Run with Python 3 and NumPy using "python representation_checks.py".
"""

from itertools import product
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def decode(x):
    step = np.max(np.abs(x)) / 3
    return np.rint(x / step).clip(-3, 3) * step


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


class RepresentationChecks(unittest.TestCase):
    def test_scaling(self):
        X = np.array([4., 1.])
        W = np.array([.75, 1.])
        result = []
        for d in (np.array([1., 1.]), np.array([2., 1.])):
            Z, A = X / d, W * d
            assert_allclose(A @ Z, 4.)
            result.append([decode(A) @ Z, decode(A) @ decode(Z)])
            residual = (A - decode(A)) @ Z + decode(A) @ (Z - decode(Z))
            assert_allclose(residual, W @ X - result[-1][1], atol=1e-14)
        assert_allclose(result, [[11 / 3, 4.], [4., 13 / 3]])
        errors = np.array([[1., -1.], [.4, .4]])
        assert_allclose((errors**2).sum(axis=1), [2., .32])
        assert_allclose(errors.sum(axis=1)**2, [0., .64])

    def test_rotation(self):
        B = np.array([[1., 1.], [1., -1.]])
        R = np.kron(B, B) / 2
        x = np.array([4., 0., 0., 0.])
        assert_allclose(R @ x, np.full(4, 2.))
        assert_allclose(R @ R @ x, x)
        G = np.arange(16).reshape(4, 4) / 16
        A = (G @ R.T - R @ G.T) / 2
        eta = 1e-6
        I = np.eye(4)
        T = np.linalg.solve(I + eta * A / 2, (I - eta * A / 2) @ R)
        assert_allclose(T.T @ T, I, atol=1e-14)
        slope = (G * (T - R)).sum() / eta
        assert_allclose(slope, -(A**2).sum(), atol=1e-8)

    def test_heads_and_positions(self):
        R = np.diag([1., -1.])
        q, k = np.eye(2)
        P = np.array([[0., -1.], [1., 0.]])
        assert_allclose([q @ P @ k, (R @ q) @ (R @ P @ k),
                         (R @ q) @ (P @ R @ k)], [-1., -1., 1.])
        rng = np.random.default_rng(22)
        V = rng.standard_normal((2, 9))
        for _ in range(4):
            p = rng.dirichlet(np.ones(9))
            Wo = rng.standard_normal((5, 2))
            assert_allclose(Wo @ R.T @ (R @ V) @ p, Wo @ V @ p)

    def test_vector_and_additive(self):
        E = np.array([1., 2.5]) - np.array([[1., 1.], [3., 3.]])
        X = np.array([[1., 1.], [2., -2.]])
        assert_allclose((E**2).sum(axis=1), [2.25, 4.25])
        assert_allclose(((E @ X)**2).mean(axis=1), [9., 5.])
        target = 4
        tables = ([0, 5], [0, 4])
        residual = target
        for table in tables:
            residual -= min(table, key=lambda v: abs(v - residual))
        self.assertEqual(residual**2, 1)
        self.assertEqual(min((target-sum(z))**2 for z in product(*tables)), 0)
        rate = 2 + (16 * 2 * 256 * 8 + 16 * 28672) / (28672 * 8192)
        self.assertAlmostEqual(rate, 2.00223, places=5)

    def test_feedback(self):
        X = np.array([[1., 1., 1., 1.], [1., 1., 1., -1.]])
        W = np.array([.9, -.41])
        first = (.75 * W[0] - W[1]) / 1.75
        saved = W[1] + .5 * (W[0] - first)
        refit = (.75 * W[0] - saved) / 1.75
        assert_allclose([first, saved, refit], [.62, -.27, .54])
        loss = lambda s: (((W - [s, -s]) @ X)**2).mean()
        frozen = .75 * (W[0] - refit)**2 + (saved + refit)**2
        assert_allclose([loss(first), frozen, loss(refit)],
                        [.1813, .1701, .1933])

    def test_allocation(self):
        sets = [set("abcgh"), set("dghijkl"), set("efijkl")]
        costs = [2, 3, 3]
        menus = [[("keep", 0, 0), (name, price, len(items))]
                 for name, price, items in zip("ABC", costs, sets)]
        self.assertEqual(allocate(menus, 6), (6, (13, ("keep", "B", "C"))))
        assert_array_equal([len(sets[i] | sets[j]) for i, j in
                            ((0, 1), (0, 2), (1, 2))], [10, 11, 9])
        self.assertEqual(4 * 32768 + 4 * 1025, 135172)
        self.assertEqual(64 * (2 * 1024 + 2), 131200)
        for budget in range(10):
            brute = max((sum(v[2] for v in options), -sum(v[1] for v in options))
                        for options in product(*menus)
                        if sum(v[1] for v in options) <= budget)
            cost, (score, _) = allocate(menus, budget)
            self.assertEqual(brute, (score, -cost))


if __name__ == "__main__":
    unittest.main()
