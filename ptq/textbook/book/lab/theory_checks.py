"""Run with Python 3 and NumPy. All checks use small synthetic problems.

    python theory_checks.py

The scale sweep and blocked solver mirror the book. Their tests use
independent enumeration and direct constrained least squares, respectively.
"""

from itertools import product
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def best_step(w, h, bits, z, lo, hi):
    """Minimum diagonal loss and positive step with fixed zero point."""
    w, h = np.asarray(w, float), np.asarray(h, float)
    low, high = -z, (1 << bits) - 1 - z
    cuts = {lo, hi}
    for k in range(low, high):
        cuts.update(t for t in w / (k + 0.5) if lo < t < hi)
    edges = sorted(cuts)
    best = (np.inf, lo)
    for a, b in zip(edges, edges[1:]):
        q = np.clip(np.rint(w / ((a + b) / 2)), low, high)
        A = (h * q) @ q
        s = np.clip(((h * q) @ w) / A, a, b) if A else a
        best = min(best, (h @ (w - s * q)**2, s))
    return best


def enum_steps(w, h, bits, z, lo, hi):
    """Fit a bounded step to every code vector, with no nearest-code rule."""
    choices = list(product(range(-z, 2**bits - z), repeat=len(w)))
    q = np.array(choices, float)
    A = q**2 @ h
    B = q @ (h * w)
    steps = np.divide(B, A, out=np.zeros_like(B), where=A > 0)
    u = q * np.clip(steps, lo, hi)[:, None]
    return np.min((w - u)**2 @ h)


def nearest(w, s, z, bits):
    c = np.clip(np.rint(w / s) + z, 0, 2**bits - 1)
    return s * (c - z)


def gptq(W, K, decode, block=128):
    """Commit in natural order, returning decoded weights and total cost."""
    d = K.shape[0]
    L = np.linalg.cholesky(K[::-1, ::-1])
    T = np.linalg.solve(L, np.eye(d))[::-1, ::-1]
    V = W.astype(np.float64, copy=True)
    U = np.empty_like(V)
    total = 0.0
    for a in range(0, d, block):
        b = min(d, a + block)
        D = np.empty((len(V), b - a))
        for j in range(a, b):
            U[:, j] = decode(j, V[:, j])
            r = (V[:, j] - U[:, j]) / T[j, j]
            D[:, j-a] = r
            V[:, j:b] -= r[:, None] * T[j, j:b]
        V[:, b:] -= D @ T[a:b, b:]
        total += np.sum(D * D)
    return U, total


def refit_after_each_commitment(W, K, decode):
    """Recompute every free minimizer from W, fixed U and the original K."""
    V = W.copy()
    for j in range(W.shape[1]):
        V[:, j] = decode(j, V[:, j])
        p = j + 1
        if p == W.shape[1]:
            break
        rhs = (W[:, :p] - V[:, :p]) @ K[:p, p:]
        V[:, p:] = W[:, p:] + np.linalg.solve(K[p:, p:], rhs.T).T
    return V


class Scales(unittest.TestCase):
    def test_covering_and_clipping(self):
        w = np.array([1, 1, 1, 4])
        assert_allclose(best_step(w, [1]*4, 2, 0, 0.01, 5), [0.25, 1.25])
        weighted = best_step(w, [1, 1, 1, 4], 2, 0, 0.01, 5)
        assert_allclose(weighted[1], 51/39)
        w = np.array([1, 1, 1, 3.2])
        assert_allclose(np.sum((w - 1.55)**2), 3.63)
        assert_allclose(best_step(w, [1]*4, 1, 0, 0.01, 5), [3.0, 3.2])

    def test_every_interval_against_every_code(self):
        rng = np.random.default_rng(7)
        for bits in (1, 2, 3):
            for z in range(2**bits):
                for _ in range(7):
                    w = rng.integers(-8, 9, 4) / 4
                    h = rng.integers(0, 4, 4)
                    args = (w, h, bits, z, 0.1, 1.7)
                    cost, step = best_step(*args)
                    assert_allclose(cost, enum_steps(*args), atol=1e-12)
                    replay = nearest(w, step, z, bits)
                    assert_allclose(cost, h @ (w - replay)**2, atol=1e-12)

    def test_boundary_after_storage(self):
        s = 1/3
        stored = float(np.float16(s))
        self.assertEqual(stored, 0.333251953125)
        w = (s + stored) / 4
        self.assertEqual(nearest(w, s, 0, 2), 0)
        self.assertEqual(nearest(w, stored, 0, 2), stored)

    def test_joint_scales(self):
        w = np.array([1, 2, 1, 1])
        M = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        H = np.eye(4)
        H[1, 2] = H[2, 1] = 0.8
        s = np.linalg.solve(M @ H @ M.T, M @ H @ w)
        assert_allclose(s, [59/42, 26/21])
        e = w - s @ M
        assert_allclose(e @ H @ e, 17/42)


class Curvature(unittest.TestCase):
    def test_bias_and_transfer(self):
        error = 0.5 * np.array([1, 3])
        beta = error.mean()
        assert_allclose(np.mean(error**2), 1.25)
        assert_allclose(np.mean((error - beta)**2), 0.25)
        assert_allclose(np.mean((-error - beta)**2), 4.25)

    def test_logits_and_curvature(self):
        p = np.array([0.5, 0.5])
        D = np.diag(p) - np.outer(p, p)
        for delta, expected in (([1, 1], 0), ([0.1, -0.1], 0.005)):
            v = np.array(delta)
            q = np.exp(v) / np.exp(v).sum()
            kl = p @ np.log(p / q)
            assert_allclose(kl, np.log(np.cosh((v[0] - v[1])/2)))
            assert_allclose(0.5 * v @ D @ v, expected)

    def test_forced_column(self):
        H = np.array([[9, 2.97, 0], [2.97, 1, 0], [0, 0, 1]])
        costs = 1 / np.diag(np.linalg.inv(H))
        assert_allclose(costs[[0, 2]], [0.1791, 1.0])


class Solvers(unittest.TestCase):
    def test_two_orders(self):
        W = np.array([[0.44, 0.42]])
        H = np.array([[1, 0.8], [0.8, 1]])

        def binary(j, v):
            return nearest(v, 1.0, 0, 1)

        assert_allclose((W @ H @ W.T).item(), 0.66568)
        U, loss = gptq(W, H, binary)
        assert_array_equal(U, [[0, 1]])
        assert_allclose(loss, 0.12168)
        V, loss = gptq(W[:, ::-1], H[::-1, ::-1], binary)
        assert_array_equal(V[:, ::-1], [[1, 0]])
        assert_allclose(loss, 0.11368)

    def test_tiling_and_damping(self):
        rng = np.random.default_rng(9)
        W = rng.normal(size=(5, 11))
        X = rng.normal(size=(11, 7))
        H = X @ X.T / X.shape[1]
        damp = 0.03 * np.diag(H).mean()
        K = H + damp * np.eye(len(H))

        def decode(j, v):
            return nearest(v, 0.5 + 0.1 * (j // 3), 2, 2)

        expected = refit_after_each_commitment(W, K, decode)
        for width in (1, 3, 4, 11, 128):
            U, cost = gptq(W, K, decode, width)
            assert_array_equal(U, expected)
            E = W - U
            direct = np.sum((E @ X)**2) / X.shape[1]
            assert_allclose(cost, direct + damp * np.sum(E**2))


class Propagation(unittest.TestCase):
    def test_downstream_reachability(self):
        target = 1.3 * 2 * (20/13)
        legal = np.arange(4)
        assert_allclose(target, 4)
        self.assertEqual(np.argmin((2.6 - legal)**2), 3)
        self.assertEqual(np.min((target - 2 * legal)**2), 0)
        self.assertEqual(np.min((target - 3 * legal)**2), 1)

    def test_residual_projection(self):
        Z = np.eye(3)[:2]
        R = np.array([[1, 2, 3]])
        P = np.linalg.pinv(Z) @ Z
        assert_allclose(np.sum((R @ P)**2) / np.sum(R**2), 5/14)

        rng = np.random.default_rng(10)
        W, U = rng.normal(size=(2, 3, 5))
        X, Z = rng.normal(size=(2, 5, 9))
        Z[-1] = Z[0]
        R = W @ (X - Z)
        E = W - U
        H = Z @ Z.T / 9
        C = R @ Z.T / 9
        predicted = np.sum(R**2)/9 + 2*np.sum(E*C) + np.sum(E @ H * E)
        direct = np.sum((W @ X - U @ Z)**2)/9
        assert_allclose(predicted, direct)
        V = W + C @ np.linalg.pinv(H)
        assert_allclose(V, W + R @ np.linalg.pinv(Z))
        irreducible = np.sum((W @ X - V @ Z)**2)/9
        assert_allclose(irreducible + np.sum(((V - U) @ Z)**2)/9, direct)

    def test_ridge_and_mean_factor(self):
        Z = np.diag([1, 3])
        X = 2 * Z
        w = np.ones(2)
        H = Z @ Z.T / 2
        c = w @ (X - Z) @ Z.T / 2
        ridge = w + np.linalg.solve(H + 1.5*np.eye(2), c)
        mix = w + 0.5 * np.linalg.solve(H, c)

        def objective(u):
            return np.sum((w @ X - u @ Z)**2)/2 + 1.5*np.sum((w-u)**2)

        assert_allclose(ridge, [1.25, 1.75])
        assert_allclose(mix, [1.5, 1.5])
        assert_allclose([objective(ridge), objective(mix)], [1.5, 2])

    def test_joint_channel_edit(self):
        target = np.array([-1, -1])
        signals = np.array([[0.8, 0.9], [0.5, 0.5]])
        levels = np.array([-2, -1, 0, 1])
        pred = signals[:, None, :] * levels[None, :, None]
        losses = np.sum((target - pred)**2, axis=2)
        assert_allclose(losses[:, :2], [[1, 0.05], [0, 0.5]])
        continuous = signals @ target / np.sum(signals**2, axis=1)
        discrete = nearest(continuous, 1, 2, 2)
        assert_array_equal(discrete, levels[losses.argmin(axis=1)])


if __name__ == "__main__":
    unittest.main()
