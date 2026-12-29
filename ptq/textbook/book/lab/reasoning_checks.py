"""Synthetic tests for long-trajectory quantization.

Run with Python 3 and NumPy. No checkpoints or generated model traces
are needed. The attention test compares block replay, a dense causal
reference and a history-discarding control.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose


def group_int4(W, size=128):
    groups = W.astype(np.float64).reshape(len(W), -1, size)
    peaks = np.abs(groups).max(axis=-1, keepdims=True)
    s = np.where(peaks == 0, 1, peaks / 7)
    codes = np.rint(groups / s).clip(-7, 7).astype(np.int8)
    return codes, s.astype(np.float16)


def kl(p, q):
    return np.sum(p * np.log(p / q))


def softmax(x):
    weights = np.exp(x - x.max())
    return weights / weights.sum()


def attention(q, K, V):
    alpha = softmax(K @ q / np.sqrt(len(q)))
    return alpha @ V, alpha


def decode_rows(rows):
    peak = np.max(np.abs(rows), axis=1, keepdims=True)
    s = np.where(peak == 0, 1, peak / 7)
    return np.rint(rows / s) * s


def reconstruct(Q, K, V, start, stop, prefix=True):
    """Build fresh quantized history for one attention block."""
    lo = 0 if prefix else start
    k = decode_rows(K[lo:stop])
    v = decode_rows(V[lo:stop])
    out = []
    for t in range(start, stop):
        size = t + 1 - lo
        y, _ = attention(Q[t], k[:size], v[:size])
        out.append(y)
    return np.array(out)


class ReasoningChecks(unittest.TestCase):
    def test_format(self):
        W = np.zeros((2, 128))
        W[0, :5] = (-7, -1.5, .5, 2.5, 7)
        codes, steps = group_int4(W)
        assert_allclose(codes[0, 0, :5], [-7, -2, 0, 2, 7])
        assert_allclose(steps, 1)
        assert_allclose(codes[1], 0)
        self.assertEqual((128 * 2 + 16) / 128, 2.125)

    def test_chain_rule(self):
        p = np.array([.9, .1])
        q = np.array([.6, .4])
        self.assertAlmostEqual(kl(p, q), .2263, places=4)
        # Two later conditionals per branch to test nonzero tail KL.
        P = np.array([[.8, .2], [.3, .7]])
        Q = np.array([[.4, .6], [.2, .8]])
        full = kl(p[:, None] * P, q[:, None] * Q)
        parts = kl(p, q) + p @ [kl(a, b) for a, b in zip(P, Q)]
        self.assertAlmostEqual(full, parts)

    def test_survival(self):
        lengths = np.array([100, 1000])
        p, q = np.array([.9, .1]), np.array([.6, .4])
        self.assertAlmostEqual(p @ lengths, 190)
        self.assertAlmostEqual(q @ lengths, 460)
        self.assertEqual(round(100 * ((q @ lengths) /
                                      (2 * p @ lengths) - 1)), 21)
        cap = 500
        for weights, cost, per_success in [(p, 140, 156), (q, 260, 433)]:
            S = weights @ (np.arange(1, cap + 1) < lengths[:, None] + 1)
            self.assertAlmostEqual(S.sum(), cost)
            acc = weights @ (lengths <= cap)
            self.assertEqual(round(cost / acc), per_success)
            self.assertAlmostEqual(weights @ np.minimum(lengths, cap), cost)

    def test_centered_curvature(self):
        rng = np.random.default_rng(7)
        g = rng.normal(size=(5, 2, 14))
        A = (g - g.mean(axis=1, keepdims=True)).reshape(-1, 14)
        F = A.T @ A / len(A)
        eig, u = np.linalg.eigh(A @ A.T / len(A))
        keep = eig > 1e-10
        directions = A.T @ u[:, keep] / np.sqrt(len(A) * eig[keep])
        assert_allclose((directions**2) @ eig[keep], np.diag(F))
        d = rng.normal(size=14)
        assert_allclose(d @ F @ d, np.var(g @ d, axis=1).mean())
        self.assertEqual(np.var([1, 3]), 1)
        self.assertEqual(np.var([2, 2]), 0)

    def test_prefix_and_derivative(self):
        rng = np.random.default_rng(17)
        Q, K, V = rng.normal(size=(3, 13, 8))
        ref = np.stack([attention(Q[i], K[:i+1], V[:i+1])[0]
                        for i in range(len(Q))])
        full = reconstruct(Q, K, V, 0, len(Q))
        blocks, reset, losses, sizes = [], [], [], []
        for start in range(0, len(Q), 4):
            end = min(start + 4, len(Q))
            part = reconstruct(Q, K, V, start, end)
            blocks.append(part)
            reset.append(reconstruct(Q, K, V, start, end, False))
            losses.append(np.mean((part - ref[start:end])**2))
            sizes.append(end - start)
        assert_allclose(np.vstack(blocks), full)
        self.assertGreater(np.linalg.norm(np.vstack(reset) - full), .01)
        assert_allclose(np.average(losses, weights=sizes),
                        np.mean((ref - full)**2))
        q, t = Q[-1], 3
        y, a = attention(q, K, V)
        dK, dV = np.zeros_like(K), np.zeros_like(V)
        dK[t], dV[t] = rng.normal(size=(2, len(q)))
        dy = a[t] * ((V[t] - y) * (q @ dK[t]) / np.sqrt(len(q)) + dV[t])
        eps = 1e-5
        high, _ = attention(q, K + eps * dK, V + eps * dV)
        low, _ = attention(q, K - eps * dK, V - eps * dV)
        assert_allclose((high - low) / (2 * eps), dy, atol=1e-9)

    def test_rank_one_correction(self):
        rng = np.random.default_rng(2)
        X = rng.standard_normal((7, 4))
        W = rng.standard_normal((5, 7))
        u = rng.normal(size=5)
        u /= np.linalg.norm(u)
        b = np.maximum(0, rng.normal(size=X.shape[1]))
        G = X @ X.T / X.shape[1] + .1 * np.eye(7)
        rho = .3
        t = np.linalg.solve(X @ X.T + rho * G, X @ b)
        adjusted = W - np.outer(u, t)
        assert_allclose(u @ (adjusted @ X - W @ X), -t @ X, atol=1e-12)
        loss = np.linalg.norm(X.T @ t - b)**2 + rho * t @ G @ t
        self.assertLessEqual(loss, b @ b + 1e-12)


if __name__ == "__main__":
    unittest.main()
