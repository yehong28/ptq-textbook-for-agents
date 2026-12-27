"""Audit a fixed-grid, fixed-order weight-only quantizer. CPU, NumPy only."""

import numpy as np
from numpy.testing import assert_allclose


def fixture():
    """Return weights, column-major token data, decoded steps and a column order."""
    W = np.array([[.46, -.39, .23, .72], [-.32, .54, .38, -.65]])
    X = np.array([[1., 1., 2., -1., 2.], [1., 1., 2., -1., 1.],
                  [1., -2., 0., 1., -1.], [0., 2., 1., -1., 1.]])
    steps = np.repeat([[.35, .30], [.25, .40]], 2, axis=1)
    return W, X, steps, np.array([2, 0, 3, 1])


def conditional(W, K, V, fixed):
    """Recompute free entries in original coordinates with V[:, fixed] pinned."""
    fixed = np.asarray(fixed, dtype=int)
    free = np.setdiff1d(np.arange(W.shape[1]), fixed)
    result = np.asarray(V, dtype=float).copy()
    if free.size:
        rhs = (W[:, fixed] - V[:, fixed]) @ K[np.ix_(fixed, free)]
        result[:, free] = W[:, free] + np.linalg.solve(
            K[np.ix_(free, free)], rhs.T).T
    return result


def triangular(W, K, steps, order, qmax=3, *, transpose_bug=False):
    """Yield complete working matrices in original order after each commit."""
    order = np.asarray(order)
    if not np.array_equal(np.sort(order), np.arange(W.shape[1])):
        raise ValueError("Order must permute the input axis")
    metric = K[np.ix_(order, order)]
    A = np.linalg.solve(metric, np.eye(len(order)))
    T = np.linalg.cholesky((A + A.T) / 2).T
    if transpose_bug:
        T = T.T
    V = np.array(W[:, order], dtype=float)
    loss = 0.
    for i, j in enumerate(order):
        s = steps[:, j]
        chosen = s * np.clip(np.rint(V[:, i] / s), -qmax, qmax)
        r = (V[:, i] - chosen) / T[i, i]
        V[:, i] = chosen
        V[:, i+1:] -= np.outer(r, T[i, i+1:])
        loss += r @ r
        yield V[:, np.argsort(order)], loss


def audit(W, K, order, trace):
    """Accept (V, cumulative_loss) snapshots with all pending updates flushed."""
    fit, price, drift = [], [], []
    previous = W
    for i, (V, loss) in enumerate(trace):
        expected = conditional(W, K, V, order[:i+1])
        fit.append(np.max(abs(expected - V)))
        price.append(abs(loss - np.sum(((W - V) @ K) * (W - V))))
        drift.append(np.max(abs(V[:, order[:i]] - previous[:, order[:i]]),
                            initial=0.))
        previous = V.copy()
    if len(fit) != len(order):
        raise ValueError("Need one snapshot per column")
    return np.array([fit, price, drift])


def main():
    W, X, steps, order = fixture()
    H = X @ X.T / X.shape[1]
    K = H + .02 * H.trace() / len(H) * np.eye(len(H))
    good = list(triangular(W, K, steps, order))
    bad = list(triangular(W, K, steps, order, transpose_bug=True))
    assert_allclose(audit(W, K, order, good), 0., atol=1e-12)
    broken = audit(W, K, order, bad)
    assert broken[0, 0] > 1e-3 and broken[1, -1] > 1e-3
    assert not np.allclose(good[-1][0], bad[-1][0])
    scaled = list(triangular(W, 7 * K, steps, order))
    for (V, cost), (other, cost7) in zip(good, scaled):
        assert_allclose(V, other, atol=1e-12)
        assert_allclose(7 * cost, cost7)
    print("Correct trace matches every independent refit and loss.")
    print(f"Wrong triangle, free-weight gap after step 1 = {broken[0, 0]:.6f}")
    print(f"Wrong triangle, final loss discrepancy = {broken[1, -1]:.6f}")
    print("Scaling the metric by seven preserves codes and scales loss by seven.")


if __name__ == "__main__":
    main()
