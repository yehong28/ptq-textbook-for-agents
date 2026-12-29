"""Small NumPy reference for the proposed gate/up calibration experiment.

One call per MoE layer. Use the *actual* top-k IDs for the rows of x.
Moment matrices are uncentered, undamped and normalized per routed token.
Run this file directly for two deterministic synthetic checks.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SharedMoments:
    residual: np.ndarray   # [width, width]
    beta: np.ndarray       # [experts + 1, width], including the intercept
    conditional: np.ndarray  # [experts, experts + 1, experts + 1]
    counts: np.ndarray

    def matrix(self, expert):
        """Reconstruct just one dense matrix. Zero-count experts use the pool."""
        if not 0 <= expert < len(self.counts):
            raise IndexError(expert)
        return self.residual + self.beta.T @ self.conditional[expert] @ self.beta


def fit(x, logits, routed):
    """Fit on one calibration split, with no validation or test inputs.

    x is [tokens, width] and logits is [tokens, experts] before softmax.
    routed is [tokens, k] with distinct integer expert indices per token.
    This CPU reference uses float64 and a direct least-squares solve. Start
    with a short trace before using longer contexts or porting to an XPU.
    """
    x = np.asarray(x, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    routed = np.asarray(routed)
    if any(a.ndim != 2 or not a.size for a in (x, logits, routed)):
        raise ValueError("expected three nonempty matrices")
    n, experts = logits.shape
    if len(x) != n or len(routed) != n:
        raise ValueError("token rows must align")
    if not np.isfinite(x).all() or not np.isfinite(logits).all():
        raise ValueError("nonfinite input")
    if (routed.dtype.kind not in "iu" or routed.min() < 0 or
            routed.max() >= experts or
            np.any(np.diff(np.sort(routed, axis=1), axis=1) == 0)):
        raise ValueError("expected distinct, in-range integer IDs per row")

    z = np.column_stack((np.ones(n), logits))
    beta = np.linalg.lstsq(z, x, rcond=None)[0]
    r = x - z @ beta
    residual = (r.T @ r) / n
    pooled_z = (z.T @ z) / n
    conditional = np.empty((experts, experts + 1, experts + 1))
    counts = np.bincount(routed.astype(np.int64).ravel(), minlength=experts)
    for e, count in enumerate(counts):
        if count:
            ze = z[np.any(routed == e, axis=1)]
            conditional[e] = (ze.T @ ze) / count
        else:
            conditional[e] = pooled_z
    return SharedMoments(residual, beta, conditional, counts)


def _check():
    # Signs determine routing. Each magnitude occurs with both noise signs.
    t = np.repeat([-2., -1., 1., 2.], 2)
    noise = np.tile([-1., 1.], 4)
    logits = np.column_stack((t, -t, np.zeros_like(t)))
    ids = logits.argmax(axis=1, keepdims=True)
    x = np.column_stack((t, 1. + noise))
    model = fit(x, logits, ids)
    for e in (0, 1):
        xe = x[ids[:, 0] == e]
        np.testing.assert_allclose(model.matrix(e), xe.T @ xe / len(xe), atol=1e-12)
    np.testing.assert_allclose(model.matrix(2), x.T @ x / len(x), atol=1e-12)
    print("Shared residuals: matched both routed moments and the unrouted fallback.")

    # Residual variance now depends on the route, despite zero conditional mean.
    x[:, 1] = np.where(t > 0, 1., 3.) * noise
    model = fit(x, logits, ids)
    predicted = [model.matrix(e)[1, 1] for e in (0, 1)]
    actual = [np.mean(x[ids[:, 0] == e, 1] ** 2) for e in (0, 1)]
    np.testing.assert_allclose(predicted, [5., 5.], atol=1e-12)
    np.testing.assert_allclose(actual, [1., 9.], atol=1e-12)
    print("Unequal residual variance: predicted 5 and 5, actual 1 and 9.")

    # Every row occurs twice. Pooling with occurrence counts recovers X'X/n.
    two = np.argsort(-logits, axis=1)[:, :2]
    model = fit(x, logits, two)
    avg = sum(c * model.matrix(e) for e, c in enumerate(model.counts)) / two.size
    np.testing.assert_allclose(avg, x.T @ x / len(x), atol=1e-12)
    print("Two routes per token: the count-weighted mean matches the global moment.")


if __name__ == "__main__":
    _check()
