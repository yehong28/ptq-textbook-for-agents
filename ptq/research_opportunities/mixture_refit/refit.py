"""CPU reference for jointly refitting existing MoE down-projection magnitudes.

Z[t,e,k] includes routing weight and the quantized direction's response, with
zeros for inactive experts. For large models store only the top-k routes.
Basis columns are the actual decoded shared output directions.
"""

import numpy as np
from scipy.optimize import nnls


def predict(z, basis, scales):
    return np.einsum("tek,ek->tk", z, scales) @ basis.T


def refit(z, basis, scales, target, ridge, sweeps=2):
    """Coordinate descent over basis columns, with one joint solve per column.

    Minimize ||target - predict||² + ridge * ||scales - initial||².
    A zero in the initial magnitudes denotes an omitted component. The
    returned FP64 fit still needs an export and held-out evaluation.
    """
    z, basis, initial, target = [
        np.asarray(a, dtype=np.float64) for a in (z, basis, scales, target)
    ]
    if z.ndim != 3 or not z.size or basis.ndim != 2 or not basis.size:
        raise ValueError("expected nonempty response and basis arrays")
    t, e, k = z.shape
    if basis.shape[1] != k or initial.shape != (e, k) or target.shape != (t, len(basis)):
        raise ValueError("incompatible token, expert, component or output dimensions")
    if not all(np.isfinite(a).all() for a in (z, basis, initial, target)):
        raise ValueError("nonfinite inputs")
    if ridge <= 0 or not np.isfinite(ridge) or np.any(initial < 0) or sweeps < 1:
        raise ValueError("need positive ridge, nonnegative magnitudes and at least one sweep")
    a = initial.copy()
    residual = target - predict(z, basis, a)
    penalty = ridge ** 0.5
    for _ in range(sweeps):
        for j, direction in enumerate(basis.T):
            norm = np.linalg.norm(direction)
            active = initial[:, j] > 0
            if not active.any() or norm == 0:
                continue
            design = z[:, :, j][:, active]
            old = a[active, j]
            projected = residual @ (direction / norm) + norm * (design @ old)
            lhs = np.vstack((norm * design, penalty * np.eye(len(old))))
            rhs = np.concatenate((projected, penalty * initial[active, j]))
            new, _ = nnls(lhs, rhs)
            residual -= np.outer(design @ (new - old), direction)
            a[active, j] = new
    return a


def route_refit(z, alternate, basis, scales, target, alternate_target, p, ridge, sweeps=2):
    """Fit the expected squared mixture error over two possible routes per token.

    Targets are full-precision outputs forced through the corresponding routes.
    Use actual mixing coefficients for each route in z and alternate. Estimate
    p from a separate calibration split, never from held-out task answers.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(z),) or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("expected one route-change probability in [0,1] per token")
    if np.shape(z) != np.shape(alternate) or np.shape(target) != np.shape(alternate_target):
        raise ValueError("the two route traces must have the same shape")
    w0, w1 = np.sqrt(1 - p), np.sqrt(p)
    features = np.concatenate((w0[:, None, None] * z, w1[:, None, None] * alternate))
    targets = np.concatenate((w0[:, None] * target, w1[:, None] * alternate_target))
    return refit(features, basis, scales, targets, ridge, sweeps)


def check():
    """Independent direct solve on a tiny problem, plus a failure example."""
    rng = np.random.default_rng(44)
    z = rng.normal(size=(48, 4, 6))
    z[::2, :2] = 0
    z[1::2, 2:] = 0
    a = rng.uniform(0.1, 1.0, size=(4, 6))
    a[0, 2] = 0
    y = rng.normal(size=(48, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 6)))
    for basis, sweeps in [(q, 1), (np.round(127 * q) / 127, 8)]:
        result = refit(z, basis, a, y, ridge=0.25, sweeps=sweeps)
        cols = [np.outer(z[:, e, k], basis[:, k]).ravel()
                for e, k in zip(*np.nonzero(a))]
        x = np.vstack((np.column_stack(cols), 0.5 * np.eye(len(cols))))
        b = np.concatenate((y.ravel(), 0.5 * a[a > 0]))
        direct, _ = nnls(x, b)
        np.testing.assert_allclose(result[a > 0], direct, atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(result[a == 0], 0)
    print("Passed full joint solve checks for orthogonal and rounded bases.")

    # Two experts always co-occur in calibration. Only the first has lost gain.
    # A joint solver cannot identify that from the sum. Routes then separate.
    basis = np.ones((1, 1))
    original = np.ones((2, 1))
    true = np.array([[1.5], [1.]])
    train = np.ones((8, 2, 1)) * 0.5
    test = np.eye(2)[:, :, None]
    joint = refit(train, basis, original, predict(train, basis, true), 0.01)
    separate = np.vstack([
        refit(train[:, i:i+1], basis, original[i:i+1],
              predict(train[:, i:i+1], basis, true[i:i+1]), 0.01)
        for i in range(2)
    ])
    def error(activations, scales):
        return np.sum(predict(activations, basis, scales - true) ** 2)
    assert error(train, joint) < error(train, separate)
    assert error(test, joint) > error(test, separate)
    print("Confirmed failure under changed routing. Independent fits win on unseen routes.")

    alt = np.tile(test, (4, 1, 1))
    def solve(p):
        return route_refit(train, alt, basis, original,
                           predict(train, basis, true), predict(alt, basis, true),
                           np.full(len(train), p), ridge=0.01)
    np.testing.assert_allclose(solve(0), joint)
    np.testing.assert_allclose(solve(1), refit(alt, basis, original,
                                               predict(alt, basis, true), 0.01))
    np.testing.assert_allclose(solve(0.5), refit(np.vstack((train, alt)), basis, original,
                                                predict(np.vstack((train, alt)), basis, true), 0.02))
    print("Passed zero, half and full alternate-route weighting checks.")


if __name__ == "__main__":
    check()
