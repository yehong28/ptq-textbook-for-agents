"""Measure the two operand errors of a smoothed projection. CPU and NumPy."""

import numpy as np
from numpy.testing import assert_allclose


def fixture():
    W = np.array([[1., 4., 2., -1.], [-1., 3., -2., 1.]])
    X = np.array([[12., -9., 3.], [1.2, .8, 1.],
                  [-.6, -.8, .6], [.9, -.5, .5]])
    return W, X


def absmax(A, axis, qmax=3):
    """Decoded signed symmetric grid. Reduce over axis, retaining other axes."""
    peak = np.max(abs(A), axis=axis, keepdims=True)
    step = np.where(peak == 0, 1., peak / qmax)
    return np.clip(np.rint(A / step), -qmax, qmax) * step


def smoothing(W, Xcal, alpha):
    """Neutral factors for unobserved or unused channels in this diagnostic."""
    a, b = np.max(abs(Xcal), axis=1), np.max(abs(W), axis=0)
    active = (a > 0) & (b > 0)
    d = np.ones(W.shape[1])
    d[active] = a[active] ** alpha / b[active] ** (1 - alpha)
    return d


def decompose(W, X, d, U, A):
    """U and A are decoded in transformed coordinates, tokens in columns."""
    V, Z = W * d, X / d[:, None]
    Y = W @ X
    assert_allclose(V @ Z, Y, atol=1e-12)
    ew, ea = (V - U) @ Z, U @ (Z - A)
    assert_allclose(ew + ea, Y - U @ A, atol=1e-12)
    n = X.shape[1]

    def score(E):
        return np.sum(E**2) / n

    cross = 2 * np.sum(ew * ea) / n
    total = score(Y - U @ A)
    assert_allclose(total, score(ew) + score(ea) + cross, atol=1e-12)
    return dict(weights=score(ew), activations_only=score(V @ (Z - A)),
                after_weights=score(ea), cross=cross, joint=total)


def simulate(W, X, d, activation_axis=0):
    U = absmax(W * d, 1)
    A = absmax(X / d[:, None], activation_axis)
    return decompose(W, X, d, U, A)


def main():
    W, X = fixture()
    factors = {"raw": np.ones(W.shape[1])}
    factors.update({str(a): smoothing(W, X, a) for a in [0, .25, .5, .75, 1]})
    results = {label: simulate(W, X, d) for label, d in factors.items()}
    print("alpha    weight    activation-only    cross     joint")
    for label, row in results.items():
        print(f"{label:5} {row['weights']:9.5f} {row['activations_only']:14.5f}"
              f" {row['cross']:10.5f} {row['joint']:9.5f}")
    assert min(results, key=lambda k: results[k]["weights"]) == "0"
    assert min(results, key=lambda k: results[k]["joint"]) == "0.5"
    assert results["0.25"]["cross"] < -2.6
    assert_allclose(results["0.5"]["joint"], 2.14937007809469)
    # For per-token quantization, an unrelated token cannot affect this token.
    extended = np.column_stack((X, [120., 0., 0., 0.]))
    assert_allclose(absmax(extended, 0)[:, :3], absmax(X, 0))
    assert not np.allclose(absmax(extended, 1)[:, :3], absmax(X, 1))
    wrong = simulate(W, X, factors["0.5"], activation_axis=1)
    assert_allclose(wrong["joint"], 3.82377801285186)
    print(f"Wrong axis at alpha 0.5 gives {wrong['joint']:.5f} and couples tokens.")


if __name__ == "__main__":
    main()
