"""Exact one-scale binary and ternary projections under a diagonal metric."""

from itertools import product

import numpy as np


def fixture():
    return np.array([.1, -.2, 1., 4.]), np.array([1., 1., 16., 1.])


def inputs(w, h):
    w = np.asarray(w, dtype=float)
    h = np.ones_like(w) if h is None else np.asarray(h, dtype=float)
    if w.ndim != 1 or not w.size or w.shape != h.shape:
        raise ValueError("supply one nonempty vector and matching diagonal")
    if not np.isfinite(w).all() or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError("finite inputs and nonnegative weights required")
    return w, h


def fit_binary(w, h=None):
    w, h = inputs(w, h)
    codes = np.where(w < 0, -1, 1)
    scale = h @ np.abs(w) / h.sum() if h.sum() else 0.
    return scale, codes


def fit_ternary(w, h=None):
    """One real scale, zero offset. Search all magnitude-prefix supports."""
    w, h = inputs(w, h)
    codes = np.zeros(w.shape, dtype=int)
    order = np.argsort(-np.abs(w), kind="stable")
    order = order[(h[order] > 0) & (w[order] != 0)]
    if not len(order):
        return 0., codes
    a = np.cumsum(h[order] * np.abs(w[order]))
    b = np.cumsum(h[order])
    j = int(np.argmax(a**2 / b))
    chosen = order[:j + 1]
    codes[chosen] = np.sign(w[chosen])
    return a[j] / b[j], codes


def brute_loss(w, h, alphabet):
    """Independent tiny oracle for nonnegative real scale, including zero."""
    rows = np.array(list(product(alphabet, repeat=len(w))), dtype=float)
    denom = rows**2 @ h
    scale = np.divide(rows @ (h * w), denom, out=np.zeros_like(denom),
                      where=denom > 0).clip(min=0)
    return (((w - scale[:, None] * rows)**2) @ h).min()


def decode_planes(scales, planes):
    """One group. Plane axis first. No offset or sparse exceptions."""
    planes = np.asarray(planes)
    if planes.ndim != 2 or not np.isin(planes, [-1, 0, 1]).all():
        raise ValueError("invalid trit planes")
    return np.asarray(scales) @ planes


def main():
    w, h = fixture()
    b, binary = fit_binary(w)
    s, ternary = fit_ternary(w)
    # A single threshold and refit can stop at a worse support.
    keep = abs(w) > b / 2
    approx = np.mean(abs(w[keep])) * np.sign(w) * keep
    losses = [np.sum((w - u)**2) for u in (b * binary, approx, s * ternary)]
    np.testing.assert_allclose(losses, [10.0275, 4.55, 1.05])
    print("binary, one refit, optimal ternary loss", np.round(losses, 6))

    sw, cw = fit_ternary(w, h)
    np.testing.assert_allclose([b, s, sw], [1.325, 4., 20/17])
    np.testing.assert_array_equal(ternary, [0, 0, 0, 1])
    np.testing.assert_array_equal(cw, [0, 0, 1, 1])
    print("uniform and weighted trits", ternary, cw)
    # Sorting by h * abs(w) would miss this support.
    np.testing.assert_array_equal(fit_ternary([4., .5], [1., 10.])[1], [1, 0])

    rng = np.random.default_rng(41)
    cases = [(np.zeros(4), h), (w, h * 0), (w, h)]
    cases.extend((rng.integers(-5, 6, 5), rng.integers(0, 6, 5))
                 for _ in range(50))
    for row, weights in cases:
        for solve, alphabet in [(fit_binary, [-1, 1]), (fit_ternary, [-1, 0, 1])]:
            scale, codes = solve(row, weights)
            assert scale >= 0 and np.isin(codes, alphabet).all()
            direct = weights @ (row - scale * codes)**2
            np.testing.assert_allclose(direct, brute_loss(row, weights, alphabet),
                                       atol=1e-12)
    print("exhaustive comparisons", 2 * len(cases))

    pairs = np.array(list(product([-1, 0, 1], repeat=2))).T
    values = decode_planes([3., 1.], pairs)
    np.testing.assert_array_equal(values, np.arange(-4., 5.))
    assert len(np.unique(decode_planes([1., 1.], pairs))) == 5
    byte_count = (2 * 2 * 128 + 2 * 16) // 8
    assert byte_count == 68
    print("distinct values at scales (3,1), fixed-width bytes per 128",
          len(np.unique(values)), byte_count)


if __name__ == "__main__":
    main()
