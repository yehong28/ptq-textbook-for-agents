"""A controlled invariant check for F00jJY7VNn, equations on pages 4–5.

Run with Python and NumPy. This tests the printed recursion on a toy system,
not the authors' Figure 2. Use the same coordinate maps for all widths.
"""
import numpy as np


def quantize(x):
    """Round the binary significand without restricting the exponent range."""
    mantissa, exponent = np.frexp(x)
    return np.ldexp(np.rint(mantissa * 256) / 256, exponent)


def product(x, y):
    # Fixed reduction order. Widening the inner dimension appends only zeros
    # in the padded case, so differences in GEMM algorithms cannot interfere.
    return np.einsum("ij,jk->ik", x, y, optimize=False)


def check():
    rng = np.random.default_rng(711)
    # A sign design with exactly orthogonal columns and covariance I.
    x = np.ones((1, 1))
    for _ in range(6):
        x = np.block([[x, x], [x, -x]])
    x = x[:, 1:9].copy()
    n, d = x.shape
    np.testing.assert_array_equal(product(x.T, x) / n, np.eye(d))
    w = rng.normal(size=(d, d)) / 4
    target = np.diag([1., 0.5625] + [0.] * (d - 2))
    y = product(x, w + target)
    a = np.eye(d, 2) * [1., 0.75]
    np.testing.assert_array_equal(product(a, a.T), target)
    # Initialize analytically so tiny numerical singular values cannot
    # activate spare columns before the first step.
    padded = np.pad(a, ((0, 0), (0, 3)))
    changed = padded.copy()
    changed[2, 2] = 0.125
    states = [(a, a.T), (padded, padded.T), (changed, padded.T)]
    data = quantize(x)
    base = product(data, quantize(w))

    def step(left, right):
        hidden = quantize(product(data, quantize(left)))
        output = base + product(hidden, quantize(right))
        residual = quantize(output - y)
        backward = quantize(product(residual, quantize(right).T))
        return (left - (0.08 / n) * product(data.T, backward),
                right - (0.08 / n) * product(hidden.T, residual))

    diff = 0.
    for t in range(201):
        (a, b), (u, v), (s, z) = states
        np.testing.assert_array_equal(u[:, :2], a)
        np.testing.assert_array_equal(v[:2], b)
        assert not u[:, 2:].any() and not v[2:].any()
        np.testing.assert_array_equal(product(a, b), product(u, v))
        gap = np.linalg.norm(product(a, b) - product(s, z))
        if t == 0:
            assert gap == 0
        diff = max(diff, gap)
        if t < 200:
            states = [step(*pair) for pair in states]
    assert diff > 0
    assert np.linalg.norm(product(a, b) - target) > 0
    print("Rank 2 vs width 5 with zero pairs, maximum product gap = 0")
    print(f"One spare left entry changed at initialization, maximum product gap = {diff:.8g}")
    print(f"Rank 2 final recovery error = {np.linalg.norm(product(a, b) - target):.8g}")


if __name__ == "__main__":
    check()
