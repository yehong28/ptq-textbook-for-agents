"""Paired teacher/student reconstruction checks. CPU, NumPy only."""

import numpy as np
from numpy.testing import assert_allclose


def fixture():
    W = np.array([[1., 1.]])
    X = np.array([[3., 1., 0., 0.], [0., 0., 2., 0.]])
    Z = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    return W, X, Z


def fit(W, X, Z, rcond=None):
    """Small-matrix reference with the minimum-norm change from W."""
    W, X, Z = [np.asarray(a, dtype=np.float64) for a in (W, X, Z)]
    if X.shape != Z.shape or W.shape[1] != Z.shape[0] or not X.shape[1]:
        raise ValueError("Expected W[m,d], X[d,n], Z[d,n] with paired tokens")
    R = W @ (X - Z)
    solution, _, rank, _ = np.linalg.lstsq(Z.T, R.T, rcond=rcond)
    center = W + solution.T
    residual = W @ X - center @ Z
    return center, np.sum(residual**2), rank


def diagnostics(W, X, Z, U):
    """Unnormalized squared errors, summed across outputs and tokens."""
    W, X, Z, U = [np.asarray(a, dtype=np.float64) for a in (W, X, Z, U)]
    inherited = W @ (X - Z)
    local = (W - U) @ Z
    cross = 2 * np.sum(inherited * local)
    total = np.sum((W @ X - U @ Z)**2)
    center, floor, rank = fit(W, X, Z)
    excess = np.sum(((center - U) @ Z)**2)
    return dict(inherited=np.sum(inherited**2), local=np.sum(local**2),
                cross=cross, total=total, floor=floor, excess=excess, rank=rank)


def main():
    W, X, Z = fixture()
    U, floor, rank = fit(W, X, Z)
    assert_allclose(U, [[2., 1.]])
    assert_allclose(floor, 4.)
    assert rank == 2
    order = [2, 3, 0, 1]
    shuffled = X[:, order]
    assert_allclose(shuffled @ shuffled.T, X @ X.T)
    assert not np.allclose(shuffled @ Z.T, X @ Z.T)
    bad, wrong_floor, _ = fit(W, shuffled, Z)
    assert_allclose(bad, [[1., 2.]])
    assert_allclose(wrong_floor, floor)
    joint_perm = fit(W, shuffled, Z[:, order])[0]
    assert_allclose(U, joint_perm)

    for name, candidate, expected in [
        ("preserve", W, 6.), ("paired", U, 4.), ("mispaired", bad, 8.)
    ]:
        d = diagnostics(W, X, Z, candidate)
        total = d["total"]
        assert_allclose(total, expected)
        assert_allclose(total, d["inherited"] + d["local"] + d["cross"])
        assert_allclose(total, d["floor"] + d["excess"])
        print(f"{name:9} total {total:.1f}  local {d['local']:.1f}  "
              f"interaction {d['cross']:+.1f}  floor {d['floor']:.1f}")

    # Duplicating a feature makes the Gram singular without changing its span.
    duplicate = np.vstack([Z, Z[0]])
    teacher = np.vstack([X, X[0]])
    original = np.column_stack([W, np.zeros(1)])
    singular_fit, singular_floor, rank = fit(original, teacher, duplicate)
    assert rank == 2
    assert_allclose(singular_floor, floor)
    assert_allclose(singular_fit @ duplicate, U @ Z)
    print("Both marginal Grams survive a one-sided shuffle. The fitted map fails.")


if __name__ == "__main__":
    main()
