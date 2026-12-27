"""CPU reference for fixed-base rank repair. Python 3.11 and NumPy.

Use fixture(), fit() and loss() with a candidate's *decoded* factors.
All arrays follow the column-token convention.
"""

import numpy as np


def fixture():
    """Return W, decoded base U and calibration inputs X."""
    U = np.array([[2., -1.], [1., 3.]])
    return U + np.diag([3., 2.]), U, np.sqrt(2.) * np.diag([.1, 2.])


def loss(W, U, C, X):
    """Mean squared output error per input column, summed over outputs."""
    E = np.asarray(W, float) - np.asarray(U, float)
    return float(np.linalg.norm((E - C) @ X, "fro") ** 2 / X.shape[1])


def fit(W, U, X, rank, rtol=1e-12):
    """Fit A, B to minimize ||(W-U-A@B)X|| on the retained sample span.

    X=None gives ordinary weight-space SVD. The third return value is
    the squared tail bound in the fitted objective. Rank-deficient
    spans use zero action on the discarded complement.
    """
    W, U = (np.asarray(v, dtype=np.float64) for v in (W, U))
    if W.ndim != 2 or W.shape != U.shape or min(W.shape) == 0:
        raise ValueError("W and U must be nonempty equal-shaped matrices")
    if not isinstance(rank, (int, np.integer)) or rank < 0 or rtol < 0:
        raise ValueError("nonnegative integer rank and nonnegative cutoff required")
    E = W - U
    if X is None:
        Q, scale = np.eye(W.shape[1]), np.ones(W.shape[1])
    else:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != W.shape[1] or X.shape[1] == 0:
            raise ValueError("expected X[d,n] with n>0")
        Q, s, _ = np.linalg.svd(X, full_matrices=False)
        keep = s > rtol * s[0]
        Q, scale = Q[:, keep], s[keep] / np.sqrt(X.shape[1])
    L, sigma, Rt = np.linalg.svd((E @ Q) * scale, full_matrices=False)
    k = min(rank, len(sigma))
    root = np.sqrt(sigma[:k])
    A = L[:, :k] * root
    B = ((root[:, None] * Rt[:k]) / scale) @ Q.T
    return A, B, float(sigma[k:] @ sigma[k:])


def main():
    W, U, X = fixture()
    A, B, tail = fit(W, U, X, 1)
    plain_a, plain_b, _ = fit(W, U, None, 1)
    repair = A @ B
    wrong = repair @ np.diag([.1, 2.])  # forgot to undo the input scale
    measured = [loss(W, U, C, X) for C in
                (np.zeros_like(W), plain_a @ plain_b, repair, wrong, -repair)]
    np.testing.assert_allclose(measured, [16.09, 16., .09, 16.09, 64.09])
    np.testing.assert_allclose(tail, measured[2])
    print("base, ordinary, weighted, missing inverse, wrong sign",
          np.round(measured, 6))

    # An independent lower bound comes from truncating the output residual.
    rng = np.random.default_rng(5)
    W, U = rng.normal(size=(2, 5, 7))
    for X in (rng.normal(size=(7, 12)), rng.normal(size=(7, 3)),
              np.zeros((7, 4))):
        s = np.linalg.svd((W - U) @ X, compute_uv=False)
        for k in (0, 1, 3, 5):
            A, B, tail = fit(W, U, X, k)
            reference = np.sum(s[k:] ** 2) / X.shape[1]
            np.testing.assert_allclose([loss(W, U, A @ B, X), tail],
                                       reference, atol=1e-11)
            assert np.linalg.matrix_rank(A @ B) <= k

    # Repeating the same observed direction cannot identify the other one.
    W, U, _ = fixture()
    X = np.array([[1., 1.], [0., 0.]])
    A, B, _ = fit(W, U, X, 1)
    unseen = np.array([[0.], [1.]])
    np.testing.assert_allclose([loss(W, U, A @ B, inputs)
                                for inputs in [X, unseen]], [0., 4.], atol=1e-12)
    print("singular sample, unseen coordinate", 0, 4)


if __name__ == "__main__":
    main()
