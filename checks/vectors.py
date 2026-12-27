"""CPU oracles for vector orientation, code selection and refit replay."""

from itertools import product

import numpy as np


def fixture():
    """Two tables, two groups per row and four rows."""
    books = np.array([[[0., 1.], [2., 3.]],
                      [[0., 0.], [10., 20.]]])
    codes = np.array([[[0, 0], [1, 0]], [[1, 0], [0, 1]],
                      [[0, 1], [1, 1]], [[1, 1], [0, 0]]])
    W = np.array([[0., 1., 2., 3.], [2., 3., 10., 21.],
                  [10., 21., 12., 23.], [12., 23., 0., 1.]])
    return books, codes, W


def decode(books, codes, orientation="row"):
    """books[M,K,g], codes[outer,groups,M], no scaling, padding or permutation."""
    books, codes = np.asarray(books, float), np.asarray(codes)
    if books.ndim != 3 or codes.ndim != 3 or books.shape[0] != codes.shape[-1]:
        raise ValueError("book dimensions disagree")
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError("indices must be integers")
    if np.any(codes < 0) or np.any(codes >= books.shape[1]):
        raise ValueError("out-of-range index")
    out = books[np.arange(len(books)), codes].sum(axis=2)
    dense = out.reshape(len(codes), -1)
    if orientation == "row":
        return dense
    if orientation == "column":
        return dense.T
    raise ValueError("orientation must be row or column")


def losses(row, candidates, X):
    """Direct errors summed over vector dimensions, averaged over tokens."""
    return np.mean(((np.asarray(row) - np.asarray(candidates)) @ X) ** 2, axis=-1)


def cost_change(error, delta, H):
    """delta = new error minus current error in one row."""
    return float(2 * delta @ H @ error + delta @ H @ delta)


def replay(s):
    """Constrained two-column encoder with H[0,1]=0.5 and unit diagonal."""
    if s <= 0:
        raise ValueError("positive magnitude required")
    row = np.array([.90, -.41])
    seen = np.array([row[0], row[1] + .5 * (row[0] - s)])
    decoded = np.where(seen >= 0., s, -s)
    X = np.array([[1., 1., 1., 1.], [1., 1., 1., -1.]])
    actual = losses(row, decoded, X)
    np.testing.assert_allclose(actual, np.array([.75, 1.]) @ (seen - decoded)**2)
    return seen, decoded, actual


def main():
    books, codes, expected = fixture()
    reconstructed = decode(books, codes)
    np.testing.assert_array_equal(reconstructed, expected)
    column = decode(books, codes, "column")
    np.testing.assert_array_equal(column, expected.T)
    assert not np.array_equal(column, expected)
    try:
        decode(books, codes - 1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative index silently wrapped")

    row = np.array([1., 2.5])
    C = np.array([[1., 1.], [3., 3.]])
    X = np.array([[1., 1.], [2., -2.]])
    euclidean = ((row - C)**2).sum(axis=1)
    observed = losses(row, C, X)
    np.testing.assert_allclose(euclidean, [2.25, 4.25])
    np.testing.assert_allclose(observed, [9., 5.])
    print("winner by weight and output", euclidean.argmin(), observed.argmin())

    X = np.array([[1.] * 10, [1.] * 9 + [-1.]])
    H = X @ X.T / 10
    e, delta = np.array([.5, -.5]), np.array([-.5, 0.])
    change = cost_change(e, delta, H)
    np.testing.assert_allclose(change, losses(e + delta, 0., X) - losses(e, 0., X))
    np.testing.assert_allclose(change, .15)
    local_only = cost_change(e, delta, np.diag(np.diag(H)))
    np.testing.assert_allclose(local_only, -.25)
    print("isolated and full loss change", np.round([local_only, change], 6))

    target, tables = 4, ([0, 5], [0, 4])
    residual = target
    for table in tables:
        residual -= min(table, key=lambda value: abs(value - residual))
    best = min((target - sum(c))**2 for c in product(*tables))
    assert (residual**2, best) == (1, 0)
    print("greedy and joint squared loss", residual**2, best)

    weights = np.array([.75, 1.])
    first = np.average([.9, .41], weights=weights)
    seen, old, original = replay(first)
    refit = np.average(abs(seen), weights=weights)
    frozen = weights @ (abs(seen) - refit)**2
    updated, new, fresh = replay(refit)
    np.testing.assert_allclose([first, refit, seen[1], updated[1]], [.62, .54, -.27, -.23])
    np.testing.assert_array_equal(np.sign(old), np.sign(new))
    np.testing.assert_allclose([original, frozen, fresh], [.1813, .1701, .1933])
    assert frozen < original < fresh
    print("first, frozen, replayed loss", np.round([original, frozen, fresh], 6))


if __name__ == "__main__":
    main()
