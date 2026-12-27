"""CPU checks for protection, interaction bias and an explicit byte budget."""

from itertools import product

import numpy as np


def fixture():
    """Columns 0 and 1 share input energy, causing quantization errors to cancel."""
    W = np.array([[1.5, .5]])
    U = np.array([[1., 1.]])
    X = np.array([[1.] * 10, [1.] * 9 + [-1.]])
    return W, U, X


def loss(W, U, X):
    return float(np.sum(((W - U) @ X)**2) / X.shape[1])


def column_scores(W, U, X):
    """Output loss for each column error in isolation."""
    return ((W - U)**2).sum(axis=0) * (X**2).mean(axis=1)


def refit(W, U, X, free):
    """Fixed other columns, unconstrained replacement of free columns."""
    result = np.array(U, dtype=float)
    result[:, free] = 0.
    target = (W - result) @ X
    result[:, free] = np.linalg.lstsq(X[free].T, target.T, rcond=None)[0].T
    return result


def profiles(costs, budget, score):
    """Tiny exact oracle. costs[i][j] is incremental cost of option j at unit i."""
    rows = []
    for choices in product(*(range(len(row)) for row in costs)):
        paid = sum(row[j] for row, j in zip(costs, choices))
        if paid <= budget:
            rows.append((float(score(choices)), paid, choices))
    if not rows:
        raise ValueError("no feasible profile")
    return sorted(rows, key=lambda row: (-row[0], row[1], row[2]))


def allocation_fixture():
    """One point per repaired example. Repeated repairs confer no extra benefit."""
    fixes = np.array([[1, 1, 1, 1, 1, 0, 0, 0],
                      [1, 1, 1, 1, 0, 0, 0, 0],
                      [0, 0, 0, 0, 0, 1, 1, 1]])
    return [[0, 1]] * 3, 2, fixes


def side_bytes(m, entries, columns):
    """Unchanged dense body. FP16 values, uint16 indices and uint32 CSR offsets."""
    return 4 * entries + 4 * (m + 1), (2 * m + 2) * columns


def main():
    W, U, X = fixture()
    fixed = U.copy()
    fixed[:, 1] = W[:, 1]
    adjusted = refit(W, U, X, [1])
    np.testing.assert_allclose(column_scores(W, U, X), [.25, .25])
    np.testing.assert_allclose(adjusted, [[1., .9]])
    np.testing.assert_allclose(((W - adjusted) @ X) @ X[1], 0., atol=1e-14)
    losses = [loss(W, candidate, X) for candidate in (U, fixed, adjusted)]
    np.testing.assert_allclose(losses, [.10, .25, .09])
    print("base, raw restoration, refit loss", np.round(losses, 6))

    costs, budget, fixes = allocation_fixture()

    def proxy(choices):
        return sum(choices @ fixes)

    def observed(choices):
        return np.count_nonzero(choices @ fixes)

    predicted = profiles(costs, budget, proxy)
    actual = profiles(costs, budget, observed)
    assert len(predicted) == len(actual) == 7
    assert predicted[0] == (9, 2, (1, 1, 0))
    assert actual[0] == (8, 2, (1, 0, 1))
    wrong = observed(predicted[0][2])
    assert wrong == 5
    print("additive prediction, realized, best feasible", 9, wrong, actual[0][0])

    side = side_bytes(m=1024, entries=32768, columns=64)
    assert side == (135172, 131200)
    print("sparse and whole column side bytes", *side)


if __name__ == "__main__":
    main()
