"""Check the target sampling unit and valid-token aggregation. CPU, NumPy."""

import numpy as np
from numpy.testing import assert_allclose


def fixture():
    """Two padded requests with lengths 1 and 3, features on the last axis."""
    states = np.array([[[9., 9.], [9., 9.], [1., -1.]],
                       [[1., 1.], [1., 1.], [1., 1.]]])
    valid = np.array([[False, False, True], [True, True, True]])
    return states, valid


def parts(states, valid):
    """One unnormalized Gram and count per complete sequence."""
    states = np.asarray(states)
    valid = np.asarray(valid, dtype=bool)
    if states.ndim != 3 or valid.shape != states.shape[:2]:
        raise ValueError("Expected [batch, length, features] and [batch, length]")
    result = []
    for row, mask in zip(states, valid):
        x = np.asarray(row[mask], dtype=np.float64)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Empty sequence or nonfinite valid activation")
        result.append((x.T @ x, len(x)))
    return result


def moment(records, unit):
    """If a sequence was split, merge its (sum, count) pairs before calling."""
    if unit == "token":
        return sum(G for G, n in records) / sum(n for G, n in records)
    if unit == "sequence":
        return np.mean([G / n for G, n in records], axis=0)
    raise ValueError("Unknown sampling unit")


def gap(H, W, first, second):
    """Mean vector loss of first decoded matrix minus second."""
    def loss(U):
        E = W - U
        return np.sum((E @ H) * E)

    return loss(first) - loss(second)


def main():
    states, valid = fixture()
    stats = parts(states, valid)
    W = np.array([[.42, .36]])
    first, second = np.array([[1., 0.]]), np.zeros_like(W)
    gt = moment(stats, "token")
    gs = moment(stats, "sequence")
    assert_allclose(gt, [[1., .5], [.5, 1.]])
    assert_allclose(gs, np.eye(2))
    for unit, expected in [("token", -.20), ("sequence", .16)]:
        H = moment(stats, unit)
        diff = gap(H, W, first, second)
        assert_allclose(diff, expected)
        print(f"Equal {unit} mass, correlation moment {H[0,1]:.2f}, "
              f"candidate loss gap {diff:+.2f}")
        # Cross-check by direct token replay with the same weighting.
        each = []
        for x, mask in zip(states, valid):
            features = x[mask].T
            a, b = (W - first) @ features, (W - second) @ features
            each.append(np.sum(a*a - b*b, axis=0))
        direct = np.mean(np.concatenate(each)) if unit == "token" else (
            np.mean([np.mean(y) for y in each]))
        assert_allclose(diff, direct)

    # Simulate a bug where each minibatch has equal mass.
    split = [parts(x[None], mask[None]) for x, mask in zip(states, valid)]
    wrong = np.mean([moment(chunk, "token") for chunk in split], axis=0)
    assert_allclose(wrong, gs)
    assert gap(wrong, W, first, second) > 0 > gap(gt, W, first, second)
    assert_allclose(moment(split[0] + split[1], "token"), gt)

    changed = states.copy()
    changed[~valid] = np.nan
    assert_allclose(moment(parts(changed, valid), "token"), gt)
    contaminated = moment(parts(states, np.ones_like(valid)), "token")
    assert not np.allclose(contaminated, gt)
    print(f"Ignoring the mask raises H[0,0] from 1 to {contaminated[0,0]:.3f}.")
    print("An unweighted mean of unequal batch means reverses the choice.")


if __name__ == "__main__":
    main()
