"""Matched-item PTQ evaluation checks. All rows and scores are synthetic."""

from math import comb

import numpy as np
from numpy.testing import assert_allclose


def joined(ref, cand):
    """Join by item ID. Refuse silent drop or duplicate IDs."""
    a, b = dict(ref), dict(cand)
    if len(a) != len(ref) or len(b) != len(cand) or a.keys() != b.keys():
        raise ValueError("Pair mismatch")
    return np.array([(a[i], b[i]) for i in sorted(a)], dtype=np.int64)


def exact_sign_p(gains, losses):
    """Two-sided conditional sign test for independent discordant pairs."""
    n = gains + losses
    left = sum(comb(n, i) for i in range(min(gains, losses) + 1))
    return min(1., (2 * left) / (1 << n))


def paired():
    a = [(0, 1), (1, 1), (2, 0), (3, 0)]
    b = [(0, 1), (2, 1), (1, 0), (3, 0)]
    ref, cand = joined(a, b).T
    gains = int(np.sum(cand > ref))
    losses = int(np.sum(cand < ref))
    assert gains == losses == 1
    assert_allclose((cand - ref).mean(), 0.)
    assert_allclose((cand != ref).mean(), .5)
    assert [v for _, v in a] == [v for _, v in b]  # Wrong join hides both flips.
    for bad in (b[:-1], b + [b[0]]):
        try:
            joined(a, bad)
        except ValueError:
            continue
        raise AssertionError("Bad item pairing accepted")
    assert_allclose(exact_sign_p(gains, losses), 1.)
    print("Matched accuracy gap = 0, flip rate = 0.50, row-order flip rate = 0")


def clusters():
    # Six independent problems. Each has eight copies of the same verdict.
    by_problem = np.array([-1, -1, -1, -1, -1, 1])
    copies = np.repeat(by_problem, 8)
    correct = exact_sign_p(1, 5)
    broken = exact_sign_p(8, 40)
    assert_allclose(copies.mean(), by_problem.mean())
    assert_allclose(correct, 14 / 64)
    assert broken < 1e-5
    print(f"Problem-level sign p = {correct:.5f}, invalid copy-level p = {broken:.3g}")


def token_loss():
    # Average document loss moves in the opposite direction to corpus loss.
    counts = np.array([1., 9.])
    ref_nll = np.array([2., 18.])
    cand_nll = np.array([1., 20.])
    difference = cand_nll - ref_nll
    token_delta = difference.sum() / counts.sum()
    document_delta = (difference / counts).mean()
    assert_allclose([token_delta, document_delta], [.1, -7/18])
    assert np.exp(token_delta) > 1 and np.exp(document_delta) < 1
    print(f"Token vs equal-document NLL gap = {token_delta:+.3f} vs {document_delta:+.3f}")


if __name__ == "__main__":
    paired()
    clusters()
    token_loss()
