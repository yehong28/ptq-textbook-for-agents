"""CPU control for score shifts, masked probability mass and value mixing."""

import numpy as np
from numpy.testing import assert_allclose


def probabilities(logits, valid):
    if not valid.any(axis=1).all():
        raise ValueError("Give all-masked rows a separate model-specific rule")
    z = np.where(valid, logits, -np.inf)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_scores():
    q = np.array([[1., 2.], [3., 1.]])
    k = np.array([[10., 4.], [12., 4.], [8., 6.], [99., 99.]])
    # Two query positions within a padded sequence.
    valid = np.array([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=bool)
    scale = np.sqrt(q.shape[1])
    p = probabilities(q @ k.T / scale, valid)
    kc = k - k[:3].mean(axis=0)
    assert_allclose(probabilities(q @ kc.T / scale, valid), p)
    q0 = q.mean(axis=0)
    raw = (q - q0) @ kc.T
    restored = probabilities((raw + q0 @ kc.T) / scale, valid)
    assert_allclose(restored, p)
    assert np.all(restored[~valid] == 0)
    missing = probabilities(raw / scale, valid)
    diff = np.abs(p - missing).max()
    assert diff > .5
    print(f"Max probability change without query correction = {diff:.4f}")


def test_values():
    # Probabilities are exactly representable as softmax(log(p)).
    p = np.array([.78, .11, .11])
    assert_allclose(probabilities(np.log(p)[None], np.ones((1, 3), bool))[0], p)
    q = np.rint(4 * p) / 4
    assert_allclose(q, [.75, 0, 0])
    renorm = q / q.sum()
    constant = np.ones(3)
    v = np.array([0., 10., 10.])
    assert_allclose([q @ constant, renorm @ constant], [.75, 1.])
    assert_allclose([p @ v, q @ v, renorm @ v], [2.2, 0., 0.])
    print("Row mass before / after normalization = 0.75 / 1.00")
    print("Mixed value before rounding / after normalization = 2.2 / 0.0")

    # Vary probabilities and values together to expose the interaction.
    vq = np.array([0., 8., 8.])
    a, b, c, d = p @ v, q @ v, p @ vq, q @ vq
    assert_allclose(d - b - c + a, (q - p) @ (vq - v))
    assert_allclose(d - b - c + a, .44)
    assert not np.isclose(d - a, (b - a) + (c - a))
    assert np.rint(4 * np.full(10, .1)).sum() == 0
    print("Signed probability-value interaction = +0.44")


if __name__ == "__main__":
    test_scores()
    test_values()
