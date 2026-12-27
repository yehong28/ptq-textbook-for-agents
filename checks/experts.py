"""Detect unmatched token IDs, hidden coactivation and coefficient drift."""

import numpy as np
from numpy.testing import assert_allclose


def combine(weights, answers):
    assert weights.shape == answers.shape
    assert_allclose(weights.sum(axis=1), 1.)
    return (weights * answers).sum(axis=1)


def top_two(logits, keep=None):
    if keep is None:
        ids = np.argsort(-logits, axis=1, kind="stable")[:, :2]
        keep = np.zeros_like(logits, dtype=bool)
        np.put_along_axis(keep, ids, True, axis=1)
    z = np.where(keep, logits, -np.inf)
    w = np.exp(z - z.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def replay():
    # Rows are token IDs, columns are experts. One output channel.
    reference = top_two(np.log([[3., 2., 1.], [2., 3., 1.]]))
    student_logits = np.log([[3., 1., 2.], [1., 3., 4.]])
    decoded = np.array([[0., 4., 10.], [2., -1., 12.]])
    residual = np.array([[2., -3., 0.], [-3., 2., 0.]])
    teacher = decoded + residual
    y = combine(reference, teacher)
    y_pinned = combine(reference, decoded)
    assert_allclose(y_pinned, y)
    assert_allclose(y, [1.6, .2])
    isolated = ((reference * residual)**2).sum(axis=1).mean()
    true = np.mean((y - y_pinned)**2)
    assert_allclose(isolated, 2.88)
    assert true < 1e-25

    # A row-order bug keeps each expert's local error histogram intact.
    broken = residual.copy()
    broken[:, 1] = residual[::-1, 1]
    assert_allclose((broken**2).sum(axis=0), (residual**2).sum(axis=0))
    false_mse = np.mean(combine(reference, broken)**2)
    assert_allclose(false_mse, 6.5)
    print(f"Isolated sum / true / wrong token join = {isolated:.2f} / {true:.2f} / {false_mse:.2f}")

    same_ids = top_two(student_logits, keep=reference > 0)
    natural = top_two(student_logits)
    y_same_ids = combine(same_ids, decoded)
    y_natural = combine(natural, decoded)
    assert np.array_equal(reference > 0, same_ids > 0)
    assert_allclose(y_same_ids, [1., -.25])
    assert_allclose(y_natural, [4., 45./7])
    assert not np.allclose(y_same_ids, y_pinned)
    assert_allclose((y - y_pinned) + (y_pinned - y_same_ids)
                    + (y_same_ids - y_natural), y - y_natural)
    print("Pinned / same IDs / free", y_pinned, y_same_ids, y_natural)


def gates():
    # Input columns are independent token visits to an expert.
    X = np.array([[1., 0., 1.], [0., 2., 1.]])
    E = np.array([[2., -1.], [1., 3.]])
    g = np.array([.2, .5, .9])
    errors = ((E @ X)**2).sum(axis=0)
    for power in (1, 2):
        Z = X * g**(power / 2)
        value = np.trace(E @ (Z @ Z.T) @ E.T)
        assert_allclose(value, (g**power) @ errors)
    assert not np.isclose(g @ errors, (g*g) @ errors)
    print(f"Linear vs squared gate loss sums = {g @ errors:.2f} vs {(g*g) @ errors:.2f}")


if __name__ == "__main__":
    replay()
    gates()
