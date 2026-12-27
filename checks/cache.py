"""K/V axis, group closure and rotary placement tests on one synthetic head."""

import numpy as np
from numpy.testing import assert_allclose


def q4(x, axis):
    """Symmetric signed levels -7..7. Return decoded values."""
    peak = np.abs(x).max(axis=axis, keepdims=True)
    step = np.where(peak > 0, peak / 7, 1.)
    return step * np.rint(x / step)


def attention(k, v):
    # The scale 1/sqrt(2) is absorbed into this synthetic query.
    s = k @ np.array([0., 1.])
    a = np.exp(s - s.max())
    return (a / a.sum()) @ v


def axes():
    k = np.array([[63., 1.], [63., -1.], [63., 0.], [63., .4]])
    v = np.array([[512., -512.], [8., -8.], [64., -64.], [1., -1.]])
    ref = attention(k, v)
    # Axis names refer to the dimension reduced, not retained.
    assert_allclose(q4(v, 1), v)
    assert_allclose(q4(k, 1)[:, 1], 0.)
    better = np.linalg.norm(attention(q4(k, 0), q4(v, 1)) - ref)
    worse = np.linalg.norm(attention(q4(k, 1), q4(v, 1)) - ref)
    assert 10 * better < worse
    assert np.linalg.norm(attention(k, q4(v, 0)) - ref) > 0
    print(f"K channel vs token grouping, output error = {better:.3f} vs {worse:.3f}")
    return k


def streaming(k):
    # Toy policy: key groups close every 4 writes. Values stay exact.
    group = len(k)
    future = np.array([[630., 4.], [16., -9.], [16., 0.], [16., .75]])
    seq = np.vstack((k, future))
    live, frozen, snapshots = [], [], []
    for t, row in enumerate(seq, start=1):
        live.append(row)
        if len(live) == group:
            frozen.extend(q4(np.stack(live), axis=0))
            live.clear()
        snapshots.append(np.stack(frozen + live))
        assert len(frozen) == t - t % group
        assert len(live) == t % group
    assert_allclose(snapshots[2], k[:3])
    assert_allclose(snapshots[3], q4(k, 0))
    assert not np.isclose(snapshots[3][-1, 1], k[-1, 1])
    for view in snapshots[4:]:
        assert_allclose(view[:group], snapshots[3])

    # Cheating policy: fit one scale on the final sequence, mask later.
    wrong = q4(seq, axis=0)[:group]
    drift = np.abs(wrong - snapshots[3]).max()
    assert drift > 1
    print(f"Frozen prefix drift = 0, future-fitted scale drift = {drift:.3f}")


def rotary():
    # A different rotation for each stored key position.
    x = np.array([[8., 1.], [8., -1.], [8., .5]])
    angle = np.array([.3, .8, 1.1])

    def rotate(z):
        a, b = z.T
        c, s = np.cos(angle), np.sin(angle)
        return np.column_stack((a*c - b*s, a*s + b*c))

    pre = rotate(q4(x, 0))
    post = q4(rotate(x), 0)
    assert np.linalg.norm(pre - post) > .1
    assert np.linalg.norm(pre - rotate(pre)) > 1
    assert_allclose(np.linalg.norm(rotate(x), axis=1), np.linalg.norm(x, axis=1))
    print(f"Pre/post RoPE reconstruction gap = {np.linalg.norm(pre - post):.3f}")


if __name__ == "__main__":
    streaming(axes())
    rotary()
