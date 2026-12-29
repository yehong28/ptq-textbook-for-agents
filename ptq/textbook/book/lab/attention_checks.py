"""Numerical examples for Quantizing attention arithmetic.

Run "python attention_checks.py" with NumPy. All arrays are synthetic.
These CPU checks cover the arithmetic, not actual GPU instruction timing,
packing, or rounding at every hardware reduction.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def signed(x, limit=127, axis=None):
    """Shared symmetric grid. Keep reduced dimensions for broadcasting."""
    x = np.asarray(x, dtype=np.float64)
    peak = np.abs(x).max(axis=axis, keepdims=True)
    s = np.where(peak > 0, peak / limit, 1.)
    return np.rint(x / s).clip(-limit, limit).astype(np.int8), s


def scores(cq, ck, sq, sk):
    dots = cq.astype(np.int32) @ ck.astype(np.int32).T
    scale = sq[:, None] * sk[None, :]
    return dots * scale / np.sqrt(cq.shape[1])


def softmax(x):
    """Reference for arrays with at least one finite score per row."""
    x = np.asarray(x, dtype=np.float64)
    a = np.exp(x - x.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def online(scores, values, tile, convert=lambda w: w, renorm=False):
    """One query with vector values. Skip fully masked tiles.

    convert changes weights in the numerator. renorm also changes the
    denominator. For this example an entirely masked row returns zero.
    """
    scores = np.asarray(scores, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    m, denom = -np.inf, 0.
    num = np.zeros(values.shape[1:])
    for j in range(0, len(scores), tile):
        row = scores[j:j+tile]
        if np.isneginf(row).all():
            continue
        m_new = max(m, row.max())
        discount = np.exp(m - m_new)
        r = np.exp(row - m_new)
        r_hat = convert(r)
        num = discount * num + r_hat @ values[j:j+tile]
        denom = discount * denom + (r_hat if renorm else r).sum()
        m = m_new
    if denom == 0:
        return np.zeros_like(num)
    return num / denom


def e4m3_levels():
    """Nonnegative finite magnitudes, including subnormal numbers."""
    levels = [m * 2.**-9 for m in range(8)]
    for exponent in range(-6, 9):
        for m in range(7 if exponent == 8 else 8):
            levels.append((1 + m / 8) * 2.**exponent)
    return np.array(levels)


E4M3 = e4m3_levels()
E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])


def tile_fp4(r, outer):
    """Illustrate scale underflow on nonnegative groups of 16.

    Round to nearest representable value. The example has no ties.
    A zero scale maps its group to zero. Use float64 for the outer
    arithmetic to isolate the two format conversions.
    """
    r = np.asarray(r, dtype=np.float64)
    assert r.size % 16 == 0 and (r >= 0).all()
    if r.max() == 0:
        return r.copy()
    s1 = r.max() / (448 * 6) if outer else 1.
    parts = []
    for row in (r / s1).reshape(-1, 16):
        target = row.max() / 6
        s2 = E4M3[np.abs(E4M3 - target).argmin()]
        if s2 == 0:
            parts.append(np.zeros(16))
            continue
        codes = np.abs(row[:, None] / s2 - E2M1).argmin(axis=1)
        parts.append(s1 * s2 * E2M1[codes])
    return np.concatenate(parts)


class AttentionTests(unittest.TestCase):
    def test_integer_dot_scales(self):
        rng = np.random.default_rng(3)
        q = rng.normal(size=(8, 64))
        k = rng.normal(size=(19, 64))
        q[0] = 0.
        cq, sq = signed(q, axis=1)
        ck, sk = signed(k, axis=1)
        y = scores(cq, ck, sq[:, 0], sk[:, 0])
        reference = ((sq * cq) @ (sk * ck).T) / 8
        assert_allclose(y, reference, atol=1e-12)

    def test_online(self):
        self.assertAlmostEqual(online([0., np.log(3)], [2., 6.], 1), 5.)
        rng = np.random.default_rng(7)
        x = rng.normal(size=37) * 3 + 1000
        x[:11] = -np.inf
        v = rng.normal(size=(len(x), 4))
        for tile in [1, 4, 16, 64]:
            assert_allclose(online(x, v, tile), softmax(x) @ v)
        assert_array_equal(online(x[:10], v[:10], 3), np.zeros(4))

    def test_tail_and_mass(self):
        x = np.r_[0., np.full(256, -np.log(512))]
        v = np.full(257, 6.)

        def low(r):
            return np.rint(127 * r) / 127

        for lead, expected in [(0., (2., 0., 0.)), (6., (6., 4., 6.))]:
            v[0] = lead
            result = [online(x, v, 257), online(x, v, 257, low),
                      online(x, v, 257, low, renorm=True)]
            assert_allclose(result, expected, atol=1e-12)

    def test_shared_key_mean(self):
        k = np.array([1024., 1025.])
        code, step = signed(k)
        assert_array_equal(code, [127, 127])
        assert_allclose(softmax(code * step), [.5, .5])
        centered, step = signed(k - k.mean())
        assert_array_equal(centered, [-127, 127])
        assert_allclose(softmax(centered * step), softmax(k))

    def test_query_correction(self):
        q = np.array([[1.], [3.]])
        k = np.array([[-1.], [1.]])
        mean = q.mean(axis=0)
        approx = (q - mean) @ k.T
        corrected = approx + mean @ k.T
        self.assertLess(softmax(approx)[0, 1], .5)
        assert_allclose(softmax(corrected), softmax(q @ k.T))
        self.assertGreater(softmax(corrected)[0, 1], .5)

    def test_accumulation_headroom(self):
        full = np.finfo(np.float16).max
        self.assertEqual(64 * 224 * 4.5, 64512.)
        self.assertLess(64 * 224 * 4.5, full)
        self.assertLess(32 * 224 * 9, full)
        self.assertGreater(64 * 224 * 9, full)

    def test_two_level_scale(self):
        self.assertEqual(len(E4M3), 127)
        self.assertEqual(E4M3[1], 2.**-9)
        self.assertEqual(E4M3[-1], 448.)
        r = np.zeros(32)
        r[0], r[16:] = 1., 2.**-10
        assert_array_equal(tile_fp4(r, outer=False)[16:], np.zeros(16))
        assert_allclose(tile_fp4(r, outer=True), r)
        assert_array_equal(tile_fp4(np.zeros(16), True), np.zeros(16))

    def test_masked_suffix_changes_quantizer(self):
        def read(last):
            k = np.array([0., 1., last])
            visible = k[:2] - k.mean()
            assert_allclose(softmax(visible), softmax(k[:2]))
            c, s = signed(visible)
            return softmax(s * c)[1]

        self.assertAlmostEqual(read(2.), 1 / (1 + np.exp(-1)))
        self.assertAlmostEqual(read(4097.), .5)


if __name__ == "__main__":
    unittest.main()
