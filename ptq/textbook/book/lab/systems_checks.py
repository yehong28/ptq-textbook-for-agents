"""Examples from KV cache, execution, QAT and evaluation.

Run "python systems_checks.py". Tests use only the standard library.
The default results correspond to the examples in the text. If you
change the inputs, work out the new expectations before editing tests.
"""
from math import comb, exp, isclose, sqrt
import unittest


def attention(logits, values):
    mass = [exp(a - max(logits)) for a in logits]
    return sum(p * v for p, v in zip(mass, values)) / sum(mass)


def resident_bytes(tokens, residual=32, group=32):
    """Direct count of packed payload, statistics and full buffers."""
    width, heads, layers = 128, 8, 32
    assert residual % group == width % group == 0
    elements = width * heads * layers
    total = 0
    for full in (tokens % residual, min(tokens, residual)):
        coded = (tokens - full) * elements
        total += coded // 4 + (coded // group) * 4
        total += 2 * full * elements
    return total


def weight(buf, steps, zeros, i, j, d, G):
    byte = buf[(i * d + j) // 2]
    c = (byte >> (4 * (j % 2))) & 15
    g = i * (d // G) + j // G
    return steps[g] * (c - zeros[g])


def modeled_us(bits, tokens):
    """One cold read, no kernel overhead. This never times hardware."""
    m, d = 1024, 4096
    work = 2 * m * d * tokens
    traffic = m * d * bits / 8 + 2 * tokens * (d + m)
    return 1e6 * max(work / 2e14, traffic / 1e12)


def fake_gradients(w, target, s, limit):
    """Half squared error using a clipped straight-through gradient."""
    dw, ds = [], 0.
    for x, truth in zip(w, target):
        r = x / s
        assert abs(r) != limit, "Choose a derivative at the boundary"
        c = round(max(-limit, min(limit, r)))
        upstream = s * c - truth
        inside = abs(r) < limit
        dw.append(upstream if inside else 0.)
        ds += upstream * (c - (r if inside else 0.))
    return dw, ds


def paired_p(g, lost):
    n = g + lost
    tail = sum(comb(n, k) for k in range(min(g, lost) + 1))
    return min(1., 2 * tail / (1 << n))


class CacheTests(unittest.TestCase):
    def test_shared_shift_and_derivative(self):
        values = [-4, 4]
        self.assertAlmostEqual(attention([1, 1], values), 0.)
        self.assertAlmostEqual(attention([0, .1], values), .2, places=3)
        h = 1e-5
        dy = attention([0, h], values) - attention([0, -h], values)
        self.assertAlmostEqual(dy / (2 * h), 2.)
        self.assertAlmostEqual(attention([0, .1], [4, 4]), 4.)

    def test_transition(self):
        k, v = [0.] * 30 + [1., .49], [0.] * 31 + [1.]
        step = (max(k) - min(k)) / 3
        packed = [round(t / step) * step for t in k]
        self.assertAlmostEqual(attention(k, v), .0475192955)
        self.assertAlmostEqual(attention(packed, v), .0409103814)

    def test_resident_mib(self):
        for tokens, mib in [(31, 3.875), (32, 2.375), (1024, 25.625),
                            (32768, 769.625)]:
            self.assertEqual(resident_bytes(tokens), mib * 2**20)

    def test_rope_order(self):
        def rotate(x):
            a, b = x
            return .8 * a - .6 * b, .6 * a + .8 * b

        def quantize(x):
            s = max(map(abs, x)) / 3
            return tuple(s * round(v / s) for v in x)

        key = 9, 1
        pre, post = rotate(quantize(key)), quantize(rotate(key))
        self.assertTrue(all(map(isclose, pre, (7.2, 5.4))))
        self.assertTrue(all(map(isclose, post, (6.6, 6.6))))


class ExecutionTests(unittest.TestCase):
    def test_layout(self):
        # Two output rows and two groups in each.
        data = bytes([0xE3, 0xFF, 0x10, 0x93])
        scales = [.25, 1., 2., .5]
        zeros = [8, 15, 1, 8]
        decoded = [weight(data, scales, zeros, i, j, 4, 2)
                   for i in range(2) for j in range(4)]
        self.assertEqual(decoded, [-1.25, 1.5, 0, 0, -2, 0, -2.5, .5])

    def test_corrections_and_partial_sums(self):
        a, c = [9, 1, 2], [3, 1, 4]
        zx, zw = 4, 2
        raw = sum(x * w for x, w in zip(a, c))
        expanded = raw - zw * sum(a) - zx * sum(c) + len(c) * zx * zw
        direct = sum((x-zx) * (w-zw) for x, w in zip(a, c))
        self.assertEqual(expanded, direct)
        self.assertEqual(.5 * 10 + 2 * -10, -15)

    def test_packed_lanes(self):
        codes = bytes([0, 7, 8, 15])
        product = (int.from_bytes(codes, "little") * 12)
        restored = bytes((x + 0xAC) % 256
                         for x in product.to_bytes(4, "little"))
        as_signed = list(memoryview(restored).cast("b"))
        self.assertEqual(as_signed, [-84, 0, 12, 96])
        self.assertEqual(as_signed, [12 * (c - 7) for c in codes])
        self.assertGreater((15 - 7) * 16, 127)

    def test_model(self):
        for bits, times in [(16, [8.40, 9.04, 9.70, 21.47]),
                            (4.25, [2.24, 2.88, 5.37, 21.47])]:
            for t, expected in zip((1, 64, 128, 512), times):
                self.assertAlmostEqual(modeled_us(bits, t), expected, 2)


class TrainingTests(unittest.TestCase):
    def test_update_and_reversal(self):
        w = .49
        for expected in [0, 1, 1, 1, 1, 1, 0]:
            self.assertEqual(round(w), expected)
            grad, _ = fake_gradients([w], [.85], 1, 1)
            w -= .05 * grad[0]

    def test_scale(self):
        w = [.49, 1.7]
        dw, ds = fake_gradients(w, w, 1., 1)
        self.assertEqual(dw, [-.49, 0.])
        self.assertAlmostEqual(ds, -.4599)

        def loss(s):
            u = [s * max(-1, min(1, round(x/s))) for x in w]
            return .5 * sum((a-b)**2 for a, b in zip(u, w))

        h = 1e-5
        diff = (loss(1+h) - loss(1-h)) / (2*h)
        self.assertAlmostEqual(diff, -.7)

    def test_targets(self):
        a, b = 1., 3.
        for y in [-1., 0., 1., 2., 3., 4.]:
            self.assertEqual((y-a)**2 + (y-b)**2,
                             2*(y-2)**2 + (a-b)**2/2)


class EvaluationTests(unittest.TestCase):
    def test_paired_counts(self):
        self.assertEqual(paired_p(0, 0), 1.)
        self.assertEqual(paired_p(16, 0), 1 / 32768)
        self.assertAlmostEqual(paired_p(37, 21), .0479403241)
        self.assertAlmostEqual(1 - .05**.01, .029513, 6)
        self.assertGreater(.4, .6**2)
        self.assertLess(.4, sqrt(.6**2))

    def test_success_cost(self):
        baseline, candidate = 100 * 3330 / 100, 100 * 5114 / 160
        self.assertLess(candidate, baseline)
        self.assertGreater(candidate/84, baseline/89)
        self.assertAlmostEqual(candidate/84 / (baseline/89), 1.017, 3)
        self.assertAlmostEqual((5114/84) / (3330/89), 1.627, 3)


if __name__ == "__main__":
    unittest.main()
