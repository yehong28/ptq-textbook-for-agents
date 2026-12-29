"""Run python numerics_checks.py with NumPy and CPU PyTorch.

Examples from floating point, experts, calibration, low-precision training,
binary networks and adapters. The four chapter snippets are included below.
All data are local constants. The tests need no model files or accelerators.
"""

from itertools import product
from math import comb, floor, log2
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import torch


def accumulate(S, mass, x, valid, weight):
    keep = valid.bool()
    rows = x.detach()[keep].double()
    r = weight[keep].double()
    rows = rows * r.sqrt().unsqueeze(1)
    S.addmm_(rows.T, rows)
    mass.add_(r.sum())


def scaled_step(loss, S, master, max_norm, optimizer):
    scaled = loss * S
    scaled.backward()
    grads = [p.grad for p in master if p.grad is not None]
    for g in grads:
        g.div_(S)
    if all(torch.isfinite(g).all().item() for g in grads):
        torch.nn.utils.clip_grad_norm_(master, max_norm)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def ternary(w):
    w = np.asarray(w, dtype=float)
    assert w.ndim == 1 and w.size > 0
    order = np.argsort(-np.abs(w), kind="stable")
    sums = np.cumsum(np.abs(w[order]), dtype=float)
    score = sums**2 / np.arange(1, len(w) + 1)
    k = int(score.argmax()) + 1
    b = np.zeros_like(w, dtype=np.int8)
    b[order[:k]] = np.sign(w[order[:k]])
    return sums[k-1] / k, b


def adapted(x, packed, A, B, gain, decode):
    with torch.no_grad():
        U = decode(packed).detach().to(x.dtype)
    base = x @ U.T
    return base + gain * ((x @ A.T) @ B.T)


def magnitudes(exp_bits, frac_bits, last_code):
    """Enumerate nonnegative finite codes in ascending order."""
    bias = 2**(exp_bits - 1) - 1
    levels = []
    for code in range(last_code + 1):
        e, f = divmod(code, 2**frac_bits)
        mantissa = int(e > 0) + f / 2**frac_bits
        levels.append(2**(max(e, 1) - bias) * mantissa)
    return np.array(levels)


E2M1 = magnitudes(2, 1, 7)
E4M3 = magnitudes(4, 3, 126)   # E4M3FN reserves 127 for NaN.
E5M2 = magnitudes(5, 2, 123)   # Exponent 31 is reserved.


def cast(x, levels=E2M1):
    """Saturating nearest conversion with even-code midpoint ties."""
    x = np.asarray(x, dtype=float)
    gap = np.abs(np.abs(x)[..., None] - levels)
    code = np.argmin(gap, axis=-1)
    above = np.minimum(code + 1, len(levels) - 1)
    tie = np.abs(np.abs(x) - levels[above]) == gap.min(axis=-1)
    return np.copysign(levels[np.where(tie & (code % 2 == 1), above, code)], x)


class Formats(unittest.TestCase):
    def test_normal_spacing(self):
        for dtype, gap, minimum in [(torch.float16, 1, 2**-14),
                                    (torch.bfloat16, 8, 2**-126)]:
            x = torch.tensor(1024.0, dtype=dtype)
            next_up = torch.nextafter(x, torch.tensor(float("inf"), dtype=dtype))
            self.assertEqual((next_up - x).item(), gap)
            self.assertEqual(torch.finfo(dtype).tiny, minimum)
            self.assertEqual((x + 2).item(), 1026 if gap == 1 else 1024)

    def test_fp8_range_and_underflow(self):
        for v, expected, p in [(E4M3, (448, 2**-6, 2**-9, 1/8), 3),
                               (E5M2, (57344, 2**-14, 2**-16, 1/4), 2)]:
            step = v[np.searchsorted(v, 1) + 1] - 1
            assert_allclose((v[-1], v[2**p], v[1], step), expected)
        x = np.array([0.001, 1000.])
        s = np.max(x) / E4M3[-1]
        self.assertAlmostEqual(s * E4M3[1] / 2, 0.00218, places=5)
        assert_allclose(cast(x / s, E4M3) * s, [0, 1000])
        self.assertEqual(cast(1000, E4M3), 448)
        self.assertTrue(np.all(cast(x, E5M2) > 0))

    def test_mxfp4_boundary(self):
        assert_array_equal(E2M1, [0, 0.5, 1, 1.5, 2, 3, 4, 6])
        assert_allclose(2 * cast(np.array([0.4, 0.8]) / 2), [0, 1])
        self.assertEqual((1.5 / 6) * E2M1[1], 0.125)
        x = np.array([7.] + [0.5]*31)
        self.assertEqual([2**(floor(log2(a)) - 2) for a in (7, 8)], [1, 2])
        for s, expected in [(1, 1), (2, 1 + 31/4)]:
            self.assertEqual(np.sum((x - s*cast(x/s))**2), expected)
        self.assertEqual((32*4 + 8) / 32, 4.25)

    def test_nvfp4_dot_with_zero_block(self):
        def blocks(x):
            t = np.abs(x).max() / (448*6) or 1.
            b = cast(np.abs(x).max(axis=1) / (6*t), E4M3)
            scale = t * b[:, None]
            codes = cast(np.divide(x, scale, out=np.zeros_like(x), where=scale > 0))
            return t, b, codes

        rng = np.random.default_rng(4)
        x, w = rng.normal(size=(2, 3, 16))
        x[1] = 0
        t, b, u = blocks(x)
        s, a, v = blocks(w)
        self.assertEqual(b[1], 0)
        assert_array_equal(u[1], np.zeros(16))
        actual = (t*b[:, None]*u).ravel() @ (s*a[:, None]*v).ravel()
        expected = t*s * ((a*b) @ np.sum(u*v, axis=1))
        assert_allclose(actual, expected)
        self.assertEqual(4*x.size + 8*len(b) + 32, 4.5*x.size + 32)


class Experts(unittest.TestCase):
    def test_distinct_experts_and_residency(self):
        size = 100_000_000 * (4 + 16/64) / 8 / 1e6
        self.assertEqual((8*size, 2*size), (425, 106.25))
        miss = comb(7, 2) / comb(8, 2)
        for batch, expected in [(4, 5.47), (16, 7.92)]:
            self.assertAlmostEqual(8*(1 - miss**batch), expected, places=2)

    def test_error_interaction(self):
        g = np.array([0.75, 0.25])
        for delta, expected in [([1, -3], 0), ([1, 3], 2.25)]:
            e = np.array(delta)
            direct = (g @ e)**2
            independent = (g*g) @ (e*e)
            self.assertEqual(direct, expected)
            self.assertEqual(direct, independent + 2*np.prod(g*e))
            self.assertEqual(g @ (e*e), 3)
            self.assertLessEqual(direct, g @ (e*e))

    def test_route_margin(self):
        logits = np.array([1., 0.75, 0.5, -1.])
        for delta in product([-0.12, 0., 0.12], repeat=4):
            selected = set(np.argsort(logits + delta)[-2:])
            self.assertEqual(selected, {0, 1})
        # At half the gap a tie is possible. A little more can swap the set.
        tie = logits + [0, -0.125, 0.125, 0]
        self.assertEqual(tie[1], tie[2])
        swap = logits + [0, -0.13, 0.13, 0]
        self.assertEqual(set(np.argsort(swap)[-2:]), {0, 2})


class Calibration(unittest.TestCase):
    def test_masked_streaming(self):
        x = torch.tensor([[[1., 2.], [float("nan"), 0.]],
                          [[2., -1.], [3., 0.]]], requires_grad=True)
        valid = torch.tensor([[1, 0], [1, 1]])
        E = torch.tensor([[0.5, 1.], [1., -1.]], dtype=torch.float64)
        for second_weight in (1., 0.5):
            w = torch.tensor([[1., 99.], [second_weight, second_weight]])
            S = torch.zeros((2, 2), dtype=torch.float64)
            mass = torch.zeros((), dtype=torch.float64)
            for i in range(2):
                sl = slice(i, i + 1)
                accumulate(S, mass, x[sl], valid[sl], w[sl])
            self.assertFalse(S.requires_grad)
            self.assertEqual(mass.item(), 1 + 2*second_weight)
            rows = x.detach()[valid.bool()].double()
            r = w[valid.bool()].double()
            direct = (r @ (rows @ E.T).square().sum(dim=1)) / r.sum()
            torch.testing.assert_close(torch.trace(E @ (S / mass) @ E.T), direct)
            torch.testing.assert_close(S, rows.T @ torch.diag(r) @ rows)
        self.assertEqual(8192**2 * 8 / 2**20, 512)

    def test_greedy_coverage(self):
        weights = dict(a=5, b=2, c=1, d=4)
        pool = [set("ab"), set("ac"), set("d")]
        seen, gains = set(), []
        for _ in range(2):
            new = [sum(weights[i] for i in item - seen) for item in pool]
            idx = int(np.argmax(new))
            seen.update(pool[idx])
            gains.append((idx, new[idx]))
        self.assertEqual(gains, [(0, 7), (2, 4)])

    def test_fragcal_panel(self):
        # Table 11, displayed percentage-point deltas from Pile-200.
        w2 = np.array([1.31, 2.36, 2.97, 0.54, 2.31, 1.50])
        self.assertTrue(np.all(w2 > 0))
        self.assertAlmostEqual(w2.mean(), 1.83, places=2)
        dropped = (w2.sum() - w2) / 5
        assert_allclose([dropped.min(), dropped.max()], [1.604, 2.090])
        sr = np.array([1.02, .28, .51, .06, .46, -.15])
        omni = np.array([.33, .03, .35, .08, -.69, -.41])
        gptq = np.array([-.25, -.98, 1.21, .63, -.84, 1.62])
        awq = np.array([.07, .25, .14, -.49, -.35, .15])
        self.assertAlmostEqual(((sr + omni - gptq - awq)/2).mean(), .06, places=2)

    def test_window_weight_reversal(self):
        self.assertEqual(32 * 2048, 128 * 512)
        token = np.array([.01135943, .01126539])
        window = np.array([.01394776, .01017858])
        gap = window - token
        self.assertAlmostEqual(-gap[1] / (gap[0] - gap[1]), .296, places=3)
        self.assertGreater(gap @ [.5, .5], 0)
        self.assertLess(gap @ [.25, .75], 0)


class Training(unittest.TestCase):
    def test_bfloat_update_and_randomized_rounding(self):
        w = torch.tensor(1., dtype=torch.bfloat16)
        step = 2**-10
        low = torch.nextafter(w, torch.zeros_like(w)).item()
        self.assertEqual(low, 1 - 2**-8)
        self.assertEqual((w - step).item(), 1)
        self.assertEqual((w.float() - 4*step).bfloat16().item(), low)
        p = step / (1 - low)
        self.assertEqual(p, .25)
        self.assertEqual((1 - p)*1 + p*low, 1 - step)
        self.assertEqual(p*(1-low)**2 - step**2, (1-step-low)*step)
        self.assertAlmostEqual((1 - p)**4, .32, places=2)

    def test_product_gradients_and_bytes(self):
        W = torch.tensor([[1., 2., 0.], [-1., 0., 3.]], requires_grad=True)
        X = torch.tensor([[1., 2.], [0., 1.], [2., 3.]], requires_grad=True)
        G = torch.tensor([[0.5, 1.], [-1., 3.]])
        (W @ X).backward(G)
        torch.testing.assert_close(W.grad, G @ X.T)
        torch.testing.assert_close(X.grad, W.T @ G)
        self.assertEqual((2 + 2 + 4 + 8, 2 + 2 + 4 + 2), (16, 10))

    def test_unscale_before_clipping_and_skip_overflow(self):
        def train(scale, target):
            p = torch.nn.Parameter(torch.tensor([1., 1.]))
            master = [p]
            opt = torch.optim.SGD(master, lr=0.5)
            loss = (p.half() * torch.tensor(target, dtype=torch.float16)).sum()
            scaled_step(loss, scale, master, 2.0, opt)
            self.assertIsNone(p.grad)
            return p.detach()

        expected = torch.tensor([.4, .2])
        for factor in (1., 128.):
            torch.testing.assert_close(train(factor, [3, 4]), expected)
        torch.testing.assert_close(train(1024., [100, 0]), torch.ones(2))

    def test_loss_scaling_at_an_fp16_boundary(self):
        def gradient(scale):
            w = torch.tensor(1., requires_grad=True)
            # The tiny derivative crosses an FP16 link in the backward pass.
            loss = w.half().float() * 2**-27
            (scale * loss).backward()
            return w.grad.item() / scale

        self.assertEqual(gradient(1.), 0.)
        self.assertEqual(gradient(128.), 2**-27)

    def test_delayed_scale_after_a_spike(self):
        # Use the last two maxima, with no additional headroom.
        history = [1., 1.]
        stream = [1024., 1., 1., 1.]
        decoded = []
        for peak in stream:
            s = max(history[-2:]) / E4M3[-1]
            x = np.array([peak, .001])
            decoded.append(s * cast(x / s, E4M3))
            history.append(peak)
        self.assertEqual(decoded[0][0], 1.)  # The spike saturates.
        self.assertEqual([d[1] == 0 for d in decoded], [False, True, True, False])

    def test_state_error_recursion(self):
        beta, fresh = .9, .002
        ref = compressed = 0.
        for n, g in enumerate([1., 3., -1., 2.], 1):
            ref = beta*ref + (1-beta)*g
            compressed = beta*compressed + (1-beta)*g + fresh
            self.assertAlmostEqual(compressed - ref, fresh*(1-beta**n)/(1-beta))


class Binary(unittest.TestCase):
    def test_sign_planes(self):
        w = np.array([-3., -.2, .3, 2.5])
        for scale, error in [(1.5, 6.38), (1.25, .13)]:
            a = np.abs(w).mean()
            w -= a*np.sign(w)
            self.assertAlmostEqual(a, scale)
            self.assertAlmostEqual(w @ w, error)

    def test_ternary_optimum(self):
        example = np.array([-3., -.2, .3, 2.5])
        a, b = ternary(example)
        self.assertEqual(a, 2.75)
        assert_array_equal(b, [-1, 0, 0, 1])
        self.assertAlmostEqual(np.sum((example - a*b)**2), .255)
        all_codes = np.array(list(product([-1, 0, 1], repeat=4)))
        norms = (all_codes**2).sum(axis=1)
        for w in (example, np.zeros(4), np.array([1., -1., 0., 1.])):
            scales = np.maximum(all_codes @ w, 0) / np.maximum(norms, 1)
            losses = ((w - scales[:, None]*all_codes)**2).sum(axis=1)
            a, b = ternary(w)
            self.assertAlmostEqual(np.sum((w - a*b)**2), losses.min())
        # Convert before taking the absolute value of the int8 minimum.
        magnitude, signs = ternary(np.array([-128, 0, 0], dtype=np.int8))
        self.assertEqual(magnitude, 128.)
        assert_array_equal(signs, [-1, 0, 0])

    def test_xnor_and_integer_dot(self):
        b = np.array([1, -1, 1, 1, -1])
        c = np.array([-1, -1, 1, -1, -1])
        x, y = (sum(1 << i for i, t in enumerate(v) if t > 0) for v in [b, c])
        mask = (1 << len(b)) - 1
        self.assertEqual(2 * (~(x ^ y) & mask).bit_count() - len(b), b @ c)
        q = np.array([-5, -3, 2, 0, 7])
        self.assertEqual(2*q[b == 1].sum() - q.sum(), b @ q)
        self.assertLessEqual(3**5, 256)
        self.assertEqual((128+16, 128+8*16, 2*(128+16), 144+96+16),
                         (144, 256, 288, 256))


class Adapters(unittest.TestCase):
    def test_all_gradients_including_input(self):
        packed = torch.tensor([[1, 3, 4], [0, 3, 2]], dtype=torch.uint8)
        x = torch.tensor([[1., -1., 2.], [1., 0., 1.]], requires_grad=True)
        A = torch.tensor([[1., 0., 2.]], requires_grad=True)
        B = torch.tensor([[1.], [-2.]], requires_grad=True)
        gain = .5

        def decode(codes):
            return (codes.float() - 2) * .25

        U = decode(packed)
        y = adapted(x, packed, A, B, gain, decode)
        G = torch.tensor([[1., -3.], [0., 2.]])
        y.backward(G)
        torch.testing.assert_close(y, x @ (U + gain*B @ A).T)
        torch.testing.assert_close(B.grad, gain*G.T @ (x @ A.T))
        torch.testing.assert_close(A.grad, gain*(G @ B).T @ x)
        torch.testing.assert_close(x.grad, G @ U + gain*(G @ B) @ A)

    def test_zero_initialization(self):
        x = torch.tensor([[1., -1.]], requires_grad=True)
        w = torch.tensor([[2., 3.]], requires_grad=True)
        for value in (0., 1.):
            A = torch.tensor([[value, 0.]], requires_grad=True)
            B = torch.zeros(1, 1, requires_grad=True)
            y = adapted(x, w, A, B, 1., lambda v: v)
            torch.testing.assert_close(y, x @ w.T)
            x.grad = None
            y.sum().backward()
            self.assertEqual(A.grad.norm().item(), 0)
            self.assertEqual(B.grad.item(), value)
            self.assertIsNone(w.grad)
            torch.testing.assert_close(x.grad, w.detach())

    def test_merge_and_double_quantization(self):
        W, D = .49, .2
        self.assertEqual((round(W)+D, round(round(W)+D), round(W+D)), (.2, 0, 1))
        self.assertEqual(16*(4096 + 4096), 4096**2 / 128)
        cost = 8/64 + 32/(64*256)
        self.assertEqual(cost, .126953125)
        self.assertAlmostEqual((.5-cost)*1e9 / 8 / 1e6, 46.6, places=1)

    def test_rank_one_repair(self):
        residual = np.diag([.4, .1])
        L, s, R = np.linalg.svd(residual)
        first, second = [s[i]*np.outer(L[:, i], R[i]) for i in range(2)]
        self.assertAlmostEqual(np.sum(residual**2), .17)
        self.assertAlmostEqual(np.sum((residual - first)**2), .01)
        H = np.diag([1, 100])
        self.assertGreater(np.sum((second @ H)*second), np.sum((first @ H)*first))


if __name__ == "__main__":
    unittest.main()
