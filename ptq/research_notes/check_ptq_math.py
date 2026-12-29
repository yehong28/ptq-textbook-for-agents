"""Independent PTQ examples. Run with Python 3 and NumPy, without model files.

Inputs are synthetic except for the GPTAQ Table 6 arithmetic in test 28.
No code from the cloned projects is imported.
Each check either raises an error or prints its key values for the reader.
"""
from itertools import product
from math import exp
import unittest

import numpy as np

CANDIDATES = np.array(list(product([0.0, 1.0], repeat=2)))


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def vec(x):
    return np.array2string(np.asarray(x), precision=6, separator=", ")


def squared_norm(x):
    return np.sum(x**2, axis=-1)


def centered_refit(w, dense_inputs, compressed_inputs, damping=0.0):
    """Solve for the continuous correction, regularized toward the original w."""
    z = compressed_inputs
    gram = z @ z.T
    projected = (w @ (dense_inputs - z)) @ z.T
    return w + np.linalg.solve(gram + damping * np.eye(len(gram)), projected.T).T


def affine_quantize(row, bits):
    """Cover zero, integer zero point, ties to even. All-zero groups map to zero."""
    low = min(0.0, row.min())
    high = max(0.0, row.max())
    maximum = 2**bits - 1
    step = (high - low) / maximum if low != high else 1.0
    zero = np.clip(np.rint(-low / step), 0, maximum)
    codes = np.clip(np.rint(row / step) + zero, 0, maximum)
    return step, zero, codes, step * (codes - zero)


class TextbookChecks(unittest.TestCase):
    def test_01_grid(self):
        w = np.array([-1.0, -0.4, 0.25, 2.0])
        step, zero, code, q = affine_quantize(w, 2)
        assert_close([step, zero], [1, 1])
        assert_close(code, [0, 1, 1, 3])
        assert_close(q, [-1, 0, 0, 2])
        assert_close(affine_quantize(np.zeros(4), 2)[-1], np.zeros(4))
        assert_close([np.rint(0.5 + 1), np.rint(0.5) + 1], [2, 1])
        # One shared grid vs two smaller groups under the same rounding rule.
        grouped = np.concatenate([affine_quantize(a, 2)[-1] for a in np.split(w, 2)])
        assert_close(grouped, [-1, -1 / 3, 0, 2])
        print("01 affine", vec(q), "squared error", vec(squared_norm(w - q)),
              "grouped", vec(grouped), "squared error", vec(squared_norm(w - grouped)))

    def test_02_fixed_scalar_grids(self):
        x = np.array([[1.0, 0.0], [0.8, 0.6]])
        h = x @ x.T
        for w, best in [(np.array([0.44, 0.42]), 2), (np.array([0.1, 0.08]), 0)]:
            e = w - CANDIDATES
            direct = squared_norm(e @ x)
            quadratic = np.einsum("ni,ij,nj->n", e, h, e)
            assert_close(direct, quadratic)
            self.assertEqual(direct.argmin(), best)
            self.assertEqual(squared_norm(e).argmin(), 0)
            if best == 2:
                self.assertGreater(direct[0], np.trace(h) / 4)
                assert_close(direct[0], 0.66568)
            print("02 row", vec(w), "output losses in order 00 01 10 11", vec(direct))

    def test_03_constrained_error(self):
        x = np.array([[1.0, 0.0], [0.8, 0.6]])
        h = x @ x.T
        c = -0.44
        col = np.linalg.solve(h, [1, 0])
        delta = c * col / col[0]
        full = squared_norm(delta @ x)
        assert_close(full, c**2 / col[0])
        assert_close((delta @ h)[1], 0)
        assert_close(full, 0.069696)
        print("03 delta", vec(delta), "full SSE", vec(full), "half", vec(full / 2))

    def test_04_stationarity(self):
        # A nonzero residual can be orthogonal to the entire input row space.
        z = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        residual = np.array([0.0, 0, 2.0])
        assert_close(residual @ z.T, [0, 0])
        print("04 nonzero residual norm", np.linalg.norm(residual), "zero gradient")

    def test_05_asymmetric_target(self):
        w = np.array([0.44, 0.42])
        z = np.eye(2)
        x = np.diag([1.5, 0.75])
        refit = centered_refit(w, x, z)
        symmetric = squared_norm((CANDIDATES - w) @ z)
        asymmetric = squared_norm(CANDIDATES @ z - w @ x)
        assert_close(refit, [0.66, 0.315])
        assert_close(asymmetric, squared_norm((CANDIDATES - refit) @ z))
        self.assertEqual(symmetric.argmin(), 0)
        self.assertEqual(asymmetric.argmin(), 2)
        # Explicit cross term for the selected row.
        e = (w - CANDIDATES[2]) @ z
        r = w @ (x - z)
        assert_close(asymmetric[2], e @ e + r @ r + 2 * e @ r)
        # For a correlated example, constrain the first coordinate after refit.
        z = np.array([[1.0, 0.0], [0.8, 0.6]])
        inv = np.linalg.inv(z @ z.T)
        center = centered_refit(w, x, z)
        forced = 1.0
        move = (forced - center[0]) * inv[0] / inv[0, 0]
        actual = center + move - w
        projected = inv - np.outer(inv[:, 0], inv[0, :]) / inv[0, 0]
        constrained = ((forced - w[0]) * inv[0] / inv[0, 0]
                       + (w @ (x - z)) @ z.T @ projected)
        assert_close(actual, constrained)
        assert_close((w @ x - (w + actual) @ z) @ z[1], 0)
        print("05 refit", vec(refit), "same-input SSE", vec(symmetric),
              "dense-target SSE", vec(asymmetric), "cross", vec(2 * e @ r))

    def test_06_ridge(self):
        z = np.diag([1.0, 3.0])
        x = 2 * z
        w = np.ones(2)
        lam = 3.0
        h = z @ z.T
        gamma = np.linalg.eigvalsh(h)
        alpha = np.mean(gamma / (gamma + lam))
        ridge = centered_refit(w, x, z, lam)
        scalar = w + alpha * (centered_refit(w, x, z) - w)
        assert_close(alpha, 0.5)
        assert_close(ridge, [1.25, 1.75])
        assert_close(scalar, [1.5, 1.5])

        def objective(v):
            return squared_norm(v @ z - w @ x) + lam * squared_norm(v - w)

        for v in (w, scalar, ridge, *CANDIDATES):
            e = v - ridge
            assert_close(objective(v) - objective(ridge), e @ (h + lam * np.eye(2)) @ e)
        print("06 alpha", alpha, "scalar and ridge objectives",
              vec([objective(scalar), objective(ridge)]))

    def test_07_smoothquant(self):
        a = np.array([2.0, 8.0])
        w = np.array([3.0, 1.0])
        pairs = []
        for alpha in (0, 0.5, 1):
            s = a**alpha / w**(1 - alpha)
            pair = (np.max(a / s), np.max(w * s))
            pairs.append(pair)
            assert_close(np.prod(pair), 8.0)
        print("07 ranges for alpha 0, 0.5, 1", vec(pairs))

    def test_08_cayley_sign(self):
        # R = I. Linear loss <G,R> with a purely skew G. The optimizer uses R.T.
        eye = np.eye(2)
        g = np.array([[0.0, 1], [-1, 0]])
        alpha = 0.1

        def cayley(y):
            a = 0.5 * alpha * y
            return np.linalg.solve(eye - a, eye + a)

        up = cayley(g)
        down = cayley(-g)
        assert_close(up.T @ up, eye)
        assert_close(down.T @ down, eye)
        losses = [np.sum(g * r) for r in (up, eye, down)]
        self.assertGreater(losses[0], losses[1])
        self.assertLess(losses[2], losses[1])
        # Mimic only the five inner fixed-point iterations for this unit input.
        v = -g.T
        y = eye + alpha * v
        for _ in range(5):
            y = eye + alpha * v @ (0.5 * (eye + y))
        self.assertLess(np.sum(g * y.T), 0)
        print("08 plus / initial / minus losses", vec(losses),
              "five-step orthogonality defect", f"{np.linalg.norm(y.T @ y - eye):.3g}")

    def test_09_codebooks(self):
        a = np.array([0, 1])
        sums = (a[:, None] + a[None, :]).ravel()
        self.assertEqual(len(np.unique(sums)), 3)
        d_in, d_out, g, m, b = 8192, 28672, 8, 2, 8
        rate = m * b / g + 16 * g * m * 2**b / (d_in * d_out) + 16 / d_in
        self.assertEqual(round(rate, 3), 2.002)
        print("09 four tuples produce", vec(sums), "AQLM rate", f"{rate:.8f}")

    def test_10_commvq(self):
        rot = np.array([[0.8, -0.6], [0.6, 0.8]])
        books = [np.array([[x, y], [-y, x]]) for x, y in [(1, 2), (3, -2)]]
        masks = np.eye(2)
        q = np.array([0.2, 0.7])
        k = sum(m @ c for m, c in zip(masks, books))
        direct = q @ (k @ rot).T
        cached = sum((q @ c.T) @ rot.T @ m.T for m, c in zip(masks, books))
        assert_close(direct, cached)
        print("10 per-entry rotated score", vec(direct))

    def test_11_allocation(self):
        c = np.array([1.0, 2.0])
        # Same cost per parameter produces equal rates despite unequal total c.
        n = np.array([1.0, 2.0])
        assert_close(0.5 * np.log2(c / n), [0, 0])
        # With equal costs per unit and a fixed total, only the gap grows by 0.5.
        b = np.array([2.75, 3.25])
        assert_close(np.diff(b), 0.5)
        assert_close(np.diff(c * 2 ** (-2 * b)), 0)
        print("11 sensitivity doubling at fixed total rate", vec(b))

    def test_12_damping(self):
        h = np.diag([1.0, 9.0])
        sigma = np.diag([3.0, 2.0])
        u = np.ones(2) / np.sqrt(2)  # coordinate in the shared eigenbasis
        lam = 3.0
        col = np.linalg.solve(h + lam * np.eye(2), u)
        delta = col / (u @ col)
        ratio = (delta @ sigma @ delta) / (delta @ h @ delta)
        penalized = (delta @ sigma @ delta) / (delta @ (h + lam * np.eye(2)) @ delta)
        v = u**2 / (np.diag(h) + lam) ** 2
        assert_close(ratio, (v @ np.diag(sigma)) / (v @ np.diag(h)))
        self.assertGreater(ratio, penalized)
        print("12 raw / penalized ratio", vec([ratio, penalized]))

    def test_13_noise(self):
        # Independent +/-1 activation noise. Average exactly over four outcomes.
        noise = 2 * CANDIDATES - 1
        for q in [np.array([1, 1]), np.array([0, 1])]:
            assert_close(np.mean((noise @ q) ** 2), q @ q)
        # A deterministic quantization error can also have a nonzero cross term.
        w, qw, x, qx = 0.6, 1.0, 1.4, 1.0
        actual = (w * x - qw * qx) ** 2
        separate = ((w - qw) * x) ** 2 + (qw * (x - qx)) ** 2
        assert_close([actual, separate], [0.0256, 0.4736])
        print("13 deterministic joint / separated SSE", vec([actual, separate]))

    def test_14_kivi(self):
        # R=G=32; 30 zeros, one 1 and a final 0.49 in the active key channel.
        # Query scaled so that the logits equal that channel. Only last value is 1.
        def output(t):
            return exp(t) / (30 + exp(1) + exp(t))
        full = output(0.49)
        compressed = output(1 / 3)
        self.assertGreater(full, compressed)
        # Persisted cache across K and V after exactly 1,024 tokens.
        bits = 3 + (16 - 3) * 32 / (2 * 1024)
        assert_close(bits, 3.203125)
        print("14 full / precompressed boundary output", vec([full, compressed]),
              "stored bits per KV scalar", bits)

    def test_15_paired_and_shift(self):
        ell = np.array([4.0, 3, 2, 1])
        assert_close([ell.mean(), ell[1:].mean()], [2.5, 2.0])
        estimates = []
        for a, b in [(1, 1), (5, 5)]:
            n = 10
            estimates.append((a + b) / n**2 - (a - b) ** 2 / n**3)
        assert_close(estimates, [0.02, 0.1])
        print("15 shifted mean", ell[1:].mean(), "paired variances", vec(estimates),
              "unpaired 0.05")

    def test_16_group_refresh(self):
        # 2-bit affine groups of two. A compensated second group can have
        # a different range from its outer-block snapshot.
        # A concrete four-column linear layer with no damping. Its first
        # two weights are rounded on one grid and the next two on another.
        x = np.eye(4)
        x[0, 3] = 3
        h = x @ x.T
        w = np.array([0.1, 1, 0.4, 1])
        snapshot = w[2:]
        q_first = affine_quantize(w[:2], 2)[-1]
        assert_close(q_first, [0, 1])
        forced = q_first - w[:2]
        current = snapshot - np.linalg.solve(h[2:, 2:], h[2:, :2] @ forced)
        assert_close(current, [0.4, 1.3])
        step, zero, _, _ = affine_quantize(snapshot, 2)
        stale = step * (np.clip(np.rint(current / step) + zero, 0, 3) - zero)
        fresh = affine_quantize(current, 2)[-1]
        assert_close(stale, [1 / 3, 1])
        assert_close(fresh, [1.3 / 3, 1.3])
        print("16 static snapshot / refreshed group", vec(stale), vec(fresh))

    def test_17_owq_columns(self):
        d = 4096
        r = 12 * (3.01 - 3) / (16 - 3) / 6
        widths = [d, d, d, d, d, 4 * d]
        heights = np.array([d, d, d, d, 4 * d, d])
        ratios = [1, 1, 1, 1, 0.25, 0.25]
        counts = [round(width * r * ratio) for width, ratio in zip(widths, ratios)]
        counts = [k + k % 2 for k in counts]
        self.assertEqual(counts, [6, 6, 6, 6, 2, 6])
        fraction = np.dot(heights, counts) / (12 * d**2)
        assert_close(fraction, 38 / (12 * d))
        print("17 OWQ columns", counts, "replacement rate", f"{3 + 13 * fraction:.8f}")

    def test_18_omniquant_targets(self):
        a, b = np.array([0.5, 0.7]), np.array([0.3, 1.1])
        for y in CANDIDATES:
            lhs = squared_norm(y - a) + squared_norm(y - b)
            rhs = 2 * squared_norm(y - (a + b) / 2) + 0.5 * squared_norm(a - b)
            assert_close(lhs, rhs)
        print("18 equal-loss target", vec((a + b) / 2), "with doubled curvature")

    def test_19_sensitivity_mask(self):
        scores = np.array([9.0, 5.0, 3.0, 2.0, 1.0])
        cutoff = sorted(scores, reverse=True)[2]
        self.assertEqual(np.sum(scores > cutoff), 2)
        self.assertEqual(np.sum(scores >= cutoff), 3)
        print("19 rank-three strict / inclusive counts", 2, 3)

    def test_20_shifted_calibration(self):
        # Off-domain drift on the first feature disappears, making the
        # calibration-optimal binary row inferior to the uncorrected one.
        w = np.array([0.44, 0.42])
        z = np.eye(2)
        correction = centered_refit(w, np.diag([1.5, 0.75]), z) - w
        q = np.rint(w + correction)
        on_calib = squared_norm((w + correction - q) @ z)
        on_holdout = squared_norm((w - q) @ z)
        baseline = squared_norm((w - np.rint(w)) @ z)
        assert_close([on_calib, on_holdout, baseline], [0.214825, 0.49, 0.37])
        print("20 corrected calibration / holdout / naive holdout",
              vec([on_calib, on_holdout, baseline]))

    def test_21_fixed_perturbation(self):
        # QEP Appendix B.3 fixes E_l across both methods. Here E is added
        # to the continuous center, as in that appendix.
        z = 1 - 1 / 4
        e2 = 1 / 3
        base = z * (1 + e2)
        corrected = z * (1 + (1 - z) / z + e2)
        assert_close([base, corrected], [1, 1.25])
        bounds = abs(1 - z) + np.abs(1 - np.array([base, corrected]))
        assert_close(bounds, [0.25, 0.5])
        print("21 fixed-error base / corrected output", vec([base, corrected]),
              "bounds", vec(bounds))

    def test_22_discrete_chain(self):
        grid = np.arange(4)
        dense, same_input, propagated = [1.0], [1.0], [1.0]
        for weight in [1.3, 2.0, 20 / 13]:
            dense.append(dense[-1] * weight)
            for stream, target in [(same_input, same_input[-1] * weight),
                                   (propagated, dense[-1])]:
                candidates = stream[-1] * grid
                best = np.argmin((candidates - target) ** 2)
                stream.append(candidates[best])
        assert_close(dense, [1, 1.3, 2.6, 4])
        assert_close(same_input, [1, 1, 2, 4])
        assert_close(propagated, [1, 1, 3, 3])
        print("22 dense / same-input / propagated outputs",
              vec(dense), vec(same_input), vec(propagated))

    def test_23_storage_basis(self):
        n = 4096**2
        mib = n * (4 + 20 / np.array([32, 128, 4096])) / (8 * 2**20)
        assert_close(mib, [9.25, 8.3125, 8.009765625])
        w = np.array([-1.0, -0.4, 0.25, 2.0])
        q = affine_quantize(w, 2)[-1]
        grouped = np.concatenate([affine_quantize(a, 2)[-1] for a in np.split(w, 2)])
        x = np.array([[1, 1, 1, 1], [0, 1, -1, 0], [0, 1, 1, 0]])
        assert_close((x @ (w - q)) ** 2, [0.0225, 0.4225, 0.0225])
        assert_close((x[-1] @ (w - grouped)) ** 2, (0.25 - 1 / 15) ** 2)
        print("23 storage in MiB", vec(mib))

    def test_24_sink_mask(self):
        # Two samples flattened along the token axis. Each first token is large.
        x = np.array([[100.0, 0, 1, 2], [60.0, 1, 2, 3]])
        full_scale = np.ptp(x) / 3
        excluded_scale = np.ptp(x[:, 1:]) / 3
        assert_close([full_scale, excluded_scale], [100 / 3, 1])
        mask = np.zeros(x.size, dtype=bool)
        for i in range(x.shape[0]):
            mask[i * 2048 : i * 2048 + 1] = True
        self.assertEqual(np.flatnonzero(mask).tolist(), [0])
        print("24 two-bit steps with / without sink", vec([full_scale, excluded_scale]))

    def test_25_guided_score(self):
        grads = np.array([[2.0, 0.0], [1.1, 1.1]])
        mean_abs = np.mean(np.abs(grads), axis=1)
        mean_square = np.mean(grads**2, axis=1)
        self.assertEqual(mean_abs.argmax(), 1)
        self.assertEqual(mean_square.argmax(), 0)
        print("25 mean absolute / mean square", vec(mean_abs), vec(mean_square))

    def test_26_qserve_layout(self):
        n, k, g = 4096, 4096, 128
        grouped_bytes = n * k // 2 + 2 * n + 2 * n * (k // g)
        channel_bytes = n * k // 2 + 4 * n
        paper_bits_per_weight = 4 + (8 + 4) / g + 16 / k
        grouped_bits_per_weight = 8 * grouped_bytes / (n * k)
        channel_bits_per_weight = 8 * channel_bytes / (n * k)
        rates = [paper_bits_per_weight, grouped_bits_per_weight, channel_bits_per_weight]
        assert_close(rates, [4.09765625, 4.12890625, 4.0078125])
        print("26 QServe logical G128 / stored G128 / stored channel", vec(rates))

    def test_27_projection(self):
        z = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        r = np.array([[1.0, 2.0, 3.0]])
        gram = z @ z.T
        c = r @ z.T
        p = z.T @ np.linalg.solve(gram, z)
        assert_close(p @ p, p)
        assert_close(np.trace(c @ np.linalg.solve(gram, c.T)), squared_norm(r @ p)[0])
        assert_close(squared_norm(r @ p) / squared_norm(r), [5 / 14])
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            assert_close(squared_norm(r - alpha * r @ p), 9 + (1 - alpha) ** 2 * 5)
        permuted = z[:, [2, 1, 0]]
        assert_close(permuted @ permuted.T, gram)
        w = np.array([[1.0, 1.0]])
        target = w @ z + r
        misaligned = (target - w @ permuted) @ permuted.T
        assert_close(misaligned, [[2, 2]])
        self.assertFalse(np.allclose(misaligned, c))
        print("27 projected fraction", vec(5 / 14), "unchanged Gram after permutation")

    def test_28_target_order(self):
        # GPTAQ Table 6, top LLaMA3-8B block. Rows are orders, columns solvers.
        ppl = np.array([[7.80, 7.68], [7.78, 7.36]])
        acc = np.array([[67.1, 69.2], [68.6, 69.6]])
        assert_close(ppl[:, 0] - ppl[:, 1], [0.12, 0.42])
        assert_close(acc[:, 1] - acc[:, 0], [2.1, 1.0])
        assert_close(acc[1] - acc[0], [1.5, 0.4])
        print("28 matched PPL reductions", vec(ppl[:, 0] - ppl[:, 1]))


if __name__ == "__main__":
    unittest.main()
