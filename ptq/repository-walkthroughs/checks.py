"""Independent small calculations. No repository imports, weights or network calls."""
from bisect import bisect_left
from itertools import accumulate
from math import ceil, cos, floor, isclose, log, log2, sin, sqrt
from statistics import mean
import struct
import unittest


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def kl(p, q):
    return sum(x * log(x / y) for x, y in zip(p, q, strict=True))


def rotate(pair, angle):
    x, y = pair
    return x*cos(angle) - y*sin(angle), x*sin(angle) + y*cos(angle)


class MethodChecks(unittest.TestCase):
    def test_002_pair_before_max(self):
        def statistic(seq):
            return max(mean(seq[i:i+2]) for i in range(0, len(seq), 2))
        first, second = [10, 0, 8, 0], [10, 8, 0, 0]
        self.assertEqual(sorted(first), sorted(second))
        self.assertEqual((max(first), statistic(first), statistic(second)), (10, 5, 9))

    def test_003_feedback_on_shared_trailing_columns(self):
        # One scalar per block. The second solve reads the surviving trailing column.
        original = [0.4, 0.6]
        def sweep(weight, upper):
            work = weight[:1]
            q0 = round(work[0])
            err = (work[0] - q0) / 1.0
            work[0] -= err
            weight[1] -= err * upper
            return q0, round(weight[1])
        shared = original.copy()
        sweep(shared, 0.5)
        self.assertAlmostEqual(shared[1], 0.4)
        self.assertEqual(sweep(shared, 0), (0, 0))
        self.assertEqual(sweep(original.copy(), 0), (0, 1))
        self.assertEqual(shared[0], original[0])

    def test_006_row_score_against_token_outputs(self):
        # Token columns (1, 1.4) and (1, .2) give H = [[1,.8],[.8,1]].
        tokens = [(1, 1.4), (1, 0.2)]
        residual_without_group = (0, 1)
        def direct(c):
            return mean(dot((-c, 1), token)**2 for token in tokens)
        old = 0.25
        cross = mean(dot(residual_without_group, x) * x[0] for x in tokens)
        for c in [0, 0.25, 0.5, 1, 2]:
            increment = c*c - old*old - 2*cross*(c-old)
            self.assertAlmostEqual(direct(old) + increment, direct(c))
        self.assertLess(direct(1), direct(0))
        self.assertAlmostEqual(direct(1), 0.4)
        # Omitting cross terms selects zero.
        self.assertLess(0**2 + 1, 1**2 + 1)

    def test_006_native_and_exported_storage(self):
        for u in [0, 1, 32767, 32768, 65535]:
            signed, = struct.unpack('<h', struct.pack('<H', u))
            self.assertEqual(signed % 65536, u)
        self.assertEqual(signed, -1)
        n = 4096**2
        codes, table, scales = n // 8 * 2, 65536 * 8 * 2, 4096 * 2
        self.assertEqual((codes, table, scales), (4 << 20, 1 << 20, 8192))
        self.assertEqual(8*(codes+table+scales)/n, 2.50390625)

    def test_007_rotated_cross_blocks(self):
        # Two identical activation blocks and opposite residuals. The full output cancels.
        def hadamard(x):
            a, b = x
            return (a+b)/sqrt(2), (a-b)/sqrt(2)
        x = hadamard([1, 0])
        u, v = hadamard([1, 0]), hadamard([-1, 0])
        full = (dot(u, x) + dot(v, x))**2
        diagonal_blocks = dot(u, x)**2 + dot(v, x)**2
        self.assertAlmostEqual(full, 0)
        self.assertAlmostEqual(diagonal_blocks, 2)

    def test_049_prerope_rotation_and_reflection(self):
        q, k = (1, 2), (0.5, -1)
        a, b, theta, s = 0.3, 0.7, 0.2, 3
        reference = dot(rotate(q, a), rotate(k, b))
        q1 = rotate([x/s for x in q], theta)
        k1 = rotate([x*s for x in k], theta)
        self.assertAlmostEqual(dot(rotate(q1, a), rotate(k1, b)), reference)
        reflected = dot(rotate([q[0], -q[1]], a), rotate([k[0], -k[1]], b))
        self.assertFalse(isclose(reflected, reference))
        q2 = rotate([x/(s+1e-8) for x in q], theta)
        self.assertAlmostEqual(dot(rotate(q2, a), rotate(k1, b)), reference*s/(s+1e-8), places=13)

    def test_049_scale_recurrence(self):
        # The unguarded real-valued recurrence of Eqs. 6–8.
        def inv_rms(xs):
            return 1 / sqrt(mean(v*v for v in xs))
        x, y, z = [3, 4], [1, 2], [2, -1]
        s1 = inv_rms(x)
        returned = [s1*(a+b) for a,b in zip(x, y)]
        s2 = s1 * inv_rms(returned)
        self.assertAlmostEqual(s2, inv_rms([4, 6]))
        h = [a*inv_rms(returned)+s2*b for a,b in zip(returned, z)]
        for expected, actual in zip((6, 5), h):
            self.assertAlmostEqual(expected, actual/s2)

    def test_049_explicit_logits_branch(self):
        p, q = [0.9, 0.1], [0.1, 0.9]
        m = [(x+y)/2 for x, y in zip(p, q)]
        mixture = (kl(p, m) + kl(q, m))/2
        ordinary = (kl(p, q) + kl(q, p))/2
        self.assertAlmostEqual(mixture, 0.3680642071684971)
        self.assertAlmostEqual(ordinary, 1.7577796618689758)
        self.assertLess(mixture, log(2))
        self.assertGreater(ordinary, log(2))

    def test_065_discrete_prefix(self):
        # A zero change still consumes a selected group. The next change crosses the bound.
        groups = 101
        candidates = ceil(0.01 * groups)
        changes = [0, 1.5][:candidates]
        cumulative = [sqrt(t) for t in accumulate(x*x for x in changes)]
        old_norm = 100
        keep = 1 + bisect_left(cumulative, 0.01 * old_norm)
        accepted = changes[:keep]
        self.assertEqual((candidates, len(accepted), sum(x != 0 for x in accepted)), (2, 2, 1))
        self.assertAlmostEqual(sqrt(dot(accepted, accepted))/old_norm, .015)
        self.assertEqual(1 + bisect_left([1.0, 1.5], 1.0), 1)

    def test_065_persistent_target(self):
        # Two small accumulated steps cross a decision boundary with no table change.
        def nearest(x):
            return min((0, 1), key=lambda code: (x-code)**2)
        target = decoded = reset_each_step = 0
        for _ in range(2):
            target += 0.3
            decoded = nearest(target)
            reset_each_step = nearest(reset_each_step + 0.3)
        self.assertEqual((decoded, reset_each_step), (1, 0))

    def test_069_detached_loss_denominator(self):
        # Two equally sized scalar batches with squared error, evaluated at w=0.
        residuals = [0 - target for target in (-1, 3)]
        raw = [2*r for r in residuals]
        normalized = [g / (r*r) for g, r in zip(raw, residuals)]
        self.assertEqual(mean(raw), -2)
        self.assertAlmostEqual(mean(normalized), 2/3)

    def test_071_absolute_before_or_after_mean(self):
        tokens = [(10, 2), (-10, 2)]
        before = [mean(map(abs, channel)) for channel in zip(*tokens)]
        after = [abs(mean(channel)) for channel in zip(*tokens)]
        self.assertEqual(before, [10, 2])
        self.assertEqual(after, [0, 2])

    def test_078_two_sign_conventions(self):
        u, v = [1, -1, 1], [-1, -1, 1]
        def encode(signs):
            return [int(s < 0) for s in signs]
        def decode(bits):
            return [1 - 2*b for b in bits]
        a, b = encode(u), encode(v)
        self.assertEqual(a, [0, 1, 0])
        self.assertEqual((decode(a), decode(b)), (u, v))
        # Applying the opposite convention to both factors cancels in a product.
        opposite = lambda bits: [2*t - 1 for t in bits]
        self.assertEqual(dot(opposite(a), opposite(b)), dot(u, v))
        self.assertEqual(dot(opposite(a), decode(b)), -dot(u, v))

    def test_081_mxfp4_scale(self):
        # Neither normalized probe is equidistant from the nearest E2M1 levels.
        def levels(peak, probe):
            simulated = 2**(floor(log2(peak + 2**-23)) - 2)
            packed = 2**ceil(log2(peak / 6))
            values = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
            def decode(scale):
                return scale * min(values, key=lambda z: abs(probe/scale - z))
            return simulated, packed, decode(simulated), decode(packed)
        self.assertEqual(levels(7, 0.375), (1, 2, 0.5, 0))
        self.assertEqual(levels(6, 0.375), (1, 1, 0.5, 0.5))

    def test_085_threshold_union(self):
        x = ((6, 1, 0, 0), (5, 0.25, 0, 0))
        columns = {i for r in x for i, a in enumerate(r) if abs(a) >= 6}
        self.assertEqual(columns, {0})
        local = [max(abs(a) for a in r if abs(a) < 6) for r in x]
        global_mask = [max(abs(a) for j, a in enumerate(r) if j not in columns) for r in x]
        self.assertEqual((local, global_mask), ([1, 5], [1, 0.25]))
        self.assertEqual([round(127*x[1][1]/scale[1]) for scale in (local, global_mask)], [6, 127])

    def test_095_scored_and_installed_errors(self):
        # One selected coordinate. Scores assume addition, deployment uses subtraction.
        w, q = 1, 1.25
        candidate = q - w
        self.assertEqual(((q + candidate - w)**2, (q - candidate - w)**2), (0.25, 0))

    def test_097_center_and_variance(self):
        def energy_ratio(x):
            return mean(a**4 for a in x) / mean(a*a for a in x)**2
        for x, raw in (((4, 2, 2, 2), 76/49), ((1, 0), 2)):
            self.assertAlmostEqual(energy_ratio(x), raw)
            y = [a - mean(x) for a in x]
            d = len(y)
            m = mean(a*a for a in y)
            scale = sqrt(m) + 1e-8
            diag = [(a/scale)**2 for a in y]
            var = sum((z-mean(diag))**2 for z in diag)/(d-1)
            self.assertAlmostEqual(var, d/(d-1)*(m/scale**2)**2*(energy_ratio(y)-1))
            self.assertAlmostEqual(var, 1.7777776956657416 if d == 4 else 0)
            self.assertNotAlmostEqual(var + 1, raw)

    def test_098_mixed_feedback(self):
        # Scalar tiles. The right edge and top edge share their corner.
        starts = [(1, 1), (0, 1), (0, 1), (0, 0)]
        w = [[0.32, 0.0], [0.0, 0.4]]
        def sweep(order, mixed):
            hat = [[0, 0], [0, 0]]
            for i, j in order:
                while i < 2 and j >= 0:
                    val = w[i][j]
                    if i == 0:
                        val += 0.7 * (w[1][j] - hat[1][j])
                    if j == 0:
                        val += 0.75 * (w[i][1] - hat[i][1])
                    if mixed and i == j == 0:
                        val += 0.7 * 0.75 * (w[1][1] - hat[1][1])
                    hat[i][j] = round(val)
                    i, j = i+1, j-1
            return hat
        self.assertEqual(sweep(starts, True), [[1, 0], [0, 0]])
        self.assertEqual(sweep(starts, False), [[0, 0], [0, 0]])
        self.assertEqual(sweep(starts, True), sweep(list(dict.fromkeys(starts)), True))

    def test_099_conditional_update(self):
        # H^-1 has diagonal 1 and off-diagonal 0.5.
        corr = 0.5
        def objective(x, y):
            return (x*x - 2*corr*x*y + y*y)/(1 - corr**2)
        first_error, second = 0.4, 0.6
        subtract = second - first_error * corr
        add = second + first_error * corr
        self.assertAlmostEqual(objective(first_error, second - subtract), 0.16)
        self.assertAlmostEqual(objective(first_error, second - add), 28/75)
        self.assertEqual([round(subtract), round(add)], [0, 1])

    def test_099_fit_zero_filled_group(self):
        def fit(values):
            mu = mean(values)
            return mu, mean(abs(v - mu) for v in values)
        w = (1, 3, 100, 100)
        low = (True, True, False, False)
        self.assertEqual(fit([v*m for v, m in zip(w, low)]), (1, 1))
        self.assertEqual(fit([v for v, m in zip(w, low) if m]), (2, 1))
        self.assertEqual(1 + floor(10 * 0.9), 10)

    def test_126_window_schedule(self):
        def schedule(middle_width, stride):
            start = 4 - stride
            count = ceil((32 - 2*start - middle_width)/stride) + 1
            windows = [range(s) for s in range(1, 5)]
            for j in range(count):
                left = start + j*stride
                windows.append(range(left, min(left+middle_width, 32)))
            return windows + [range(i, 32) for i in range(28, 32)]
        release, paper = schedule(4, 2), schedule(2, 1)
        self.assertEqual([len(s) for s in (release, paper)], [21, 33])
        self.assertEqual([sum(map(len, s)) for s in (release, paper)], [72, 70])
        self.assertEqual((release[4], release[-5]), (range(2, 6), range(26, 30)))
        self.assertEqual(set(release[3]) & set(release[4]), {2, 3})
        self.assertEqual(set(release[-4]) & set(release[-5]), {28, 29})

    def test_126_suffix_affects_quantized_prefix(self):
        def quantize_first_half(row):
            step = (max(row)-min(row))/3
            return [round(x/step)*step for x in row[:2]] + row[2:]
        self.assertEqual(quantize_first_half([0, 1, 2, 9]), [0, 0, 2, 9])
        self.assertEqual(quantize_first_half([0, 1, 2, 3]), [0, 1, 2, 3])

    def test_127_shift_and_normalization(self):
        def targets(k, tokens):
            seq = [-100]*k + tokens
            return [b if a >= 0 else -100 for a, b in zip(seq, seq[1:])]
        self.assertEqual(targets(2, [10, 11, 12]), [-100, -100, 11, 12])
        def perplexity(k):
            labels = targets(k, list(range(1024)))
            self.assertEqual(sum(t >= 0 for t in labels), 1023)
            return 10**(1023 / len(labels))
        self.assertEqual(perplexity(0), 10)
        self.assertAlmostEqual(perplexity(100), 8.146157544814272)

    def test_128_endpoint_screening(self):
        def error(group):
            step = (max(group) - min(group))/3
            return sum((x - round(x/step)*step)**2 for x in group)
        row = [0, 1, 2, 9]
        self.assertEqual(error(row), 2)
        self.assertAlmostEqual(error(row)-error(row[:-1]), 17/9)

    def test_128_fractional_zero(self):
        # Assume the first-level scale and zero have already been reconstructed.
        w, scale = 4, 0.5
        def decoded(x, zero):
            code = min(7, max(0, round(x/scale + zero)))
            return scale*(code-zero)
        self.assertEqual(decoded(w, 0.25), 3.375)
        self.assertGreater((w-decoded(w, 0.25))**2, 0.04)
        self.assertEqual(w+decoded(0, 0.25), 3.875)
        self.assertEqual(w+decoded(0, 1), w)

    def test_143_column_ranking(self):
        columns = [(3, 0), (2.2, 2.2)]
        def norm(v):
            return sqrt(sum(x*x for x in v))
        raw = list(map(norm, columns))
        score = [norm([x*x for x in col]) for col in columns]  # unit factor diagonal
        self.assertLess(raw[0], raw[1])
        self.assertGreater(score[0], score[1])
        self.assertAlmostEqual(score[1], 4.84*sqrt(2))

    def test_143_haar_residual(self):
        a, b = 0.70710677, 0.70703125
        u, v = 1.25, -3.
        lo, hi = a*(u+v), a*(u-v)
        for fitted_low in (0, 2.5, -4):
            sub = b*fitted_low
            self.assertAlmostEqual(a*((u-sub)-(v-sub)), hi)
        self.assertAlmostEqual(b*(lo+hi), 2*a*b*u)
        self.assertAlmostEqual(b*(lo-hi), 2*a*b*v)
        self.assertAlmostEqual(2*a*b, 0.99989, places=5)

    def test_144_ssqr_overflow(self):
        def decode(v, scale=0.5, zero=8):
            raw = round(v/scale + zero)
            code = min(15, max(0, raw))
            dense = scale*(code-zero)
            correction = v-dense if raw != code else 0.
            return code, dense+correction, correction
        self.assertEqual(decode(3.6), (15, 3.5, 0))
        code, value, correction = decode(4.2)
        self.assertEqual((code, value), (15, 4.2))
        self.assertAlmostEqual(correction, 0.7)
        self.assertEqual(floor(4096*0.01), 40)

    def test_144_huffman_rate(self):
        frequencies = (0.75, 0.25)
        lengths = (1, 1)
        self.assertEqual(dot(frequencies, lengths), 1)
        self.assertAlmostEqual(-sum(p*log2(p) for p in frequencies), 0.81127812446)

    def test_157_translation_and_running_mask(self):
        def score(values):
            return max(map(abs, values))/sqrt(mean(x*x for x in values))
        self.assertGreater(score([1] + [0]*127), 8)
        self.assertLess(score([2] + [1]*127), 8)
        mask, count = None, 0
        for value in (10, 2, 4):
            if mask is None:
                mask = abs(value)
            else:
                mask *= count / (count + 1)
                count += 1
                mask += abs(value)/count
        self.assertEqual((mask, count), (3, 2))

    def test_158_codes_and_partial_sums(self):
        codes = (1, 2, 128, 255)
        word = int.from_bytes(bytes(codes), "little")
        self.assertEqual(word, 0xff800201)
        self.assertEqual(tuple((word >> (8*i)) & 255 for i in range(4)), codes)
        for books, width in ((1, 4), (2, 8)):
            self.assertEqual((32//width)*books*256*2, 4096)
        x = [3, -1] + [0]*6
        a, b = [1, 0] + [1]*6, [0, 1] + [2]*6
        table_sum = (dot(a, x) + dot(b, x))/2
        self.assertEqual(table_sum, 1)
        self.assertEqual(table_sum, dot([(i+j)/2 for i,j in zip(a,b)], x))

    def test_159_two_omission_objectives(self):
        pairs = [(-2, -2.2), (-2.1, -3)]
        self.assertEqual(min(range(2), key=lambda i: -pairs[i][0]), 0)
        self.assertEqual(min(range(2), key=lambda i: pairs[i][1]-pairs[i][0]), 1)
        self.assertEqual(sum(range(24, 31)), 189)

    def test_160_global_cutoff_and_last_step(self):
        for row, k in [([1,2,3,4], 2), ([1,3,3,4], 3)]:
            boundary = sorted(row, reverse=True)[k-1]
            self.assertEqual([w for w in row if w > boundary], [4])
        ratio = 28
        self.assertEqual(ratio%10-(ratio//10)%10, 6)
        for initial in (0, 0.04):
            def step(done):
                updated = initial+0.01
                return updated if done else initial
            self.assertAlmostEqual(step(True)-step(False), 0.01)

    def test_171_full_source_threshold_and_replay(self):
        # The cutoff is taken across all source positions, including causal zeros.
        row = [0.01]*100 + [0.0]*924
        cutoff = sorted(row)[int(0.9*len(row))]
        self.assertEqual(cutoff, 0)
        self.assertEqual(sum(v > cutoff for v in row), 100)
        self.assertEqual(sum(v > 0.01 for v in row[:100]), 0)
        old = (0.2, 0.3, 0.5)
        rewritten = (0, old[1]/sum(old[1:]), old[2]/sum(old[1:]))
        self.assertLess(old[1], 0.35)
        self.assertGreater(rewritten[1], 0.35)
        self.assertAlmostEqual(rewritten[1], 0.375)

    def test_175_gate_aware_gram(self):
        probabilities = (0.45, 0.15)
        affinity = [p/sum(probabilities) for p in probabilities]
        inputs = ((2, 0), (0, 2))
        weighted = [[sqrt(c)*x for x in col] for col,c in zip(inputs, affinity)]
        diag = [sum(x*x for x in row) for row in zip(*weighted)]
        for value, expected in zip(diag, (3,1)):
            self.assertAlmostEqual(value, expected)
        self.assertNotEqual(diag, [4*c*c for c in affinity])

    def test_176_fp8_bias_and_subnormals(self):
        mantissa, exponent, limit = 5, 2, 7.875
        sig = 2-2**(-mantissa)
        bias = 2**exponent - 1 - log2(limit) + log2(sig)
        printed = 2**exponent - 1 - log2(limit) - log2(sig)
        def recovered(b):
            return sig*2**(2**exponent - 1 - b)
        self.assertAlmostEqual(bias, 1)
        self.assertAlmostEqual(recovered(bias), limit)
        self.assertAlmostEqual(recovered(printed)/limit, sig**2)
        def decode(x):
            x = max(-limit, min(x, limit))
            if not x:
                return 0.
            spacing = 2**(max(1, floor(log2(abs(x))+bias))-mantissa-bias)
            return round(x/spacing)*spacing
        for x, y in ((0,0), (0.02,1/32), (4.1,4.125), (10,limit)):
            self.assertAlmostEqual(decode(x), y)
            self.assertAlmostEqual(decode(-x), -y)

    def test_189_output_error_and_bit_budget(self):
        x = (1, 1)
        errors = [(1, -1), (1, 1)]
        self.assertEqual([dot(e, e) for e in errors], [2, 2])
        self.assertEqual([dot(e, x)**2 for e in errors], [0, 4])
        # Two choices at 8 and 4 bits. Each integer is a number of weights.
        p = 100
        required = 8*p*(1-0.20*(32/8))
        first_feasible = next(i for i in range(p+1) if i*(8-4) >= required)
        self.assertEqual(first_feasible, 40)
        self.assertAlmostEqual((8*(p-first_feasible)+4*first_feasible)/p, 6.4)

    def test_190_catq_group_and_packing(self):
        weights = [1, 3]*64
        center = mean(weights)
        def codes(raw):
            scale = mean(abs(w if raw else w-center) for w in weights)+1e-6
            return [max(-1, min(1, round((w-center)/scale))) for w in weights]
        self.assertEqual(codes(False), [-1, 1]*64)
        self.assertEqual(codes(True), [0]*128)
        symbols = [-1, 0, 1, 0]
        byte = sum((v+1) << (2*i) for i,v in enumerate(symbols))
        self.assertEqual(byte, 100)
        self.assertEqual([((byte >> (2*i)) & 3)-1 for i in range(4)], symbols)
        block = struct.pack('<e', 1.0001)+bytes([byte]*32)
        self.assertEqual(len(block)*8/128, 2.125)
        self.assertEqual(struct.unpack('<e', block[:2]), (1.0,))

    def test_191_divisor_and_spacing(self):
        width = 0.25
        def decode(modifier):
            code = round(0.6/(width*modifier))
            return width*max(-8, min(7, code))
        self.assertEqual([decode(v) for v in (1, 0.5, 0.25)], [0.5, 1.25, 1.75])
        self.assertEqual(divmod(5000, 512//2), (19, 136))

    def test_192_finite_cayley_step(self):
        # The first column of the exact Cayley transform for a 2D rotation
        # generator with unit off-diagonal entries and step one is (3/5, 4/5).
        x, y = 1, 1
        for _ in range(5):
            x, y = 1-y/2, (1+x)/2
        self.assertEqual((x, y), (19/32, 13/16))
        self.assertNotAlmostEqual(x*x+y*y, 1)
        self.assertAlmostEqual((3/5)**2+(4/5)**2, 1)
        self.assertLess((x-3/5)**2+(y-4/5)**2, 0.001)

    def test_207_nestedfp_every_eligible_half(self):
        # Work with raw storage bits, including both encodings of zero.
        def half_bits(x):
            return int.from_bytes(struct.pack("<e", x), "little")
        limit = half_bits(1.8192)
        self.assertEqual(limit, 0x3f47)
        accepted = extra = capped = 0
        packed = []
        for magnitude in range(limit+1):
            for sign in (0, 0x8000):
                raw = magnitude | sign
                top, tail = magnitude >> 7, magnitude & 127
                increment = tail > 64 or (tail == 64 and top % 2)
                cap = top == 126 and increment
                upper = (sign >> 8) | (top + (increment and not cap))
                lower = raw & 255
                self.assertLessEqual(upper & 127, 126)
                # Scalar merge recovers the actual increment by parity.
                correction = (upper & 1) ^ (lower >> 7)
                hi = (upper & 128) | (((upper - correction) >> 1) & 63)
                self.assertEqual((hi << 8) | lower, raw)
                # Grouped merge subtracts only the original overlap bit.
                packed.append((upper, lower, raw >> 8))
                if len(packed) == 4:
                    u, l, expected = (int.from_bytes(bytes(col), 'little') for col in zip(*packed))
                    sub = (l & 0x80808080) >> 7
                    self.assertEqual((((u-sub) >> 1) & 0x3f3f3f3f) | (u & 0x80808080), expected)
                    packed.clear()
                accepted += 1
                extra += magnitude > half_bits(1.75)
                capped += cap
        self.assertFalse(packed)
        self.assertEqual((accepted, extra, capped), (32400, 142, 14))

    def test_211_nested_scale_bytes(self):
        n = 64*256
        codes, direct, nested = n//2, n//64*4, n//64+4
        self.assertEqual((codes, direct, nested), (8192, 1024, 260))
        self.assertEqual(8*(codes+nested)/n, 4.126953125)
        self.assertEqual(direct-nested, 764)

    def test_216_ridge_strength_and_normalization(self):
        def solution(alpha, h):
            lam = alpha*sum(h)
            return dot(h, (1,3))/(sum(h)+lam)
        self.assertEqual(solution(1, (1,1)), 1)
        self.assertAlmostEqual(solution(0.01, (1,1)), 4/2.02)
        self.assertEqual(solution(1, (7,7)), 1)
        self.assertNotEqual(solution(1, (7,14)), 1)

    def test_218_count_storage_and_coefficient_error(self):
        n, width, k = 32, 16, 3
        paper = n*(8+8*k)+16
        logical = paper+n*int.bit_length(16)
        self.assertEqual((paper, logical), (1040, 1200))
        self.assertEqual(logical/(width*n), 2.34375)
        coeff = [127.0, 0.49]
        scale = max(coeff)/127
        self.assertEqual([scale*round(c/scale) for c in coeff], [127., 0.])

    def test_224_outlier_order_and_compensation(self):
        def first(w):
            err = [(a-max(-8, min(7, round(a))))**2 for a in w]
            j = err.index(min(err))
            return err.index(max(err)) if max(err) > 0.25 and w[j] != 0 else j
        self.assertEqual(first((0.1, 8)), 1)
        self.assertEqual(first((0., 8)), 0)
        self.assertEqual(first((0.1, 7.5)), 0)
        w = (0.2, 0.55)
        self.assertEqual([round(v) for v in w], [0, 1])
        self.assertEqual(round(w[1]-0.5*(w[0]-round(w[0]))), 0)

    def test_237_sage_main_and_auxiliary_words(self):
        # The low byte contains eight signs. Check every direction/radius
        # combination under both extreme sign patterns for each bit split.
        for width in (6, 7, 8):
            low = 8 - width
            for pair in range(1 << 10):
                direction, radius = pair % (1 << width), pair >> width
                extra = radius >> low
                self.assertLess(extra, 4)
                for signs in (0, 255):
                    word = signs | (direction << 8) | ((radius % (1 << low)) << (8 + width))
                    self.assertLess(word, 65536)
                    recovered = (word >> (8 + width)) | (extra << low)
                    self.assertEqual((word & 255, (word >> 8) % (1 << width), recovered),
                                     (signs, direction, radius))

    def test_239_ade_zero_corrections(self):
        a, b, mu, nu = [3, 11, 4, 0], [9, 1, 12, 15], 4, 7
        direct = dot([x-mu for x in a], [y-nu for y in b])
        folded = dot(a, b) - mu*sum(b) - nu*sum(a) + len(a)*mu*nu
        self.assertEqual(direct, folded)
        self.assertEqual((4096**2 * 128) // ((4*128 + 16 + 4)*8192), 492)

    def test_258_kivi_two_temporal_partitions(self):
        for n in range(1, 160):
            dense_k, dense_v = n % 32, min(n, 32)
            # First score the new token with the old prefixes.
            reads = (n-dense_k, dense_k+1, n-dense_v, dense_v+1)
            if n == 63:
                self.assertEqual(reads, (32, 32, 31, 33))
            moved_k = 32 if reads[1] == 32 else 0
            moved_v = int(reads[3] > 32)
            self.assertEqual(reads[0]+moved_k, (n+1)//32*32)
            self.assertEqual(reads[2]+moved_v, max(0, n+1-32))

    def test_259_polar_lookup_all_bytes(self):
        qx, qy = 0.75, -0.2
        angles = [0.3 + (i+0.5)*0.25 for i in range(16)]
        radii = [1.1 + (i+0.5)*0.05 for i in range(16)]
        table = [qx*cos(a) + qy*sin(a) for a in angles]
        for code in range(256):
            r, a = radii[code >> 4], angles[code & 15]
            direct = dot((qx, qy), (r*cos(a), r*sin(a)))
            self.assertAlmostEqual(table[code & 15]*r, direct)

    def test_262_kvzip_strict_cutoff(self):
        def retain(scores, ratio):
            if ratio >= 1:
                return len(scores)
            i = max(0, int(len(scores)*ratio)-1)
            cutoff = sorted(scores, reverse=True)[i]
            return sum(s > cutoff for s in scores)
        self.assertEqual(retain(range(10), 0.3), 2)
        self.assertEqual(retain([9, 8, 8, 8, 0], 0.6), 1)
        self.assertEqual(retain([1]*10, 0.99), 0)
        self.assertEqual(retain([1]*10, 1), 10)

    def test_268_rabitq_crossing_entry(self):
        # Distinct scores, so the minimum covering prefix is unambiguous.
        probs = (0.5, 0.3, 0.2)
        target = 0.65
        totals = list(accumulate(probs))
        kept = [x for i, x in enumerate(probs) if i == 0 or totals[i] <= target]
        self.assertEqual(sum(kept), 0.5)
        self.assertEqual(totals[bisect_left(totals, target)], 0.8)

    def test_272_mustafar_support_and_padding(self):
        def counts(values, rate):
            threshold = sorted(map(abs, values))[max(1, int(rate*len(values)))-1]
            return sum(v != 0 and abs(v) >= threshold for v in values)
        self.assertEqual(counts(range(1, 129), 0.7), 40)
        self.assertEqual(counts(range(1, 129), 0.5), 65)
        self.assertEqual(counts([1]*128, 0.5), 128)
        for size in range(65):
            pairs = ((size+7) & ~7) >> 1
            self.assertEqual(pairs*2, 8*ceil(size/8))

    def test_293_pmkvq_integer_shrink(self):
        cases = 0
        for b in (2, 4, 8):
            a = 1 << b
            for x in range(a * a):
                code = ((x + a // 2) * (a * a - a + 1) >> (3 * b)) & (a - 1)
                self.assertEqual(code, (x + a // 2) // (a + 1))
                cases += 1
        self.assertEqual(cases, 65808)

    def test_320_lut_signed_sums_and_weight_offset(self):
        # Independent exact arithmetic, without GPU rounding or atomic scheduling.
        x = [i - 12 for i in range(32)]
        tables = []
        for j in range(0, len(x), 8):
            block = x[j:j+8]
            row = [-sum(block)]
            for value in block:
                row += [v + 2 * value for v in row]
            for byte in range(256):
                direct = sum((1 if byte & (1 << i) else -1) * v for i, v in enumerate(block))
                self.assertEqual(row[byte], direct)
            tables.append(row)
        planes = [(0xFF800205, 2), (0x708193BD, -3), (0x456789AB, 1)]
        offset = -4
        via_table = offset * sum(row[255] for row in tables)
        for word, scale in planes:
            via_table += scale * sum(row[(word >> (8 * j)) & 255] for j, row in enumerate(tables))
        dense = [offset + sum(scale * (1 if word & (1 << i) else -1) for word, scale in planes)
                 for i in range(32)]
        self.assertEqual(via_table, sum(val * weight for val, weight in zip(x, dense)))

    def test_325_pmpd_next_precision_log(self):
        for threshold, expected in [(0, [4, 3, 3, 3]), (2, [4, 4, 3, 3])]:
            calls, log, current = [], [], 4
            while True:
                calls.append(current)
                if len(calls) > 3:
                    break
                current = 4 if len(calls) < threshold else 3
                log.append(current)
            self.assertEqual(calls, expected)
            self.assertEqual(log, expected[1:])

    def test_349_acbench_permuted_energy(self):
        import math
        logits = [0., 1., -1., 3.]
        permuted = list(reversed(logits))
        for temperature in (0.5, 1., 2.):
            def energy(z):
                return -temperature * math.log(math.fsum(math.exp(x / temperature) for x in z))
            self.assertEqual(energy(logits), energy(permuted))
        self.assertNotEqual(logits.index(max(logits)), permuted.index(max(permuted)))

    def test_020_scalar_rules_in_manuscript(self):
        # Manuscript-only discrepancy, independent of any release.
        w, x = 16, 1
        matrix_rule = (w/x)**0.25
        printed_scalar = sqrt(x/w)
        self.assertEqual((matrix_rule, printed_scalar), (2, 0.25))
        self.assertEqual((x*matrix_rule**2, w/matrix_rule**2), (4, 4))
        self.assertEqual((x*printed_scalar**2, w/printed_scalar**2), (1/16, 256))


if __name__ == '__main__':
    unittest.main(verbosity=2)
