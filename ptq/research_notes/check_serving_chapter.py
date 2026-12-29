"""Offline calculations for Chapters 21–22. Run with python -B, no GPU required."""
import math
from pathlib import Path
import sys
import unittest

PTQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PTQ / "research_opportunities/storage"))
from account import cache, matrix

MIB = 2**20
K = N = 4096
BW, PEAK = 1.5e12, 3.0e14
W4 = (4 + 16 / 128) / 8


def roof(m, weight_bytes, k=K, n=N, xbytes=2, ybytes=2, peak=PEAK, bw=BW):
    """Optimistic one-read traffic. Return (intensity, memory µs, compute µs)."""
    size = k*n*weight_bytes + m*(k*xbytes + n*ybytes)
    ops = 2*m*k*n
    return ops/size, 1e6*size/bw, 1e6*ops/peak


def ridge(weight_bytes, k=K, n=N, xbytes=2, ybytes=2, rho=PEAK/BW):
    denom = 2*k*n - rho*(k*xbytes + n*ybytes)
    return rho*weight_bytes*k*n/denom if denom > 0 else math.inf


def cache_mib(length, window=128):
    protected = min(length, window)
    return 2*32*8*128*((length-protected)*3 + protected*16)/8/MIB


def lut_dot(x, q, width):
    """Unsigned bit-plane illustration, one lookup table for this input."""
    if len(q) != len(x) or any(w < 0 or w >= 2**width for w in q):
        raise ValueError("invalid codes")
    table = [sum(v for i,v in enumerate(x) if mask >> i & 1) for mask in range(2**len(x))]
    return sum((1 << j)*table[sum(((w >> j) & 1) << i for i,w in enumerate(q))]
               for j in range(width))


class ServingChecks(unittest.TestCase):
    def test_weight_bytes(self):
        b = matrix(K, N, 4, group=128, scale_bits=16)
        self.assertEqual(b.total_bytes, int(8.25*MIB))
        self.assertEqual(b.total_bytes, K*N*W4)
        self.assertEqual(matrix(K, N, 16).total_bytes, 32*MIB)
        self.assertEqual(matrix(1024, 4096, 4, group=128, scale_bits=8,
                                row_scale_bits=16, zero_bits=4).total_bytes, 2148352)

    def test_roofline(self):
        for width in (2, W4):
            m = ridge(width)
            self.assertAlmostEqual(roof(m, width)[0], 200)
            self.assertLess(roof(math.floor(m), width)[0], 200)
            self.assertGreater(roof(math.ceil(m), width)[0], 200)
        self.assertEqual(ridge(W4, k=128, n=128), math.inf)
        self.assertGreater(max(roof(1, W4+4)[1:]), max(roof(1, 2)[1:]))
        self.assertEqual(max(roof(256, 2)[1:]), max(roof(256, W4)[1:]))

    def test_projection_table(self):
        chapter = (PTQ / "textbook/ch21-22-serving-and-kernels.md").read_text(encoding="utf-8")
        for m in (1, 16, 64, 128, 256, 1024):
            fp, w4 = (max(roof(m,w)[1:]) for w in (2, W4))
            row = f"| {m:,} | {fp:.3f} | {w4:.3f} | {fp/w4:.3f}× | {roof(m,W4)[0]:,.3f} |"
            self.assertTrue(row in chapter, row)

    def test_group_zero_point(self):
        x, q = (1, -2, 3, -4), (15, 0, 2, 3)
        s, z = (.25, .5), (4, 2)
        direct = sum(x[i]*(q[i]-z[i//2])*s[i//2] for i in range(4))
        grouped = 0
        for group in (0, 1):
            indices = range(2*group, 2*group+2)
            grouped += s[group]*(sum(x[i]*q[i] for i in indices)
                                 - z[group]*sum(x[i] for i in indices))
        self.assertEqual(direct, grouped)
        self.assertAlmostEqual(.01*(16+16), .32)

    def test_lookup(self):
        from itertools import product
        x = (2, -1, 3)
        for q in product(range(4), repeat=3):
            self.assertEqual(lut_dot(x, q, 2), sum(v*w for v,w in zip(x,q)))
        self.assertEqual(lut_dot(x, (3, 0, 2), 2), 12)

    def test_rotation(self):
        q, k = (3, 4), (2, -1)
        def rot(x):
            a,b = x
            return ((a+b)/math.sqrt(2), (a-b)/math.sqrt(2))
        self.assertAlmostEqual(sum(a*b for a,b in zip(rot(q),rot(k))), 2)

    def test_cache(self):
        for length in (1, 127, 128, 129, 8192):
            b = cache(length, 128, 2, heads=8, layers=32, window=128, group=32,
                      scale_bits=16, zero_bits=16)
            self.assertEqual(b.total_bytes, cache_mib(length)*MIB)
        self.assertEqual(cache_mib(8192), 205)
        self.assertEqual(cache_mib(8192, window=8192), 1024)
        weight_mib = int(8*2**30*W4/MIB)
        self.assertEqual(weight_mib, 4224)
        self.assertEqual(math.ceil(weight_mib/205), 21)
        self.assertEqual([(21*1024-w)//c for w,c in
                          ((16384,1024),(4224,1024),(4224,205))], [5, 16, 84])

    def test_runtime(self):
        self.assertAlmostEqual(145.71/59.64, 2.44316, places=4)
        self.assertAlmostEqual(23.33/16.88, 1.3821, places=3)
        self.assertAlmostEqual(90.90+255*2.940, 840.48, delta=0.13)
        self.assertAlmostEqual(91.58+255*3.048, 868.82, places=5)
        self.assertAlmostEqual(91.58+255*3.048, 868.76, delta=0.13)
        self.assertAlmostEqual(100.82+255*3.061, 881.35, delta=0.13)
        self.assertAlmostEqual((47-18)*60/(1/80-1/100), 696000)

    def test_weighted_latency(self):
        gaps, tpot = (1, 100), (100, 10)
        duration = sum(n*t for n,t in zip(gaps,tpot))
        self.assertEqual(duration/2, 550)
        self.assertEqual(sum(gaps)*sum(tpot)/4, 2777.5)
        self.assertAlmostEqual(duration / sum(gaps), 10.89, places=2)

    def test_dualquant(self):
        for values, reported in [
            ((121.49, 0, 9.26, .93, 14.03), 145.71),
            ((32.98, 3.09, 9.26, .94, 13.37), 59.64),
            ((16.32, 0, 1.10, 1.73, 4.18), 23.33),
            ((9.18, .72, 1.10, 1.74, 4.14), 16.88),
            ((3.49, .22, 2.10, .11), 5.92),
        ]:
            self.assertAlmostEqual(sum(values), reported)
        self.assertAlmostEqual(1/(.2+.8/4+.05), 2.22, places=2)
        self.assertAlmostEqual(59.64/(59.64-32.98), 2.24, places=2)

    def test_expert_traffic(self):
        for tokens, expected in ((8, 5.25), (32, 7.89)):
            self.assertAlmostEqual(8*(1-(7/8)**tokens), expected, places=2)
        self.assertAlmostEqual(110/73.6, 1.495, places=3)

    def test_energy(self):
        self.assertAlmostEqual(10.4 / 15.62, 0.66, delta=0.01)
        self.assertAlmostEqual(30.8 / 20.03, 1.54, delta=0.01)
        self.assertLess(15.62, 20.03)
        self.assertLess(10.4 / 15.62, 30.8 / 20.03)

    def test_float_scale_and_traffic(self):
        self.assertEqual((16*4+8)/16, 4.5)
        self.assertEqual(448*6/4, 672)
        self.assertEqual(256*6/4, 384)
        self.assertEqual(2+1+1, 4)  # FP16 read, INT8 write, later INT8 read

    def test_exercises(self):
        self.assertTrue(math.isfinite(ridge(W4, k=128, n=128, xbytes=.5, ybytes=.5)))
        kv = sum(cache(8192, 128, 2, heads=8, layers=32, streams=1, window=w,
                       group=32, scale_bits=16, zero_bits=16).total_bytes for w in (128,32))
        self.assertEqual(kv/MIB, 200.125)
        self.assertEqual((21*1024-4224)//(kv/MIB), 86)
        self.assertAlmostEqual(1500/110, 13.64, places=2)
        self.assertAlmostEqual(2*1500/138, 21.74, places=2)


if __name__ == "__main__":
    print("Ridge M", ridge(2), ridge(W4))
    print("M   FP16 us   W4A16 us   ratio   W4 intensity")
    for m in (1, 16, 64, 128, 256, 1024):
        a,b = (max(roof(m,w)[1:]) for w in (2, W4))
        print(f"{m:4} {a:9.3f} {b:10.3f} {a/b:7.3f} {roof(m,W4)[0]:12.3f}")
    unittest.main()
