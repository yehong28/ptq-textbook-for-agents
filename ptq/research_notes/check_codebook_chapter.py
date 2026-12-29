"""Numerical companion to Chapters 13–14. Python 3.10+, standard library.

Run with python -B ptq/research_notes/check_codebook_chapter.py
No model files, network requests, temporary files or external project imports.
"""
from fractions import Fraction as F
from itertools import product
from math import log2
from pathlib import Path
import struct
import sys
import unittest

# Import the local byte calculator. The algebra below counts the bytes independently.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_opportunities" / "storage"))
from account import matrix


def encode_plane(trits):
    if len(trits) % 4 or any(x not in (-1, 0, 1) for x in trits):
        raise ValueError("Expected four trits per byte")
    return bytes(sum((x + 1) << (2 * j) for j, x in enumerate(trits[i:i + 4]))
                 for i in range(0, len(trits), 4))


def decode_plane(payload):
    codes = [(byte >> shift) & 3 for byte in payload for shift in (0, 2, 4, 6)]
    if 3 in codes:
        raise ValueError("Reserved trit code")
    return [code - 1 for code in codes]


def decode_group(payload):
    if len(payload) != 8:
        raise ValueError("Expected the eight-byte teaching layout")
    first, second = decode_plane(payload[:2]), decode_plane(payload[2:4])
    a, b = struct.unpack("<ee", payload[4:])
    return [a * t + b * u for t, u in zip(first, second)]


def gram_loss(e, rho):
    a, b = e
    return a * a + b * b + 2 * rho * a * b


def fit(row, weights):
    """Optimal nonnegative scale for a symmetric two-entry scalar book."""
    return sum(d * abs(x) for x, d in zip(row, weights)) / sum(weights)


def frozen_loss(row, scale, pivots):
    return sum(d * (abs(x) - scale) ** 2 for x, d in zip(row, pivots))


def sweep(row, scale, rho):
    def nearest(x):
        return scale if x >= 0 else -scale

    x, y = row
    q1 = nearest(x)
    live = y + rho * (x - q1)
    q2 = nearest(live)
    return (x, live), (q1, q2), gram_loss((x - q1, y - q2), rho)


class CodebookChecks(unittest.TestCase):
    def test_01_bit_exact(self):
        t = [-1, 0, 1, 1, 0, -1, 1, 0]
        u = [1, 0, -1, 1, 0, -1, 1, -1]
        data = encode_plane(t) + encode_plane(u) + struct.pack("<ee", 1, 0.25)
        self.assertEqual(data, bytes.fromhex("a4 61 86 21 00 3c 00 34"))
        decoded = decode_group(data)
        self.assertEqual(decoded, [-0.75, 0, 0.75, 1.25, 0, -1.25, 1.25, -0.25])
        self.assertEqual(sum(decoded), 1.0)
        with self.assertRaises(ValueError):
            decode_group(b"\xff" + data[1:])
        for x in product((-1, 0, 1), repeat=4):
            self.assertEqual(decode_plane(encode_plane(x)), list(x))
        self.assertEqual(len({a + b for a, b in product((-1, 0, 1), repeat=2)}), 5)
        print("Group bytes", data.hex(" "), "decoded", decoded)

    def test_02_diagonal_vs_full(self):
        x = F(2, 5)
        errors = [(x - a, x - b) for a, b in product((0, 1), repeat=2)]
        diagonal = [gram_loss(e, 0) for e in errors]
        full = [gram_loss(e, 1) for e in errors]
        self.assertEqual(diagonal, [F(i, 25) for i in (8, 13, 13, 18)])
        self.assertEqual(full, [F(i, 25) for i in (16, 1, 1, 36)])
        # A ridge on the original weight error moves the crossover to lambda=3.
        self.assertEqual(full[0] + 3 * diagonal[0], full[1] + 3 * diagonal[1])
        print("Rank-one output errors", list(map(float, full)))

    def test_03_weighted_book(self):
        y, d = [1, 3], [3, 1]
        c = fit(y, d)
        self.assertEqual(c, 1.5)
        self.assertEqual(frozen_loss(y, c, d), 3)
        self.assertEqual(frozen_loss(y, 2, d), 4)
        # Same normalized samples, unequal group scales. Original-unit
        # objective sum d_i * scale_i^2 * (y_i - c)^2.
        scaled = [F(3), F(4)]
        self.assertEqual(fit(y, scaled), F(15, 7))
        # Two candidate books, one selector shared by both weights.
        books = [(0, 1), (0, 3)]
        def score(book, importance):
            return sum(g * min((x - z) ** 2 for z in book) for x, g in zip(y, importance))
        self.assertEqual([score(b, d) for b in books], [4, 3])
        self.assertEqual([score(b, (5, 1)) for b in books], [4, 5])
        print("Centroids in normalized and original-unit objectives", c, fit(y, scaled))

    def test_04_rank_of_scales(self):
        # Base-2 logarithms. Each product is exact.
        det = lambda t: t[0][0] * t[1][1] - t[0][1] * t[1][0]
        logs = [[x * y for y in (1, 2)] for x in (0, 1)]
        scales = [[2 ** z for z in row] for row in logs]
        self.assertEqual(det(logs), 0)
        self.assertEqual(det(scales), 2)
        print("Rank-one log-scales, actual scale determinant", det(scales))

    def test_05_compensated_refit(self):
        rho = F(1, 2)
        pivots = (1 - rho ** 2, F(1))
        for pair, expected, take_second in [
                (("0.90", "-0.41"), (".62", "-.27", ".54", "-.23", ".1813", ".1701", ".1933"), False),
                (("1.11", "-0.20"), (".59", ".06", ".51", ".10", ".4837", ".4725", ".4381"), True)]:
            row = tuple(map(F, pair))
            first = fit(row, pivots)
            live, _, loss1 = sweep(row, first, rho)
            second = fit(live, pivots)
            frozen = frozen_loss(live, second, pivots)
            fresh, _, loss2 = sweep(row, second, rho)
            self.assertEqual(loss1, frozen_loss(live, first, pivots))
            self.assertEqual(loss2, frozen_loss(fresh, second, pivots))
            values = (first, live[1], second, fresh[1], loss1, frozen, loss2)
            self.assertEqual(values, tuple(map(F, expected)))
            self.assertLess(frozen, loss1)
            self.assertEqual(loss2 < loss1, take_second)
            print("Row", pair, "initial, frozen and replayed loss", tuple(map(float, values[-3:])))

    def test_06_matched_storage(self):
        rows, cols = 1024, 4096
        n = rows * cols
        groups = n // 128
        layouts = {
            "affine": matrix(rows, cols, 4, group=128, scale_bits=16, zero_bits=16),
            "two planes": matrix(rows, cols, log2(9), slot_bits=4, group=128, scale_bits=32),
            "vector": matrix(rows, cols, 8, vector=2, books=128, entries=256),
        }
        estimates = [n // 2 + groups * 4, 2 * (n // 4) + groups * 4,
                     n // 2 + 128 * 256 * 2 * 2]
        for bill, estimate in zip(layouts.values(), estimates):
            self.assertEqual(estimate, 2228224)
            self.assertEqual(bill.total_bytes, estimate)
            self.assertEqual(bill.report()["stored_bps"], 4.25)
        for s, target in [(128, 2162752), (16, 2195520)]:
            selectors = 0 if s == 128 else n // (8 * s)
            bill = matrix(rows, cols, 4, group=128, scale_bits=16, books=2,
                          entries=16, extra_bytes=selectors)
            self.assertEqual(n // 2 + groups * 2 + 64 + selectors, target)
            self.assertEqual(bill.total_bytes, target)
        print("Matched rates", {k: v.total_bytes for k, v in layouts.items()})

    def test_07_budget(self):
        # Each choice is (cost in KiB, held-out loss reduction).
        options = ((32, 7), (16, 4), (16, 4))
        feasible = {}
        for mask in product((0, 1), repeat=3):
            cost, value = [sum(m * item[i] for m, item in zip(mask, options)) for i in (0, 1)]
            if cost <= 32:
                feasible[mask] = value
        self.assertEqual(max(feasible, key=feasible.get), (0, 1, 1))
        self.assertEqual(max(feasible.values()), 8)
        print("Best budgeted choice", max(feasible, key=feasible.get))


if __name__ == "__main__":
    unittest.main()
