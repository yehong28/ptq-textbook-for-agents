"""Run with python -B -m unittest discover -s ptq/research_opportunities/storage."""
import csv
import json
from math import log2
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from account import cache, combine, matrix
from examples import HERE, fixtures
from round_trip import verify, write_file


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = dict(fixtures())

    def test_actual_packed_rows(self):
        # Independent construction of byte strings for 168 small layouts.
        for bits in (0, 1, 2, 3, 4, 7, 8):
            for width in (1, 3, 7, 8, 17, 61):
                for alignment in (1, 2, 4, 16):
                    row = "1" * (width * bits)
                    while len(row) % (8 * alignment):
                        row += "0"
                    packed = bytes(int(row[i:i + 8], 2) for i in range(0, len(row), 8))
                    bill = matrix(5, width, bits, align_bytes=alignment)
                    self.assertEqual(bill.total_bytes, len(packed * 5))
                    self.assertEqual(bill.logical_bits, 5 * width * bits)

    def test_partial_vectors_and_groups(self):
        # 5 scalars => two live triples. lcm(3,4) makes four stored triples.
        bill = matrix(2, 5, 3, vector=3, pad_to=4, group=5, scale_bits=4,
                      zero_bits=1, row_scale_bits=3)
        self.assertEqual((bill.elements, bill.logical_bits, bill.codes_bits), (10, 10, 12))
        self.assertEqual((bill.scales_bits, bill.zeros_bits), (30, 6))
        self.assertEqual(bill.total_bytes, 2 * 2 + 3 + 1 + 1)
        self.assertEqual(bill.padding_bits, 24)

    def test_packed_wider_than_logical(self):
        bill = matrix(1, 16, 3, slot_bits=8)
        self.assertEqual((bill.logical_bits, bill.total_bytes, bill.padding_bits), (48, 16, 0))

    def test_ternary_planes(self):
        b = self.fixtures["PTQTP g128"]
        self.assertEqual(b.report()["logical_bps"], log2(9))
        self.assertEqual(b.total_bytes, 1024 * (4096 // 2 + 32 * 4))
        self.assertEqual(b.report()["stored_bps"], 4.25)
        self.assertEqual(self.fixtures["PTQTP per row"].total_bytes, 2 * 2**20 + 4096)

    def test_serialized_planes(self):
        with TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder) / "planes.bin"
            write_file(path)
            actual = verify(path)
            self.assertEqual(actual, 2_228_224)
            self.assertEqual(actual, self.fixtures["PTQTP g128"].total_bytes)
            with path.open("rb") as src:
                first = src.read(68)
            self.assertEqual((first[0], first[32]), (0x24, 0x40))
            self.assertEqual(first[64:], bytes.fromhex("00 14 01 3c"))

    def test_reject_corrupt_planes_and_metadata(self):
        with TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder) / "one_group.bin"
            write_file(path, groups=1)
            original = path.read_bytes()
            for offset in (0, 32, 64, 66):
                changed = bytearray(original)
                changed[offset] ^= 1
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    verify(path, groups=1)
            for changed in (original[:-1], original + b"x"):
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    verify(path, groups=1)

    def test_baq_estimates(self):
        b = self.fixtures["BAQ bar estimates"]
        self.assertEqual((b.elements, b.codes_bits, b.padding_bits), (283254700, 570143700, 4))

    def test_qserve_metadata(self):
        a, b = (self.fixtures[f"QServe zeros {z}b"] for z in (4, 8))
        self.assertEqual(a.scales_bits, 1024 * (16 + 32 * 8))
        self.assertEqual(a.zeros_bits, 1024 * 32 * 4)
        self.assertEqual(b.total_bytes - a.total_bytes, 16384)

    def test_sparse_sidecar(self):
        b = self.fixtures["Sparse example"]
        self.assertEqual((b.codes_bits + b.padding_bits) // 8, 3 * 128)
        self.assertEqual(b.total_bytes, 3 * 128 + 12 + 3 + 5 * (2 + 2) + 8)

    def test_turboquant_widths(self):
        a, b = (self.fixtures[f"TurboQuant norm {n}b"] for n in (0, 16))
        self.assertEqual((a.total_bytes, b.total_bytes), (36, 40))
        self.assertEqual((a.elements, b.elements), (128, 128))

    def test_antkv_codebooks(self):
        a = self.fixtures["AnTKV 1% payload"]
        b = self.fixtures["AnTKV 1% with books"]
        self.assertEqual(a.report()["stored_bps"], 1.15)
        self.assertEqual(b.total_bytes - a.total_bytes, 2**20 + 64 * 2)

    def test_window_overlap_and_duplication(self):
        b = self.fixtures["AnTKV 8K window"]
        self.assertEqual(b.protected_bits, 96 * 8 * 128 * 2 * 16)
        delta = b.total_bytes - self.fixtures["AnTKV 8K overlap 16"].total_bytes
        self.assertEqual(delta * 8, 16 * 8 * 128 * 2 * (16 - 1))
        dup = self.fixtures["AnTKV 8K retain codes"]
        self.assertEqual(dup.total_bytes - b.total_bytes, 96 * 8 * 128 * 2 // 8)
        self.assertEqual((b.logical_bits, b.elements), (dup.logical_bits, dup.elements))

    def test_all_protected_and_empty_books(self):
        b = cache(3, 7, 2, window=10, group=4, scale_bits=16, books=1, entries=4)
        self.assertEqual((b.codes_bits, b.scales_bits), (0, 0))
        self.assertEqual(b.total_bytes, 3 * 7 * 2 * 2 + 4 * 2)
        self.assertIsNone(matrix(0, 4, 2).report()["stored_bps"])

    def test_anchor_index_sharing(self):
        b = cache(5, 7, 2, anchors=2, anchor_bytes=2, batch=3, layers=4, heads=8)
        self.assertEqual(b.indices_bits, 3 * 4 * 2 * 2 * 8)
        self.assertEqual(b.elements, 5 * 7 * 3 * 4 * 8 * 2)

    def test_mixed_k_and_v(self):
        k = cache(16, 8, 2, streams=1, window=4)
        v = cache(16, 8, 4, streams=1, window=2)
        result = combine(k, v)
        self.assertEqual(result.total_bytes, 12 * 2 + 4 * 16 + 14 * 4 + 2 * 16)
        self.assertEqual(result.elements, 256)

    def test_bad_layouts(self):
        for spec in (dict(slot_bits=1), dict(scale_bits=-1), dict(entries=4),
                     dict(books=1, entries=5), dict(exceptions=17), dict(vector=0),
                     dict(group=0), dict(align_bytes=0), dict(pad_to=1.5)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                matrix(2, 8, 2, **spec)
        for bits in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                matrix(1, 1, bits)
        for spec in (dict(window=8, anchors=2), dict(overlap=1), dict(batch=0),
                     dict(anchors=9), dict(retain_codes=1)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                cache(8, 8, 2, **spec)

    def test_saved_ledger(self):
        with (HERE / "examples.csv").open(newline="", encoding="utf-8") as source:
            saved = list(csv.DictReader(source))
        self.assertEqual(len(saved), len(self.fixtures))
        for row, (case, bill) in zip(saved, self.fixtures.items()):
            self.assertEqual(row.pop("case"), case)
            for key, value in bill.report().items():
                if isinstance(value, int):
                    self.assertEqual(int(row[key]), value)
                else:
                    self.assertAlmostEqual(float(row[key]), value, places=6)

    def test_example_cli(self):
        raw = subprocess.check_output([sys.executable, "-B", str(HERE / "account.py"),
                                       str(HERE / "layout.json")])
        result = json.loads(raw)
        self.assertEqual(len(result["parts"]), 2)
        self.assertEqual(result["total"]["total_bytes"], 2148352 + 3514496)


if __name__ == "__main__":
    unittest.main()
