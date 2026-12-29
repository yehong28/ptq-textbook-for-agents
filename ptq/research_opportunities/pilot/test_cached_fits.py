"""Checks for cached_fits.py. The tiny fixtures need NumPy and no model."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cached_fits as cf
from cached_fits import np


class CachedFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(6356)
        cls.w = rng.standard_normal((4, 128))
        cls.a, cls.b = rng.standard_normal((2, 64, 128))
        cls.va, cls.vb = rng.standard_normal((2, 97, 128))
        cls.test = [x.T @ x / len(x) for x in (cls.va, cls.vb)]

    def test_direct_window_weights(self):
        # Directly sum one outer product per token using its window's length.
        parts = cf.split_pools(self.a, self.b, 128, 4)
        for arm, short in {"A short": [0,1], "balanced": [0,2], "B short": [2,3]}.items():
            for name, power in (("token",0), ("sqrt",.5), ("document",1)):
                windows = []
                for part, data in enumerate(np.split(np.concatenate((self.a, self.b)), 4)):
                    length = 4 if part in short else 16
                    windows.extend(np.split(data, len(data)//length))
                direct = sum(x.T @ x / len(x)**power for x in windows)
                direct /= sum(len(x)**(1-power) for x in windows)
                c = cf.coefficients(arm, name)
                np.testing.assert_allclose(sum(x*y for x,y in zip(parts,c)), direct, atol=1e-13)

    def test_output_energy(self):
        q = self.w.round(1)
        direct = np.sum((self.va @ self.w.T - self.va @ q.T)**2) / np.sum((self.va @ self.w.T)**2)
        self.assertAlmostEqual(cf.loss(self.w, q, self.test[0]), direct, places=14)

    def test_swapping_domains(self):
        forward = list(cf.replay(self.w, self.test, self.a, self.b, 4, .25))
        reverse = list(cf.replay(self.w, self.test[::-1], self.b, self.a, 4, .75))
        self.assertEqual(len(forward), 9)
        self.assertEqual(len({r["codes_sha256"] for r in forward if r["weighting"]=="token"}), 1)
        for row, other in zip(forward, reverse[6:] + reverse[3:6] + reverse[:3]):
            self.assertEqual(row["codes_sha256"], other["codes_sha256"])
            self.assertAlmostEqual(row["A_loss"], other["B_loss"])
            self.assertAlmostEqual(row["deployment_loss"], other["deployment_loss"])

    def test_malformed(self):
        for bad in (np.zeros_like(self.a), self.a * np.nan, self.a.astype("i4"),
                    self.a[:-1], self.a[:, :-3], self.a[:, 0]):
            with self.assertRaises(ValueError):
                list(cf.replay(self.w, self.test, bad, self.b, 4, .25))
        with self.assertRaises(ValueError):
            list(cf.replay(self.w[:, :-1], self.test, self.a, self.b, 4, .25))
        with self.assertRaises(ValueError):
            list(cf.replay(self.w, self.test, self.a, self.b, 4, 1.25))

    def test_real_files_and_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            folder = base / "cache" / "layer"
            draw = folder / "draw"
            draw.mkdir(parents=True)
            for key, array in {"weight":self.w, "heldout_a":self.va, "heldout_b":self.vb,
                               "draw/cal_a":self.a, "draw/cal_b":self.b}.items():
                np.save(folder / (key+".npy"), array)
            out = base / "test.csv"
            cmd = [sys.executable, "-B", cf.__file__, "--cache", str(folder.parent),
                   "--short", "4", "--deployment-a", "0.25", "--out", str(out)]
            subprocess.run(cmd, check=True, capture_output=True)
            with out.open(newline="", encoding="utf8") as handle:
                actual = list(csv.DictReader(handle))
            expected = list(cf.replay(self.w, self.test, self.a, self.b, 4, .25))
            self.assertEqual(len(actual), 9)
            for a,b in zip(actual, expected):
                self.assertEqual(a["source"], "cache")
                for k,v in b.items():
                    self.assertEqual(a[k], str(v))
            previous = out.read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
