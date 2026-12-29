"""Run python check_examples.py in the folder with the 16 chapter programs.

Each check uses the original examples in the book. If you change a program's
inputs, you may need to change its expected answers here. To check just one
chapter, try python check_examples.py Examples.test_04_repair.

Fractions let us check ties exactly. For floating-point calculations we use
assertAlmostEqual, and for printed table entries we check the shown digits.
"""

from fractions import Fraction as F
from math import exp, log2
from statistics import fmean
import unittest

import one_byte
import levels
import sample
import repair
import target
import training
import outlier
import rotation
import dictionary
import allocation
import file
import cache
import speed
import calibration
import evaluation
import answer


class Examples(unittest.TestCase):
    def test_01_one_byte(self):
        """At seven copies of v, two output pairs share the minimum."""
        self.assertEqual(one_byte.decode(0x17), (-1, 0, 0, 2))
        self.assertEqual(one_byte.decode(0x07), (-1, -1, 0, 2))
        batch = [one_byte.u] * 3 + [one_byte.v] * 7
        losses = [one_byte.mean_loss(one_byte.decode(i), batch) for i in range(256)]
        self.assertEqual(min(losses), F("0.3025"))
        self.assertEqual(losses.count(min(losses)), 12 + 10)

    def test_02_levels(self):
        """The best fixed-code step gives all four weights a miss of 1/4."""
        weights, codes = (1, 1, 1, 4), (1, 1, 1, 3)
        step = levels.fit_step(weights, codes, 0)
        self.assertEqual(step, F(5, 4))
        row = levels.decode(codes, step, 0)
        self.assertEqual(levels.weight_error(weights, row), 4 * F(1, 4)**2)
        self.assertEqual(levels.decode((0, 1), F(1, 2), 2), (-1, F(-1, 2)))

    def test_03_sample(self):
        """A single extra input can reveal the difference between B and C."""
        batch = [sample.u] * 2 + [sample.v] * 8
        H = sample.second_moment(batch)
        self.assertEqual(H[1][2], F(2 - 8, 10))
        difference = (0, -1, 0, 1)
        self.assertEqual(sample.score(difference, H), 0)
        extended = sample.second_moment(batch + [sample.h])
        self.assertEqual(sample.score(difference, extended), F(2**2, 11))

    def test_04_repair(self):
        """The first decision changes which bit the second decision sees."""
        _, temporary, left = repair.repair(0)
        self.assertEqual(temporary[1], (9 * F("0.86") - F("0.02")) / 10)
        _, _, right = repair.repair(1)
        self.assertEqual((left, right), ((0, 1), (1, 0)))
        self.assertEqual(repair.loss(left) - repair.loss(right), F("0.008"))

    def test_05_target(self):
        """The best middle output can leave the final target out of reach."""
        middle = target.nearest(F("2.6"))
        self.assertEqual(middle * target.nearest(F(4, middle)), 3)
        self.assertEqual(target.best_pairs(1, 4), [(2, 2)])
        self.assertEqual(target.fit([1, 2], [2, 3]), 2)
        self.assertEqual(target.fit([2, 1], [2, 3]), 1)

    def test_06_training(self):
        """The seventh update crosses a boundary. The eighth lands on a tie."""
        trace = list(training.train(F("1.3"), F("2.6"), F(1, 4), 8))
        self.assertEqual(trace[1], (F("1.70"), 2))
        self.assertEqual(trace[7:], [(F("2.60"), 3), (F("2.50"), 2)])

    def test_07_outlier(self):
        """Both rows must live with the same input scaling."""
        _, _, outputs, cost = outlier.trial(2)
        self.assertEqual(outputs, [F("13.5"), 60])
        self.assertEqual(cost, F("1.5")**2 + 6**2)
        self.assertEqual(outlier.trial(3)[-1], 1)

    def test_08_rotation(self):
        """The turn preserves length but can raise the rounded output error."""
        turned = rotation.turn((9, 1), 1)
        self.assertEqual(turned, (F("6.6"), F("6.2")))
        self.assertEqual(sum(x*x for x in turned), 82)
        self.assertEqual(rotation.trial(1)[1], [F("13.2"), F("67.32")])
        self.assertGreater(rotation.trial(1)[2], rotation.trial(0)[2])

    def test_09_dictionary(self):
        """The best dictionary entry depends on the loss we use."""
        pair = (1, F("2.5"))
        book = [(1, 1), (3, 3)]
        self.assertEqual(dictionary.nearest(pair, book), (1, 1))
        self.assertEqual([dictionary.distance(pair, e, 4) for e in book], [9, 5])
        self.assertEqual(dictionary.file_size(8, 8), 2_097_152 + 128 * 1024)

    def test_10_allocation(self):
        """B and C both recover the same four positions."""
        cases = list(allocation.sample())
        self.assertEqual(allocation.run("", cases), 8)
        self.assertEqual(allocation.run("BC", cases), 8 + 7 + 6 - 4)
        self.assertEqual(allocation.run("AC", cases), 8 + 5 + 6)
        self.assertEqual(allocation.cost("AC"), 5)

    def test_11_file(self):
        """A sum alone cannot detect a reversal within each packed byte."""
        forward = file.read(file.data)
        backward = file.read(file.data, backwards=True)
        self.assertEqual(forward, [-0.75, 0, 0.75, 1.25, 0, -1.25, 1.25, -0.25])
        self.assertEqual(sum(forward), sum(backward))
        self.assertEqual(backward[0], 1.25)
        with self.assertRaises(ValueError):
            file.read(bytes([3]) + file.data[1:])  # Reserved ternary code

    def test_12_cache(self):
        """Keys flush in a group while the latest values stay in full precision."""
        self.assertEqual(cache.cache_bytes(31), (31 * 64, 31 * 64))
        self.assertEqual(cache.cache_bytes(32), (32 * 12, 32 * 64))
        self.assertEqual(cache.cache_bytes(33), (32 * 12 + 64, 32 * 64 + 12))
        before, after = cache.boundary(0.49)
        self.assertAlmostEqual(after, exp(1/3) / (30 + exp(1) + exp(1/3)))
        self.assertLess(after, before)

    def test_13_speed(self):
        """Arithmetic overtakes traffic between 70 and 71 packed rows."""
        move, compute = speed.times(1, speed.packed, speed.arithmetic)
        self.assertAlmostEqual(move, (2_228_224 + 10_240) / 1_000_000)
        self.assertAlmostEqual(compute, 8_388_608 / 200_000_000)
        crossing = speed.crossing(speed.packed, speed.arithmetic)
        self.assertEqual(round(crossing, 2), 70.28)
        self.assertEqual(speed.crossing(speed.packed, 1_000_000_000), float("inf"))

    def test_14_calibration(self):
        """Each of the nine saved comparisons changes sign with the topic mix."""
        for q, expected, wins in [(0.5, 6.57, 0), (0.25, -2.06, 9)]:
            changes = [calibration.percent_change(p, q) for p in calibration.saved_pairs]
            self.assertEqual(round(fmean(changes), 2), expected)
            self.assertEqual(sum(x < 0 for x in changes), wins)

    def test_15_evaluation(self):
        """The disjoint blocks miss the expensive word at the boundary."""
        blocks = [word for _, word in evaluation.blocks(4)]
        sliding = [word for _, word in evaluation.sliding(3)]
        self.assertEqual(blocks, "town clock struck and every train".split())
        self.assertEqual(sliding, "town clock struck thirteen and every train stopped".split())
        bits = sum(-log2(evaluation.probabilities(word)[1]) for word in sliding)
        self.assertEqual(bits, 6 + 11 + 1)
        self.assertEqual(evaluation.exact_p(0, 16), 2 / 2**16)

    def test_16_answer(self):
        """A faster queue can still cost more per correct answer."""
        programming = answer.tasks[-1:]
        self.assertEqual(answer.totals(programming), (333_000, 511_400, 89, 84))
        rate = F("1.60")
        self.assertLess(F(5114, 3330), rate)
        self.assertGreater(answer.threshold(programming), rate)
        rest = answer.tasks[:-1]
        self.assertLess(answer.threshold(rest + programming * 149), rate)
        self.assertGreater(answer.threshold(rest + programming * 150), rate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
