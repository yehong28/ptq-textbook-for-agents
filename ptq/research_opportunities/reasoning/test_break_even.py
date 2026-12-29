import csv
from fractions import Fraction as F
import unittest

from break_even import HERE, possible_count, joint_bounds, required_rate


class ReasoningCost(unittest.TestCase):
    def test_success_counts(self):
        self.assertEqual(possible_count("76.7",30),23)
        self.assertEqual(possible_count("84",100),84)
        with self.assertRaises(ValueError):
            possible_count("84.9",100)
        with self.assertRaises(ValueError):
            possible_count("50",1000)

    def test_joint_outcomes(self):
        for n in range(1,11):
            for b in range(n+1):
                for q in range(n+1):
                    possible = [i for i in range(n+1) if min(i,b-i,q-i,n-b-q+i)>=0]
                    self.assertEqual(joint_bounds(n,b,q),(min(possible),max(possible)))
        self.assertEqual(joint_bounds(100,89,84),(73,84))

    def test_parity(self):
        for fixed in (0,1000,4000):
            s = required_rate(3330,5114,89,84,fixed)
            self.assertEqual((F(5114)/s+fixed)/84,F(3330+fixed,89))
            self.assertGreater(s,F(5114,3330))
        self.assertIsNone(required_rate(32,25,2,1,32))
        self.assertIsNone(required_rate(32,25,2,1,33))

    def test_limit(self):
        for fixed in (0,1,100,100000):
            self.assertEqual(required_rate(100,160,75,75,fixed),F(8,5))

    def test_report(self):
        with (HERE/"task_thresholds.csv").open(encoding="utf8", newline="") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data),96)
        self.assertEqual(sum(float(x["length_ratio"])<1.5<float(x["rate_at_overhead_0"]) for x in data),11)
        with (HERE/"panel_thresholds.csv").open(encoding="utf8", newline="") as f:
            grouped = list(csv.DictReader(f))
        self.assertEqual(len(grouped),16)
        for panel in grouped:
            items = [r for r in data if all(r[k]==panel[k] for k in ("model","method","bits"))]
            self.assertEqual(len(items),6)
            for k in ("prompts","bf16_correct","quant_correct","bf16_tokens","quant_tokens"):
                self.assertEqual(sum(int(r[k]) for r in items),int(panel[k]))
            for overhead in (0,1000,4000):
                s = float(panel[f"rate_at_overhead_{overhead}"])
                fixed = 530*overhead
                ca = (float(panel["bf16_tokens"])+fixed)/float(panel["bf16_correct"])
                cb = (float(panel["quant_tokens"])/s+fixed)/float(panel["quant_correct"])
                self.assertAlmostEqual(ca/cb,1,places=5)


if __name__=="__main__":
    unittest.main()
