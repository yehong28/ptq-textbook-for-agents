"""Independent regression checks for worked comparisons. Standard library only."""
import csv
from fractions import Fraction as F
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def rounding():
    w = (F(1, 5), F(2, 5))
    fit, test = [(1, 1), (1, 2)], [(1, 0), (0, 1)]
    h = [[sum(F(x[i]*x[j], len(fit)) for x in fit) for j in range(2)] for i in range(2)]
    def compensate(i):
        j = 1 - i
        return w[j] + (w[i] - round(w[i])) * h[i][j] / h[j][j]
    def mse(q, data):
        return sum((dot(w, x) - dot(q, x)) ** 2 for x in data) / len(data)
    assert (compensate(0), compensate(1)) == (F(52,100), F(8,10))
    codes = [(0,0), (0,round(compensate(0))), (round(compensate(1)),0)]
    assert [[100*mse(q, data) for q in codes] for data in (fit, test)] == [[68,58,8], [10,20,40]]
    print("Rounding: all six losses match, best candidate changes on held-out inputs")


def calibration():
    x = [(1,0)] + [(0,1)] * 4
    candidates = [(F(3,2),0), (0,1)]
    expected = [(F(45,100),F(4,5)), (F(9,8),F(1,2)), (F(9,8),F(1,2)), (F(9,32),F(7,8))]
    for weights, pair in zip(([1]*5, [1]+[F(1,4)]*4, [4,1,1,1,1], [1,1,1,1,4]), expected, strict=True):
        got = tuple(F(dot(weights, [dot(c,t)**2 for t in x]), sum(weights)) for c in candidates)
        assert got == pair
    print("Calibration: decision A, B, B, A for the four weighting rules")


def cache():
    def read(step, method):
        k = step if method == "QJL" else step-1
        if method == "GEAR":
            return (64 * (k // 64),) * 2
        return 128 * (k // 128), max(0, step-1-128)
    assert [read(256,m) for m in ("KIVI","QJL","GEAR")] == [(128,127),(256,127),(192,192)]
    assert [read(257,m) for m in ("KIVI","QJL","GEAR")] == [(256,128),(256,128),(256,256)]
    p, pp, v, vp = [F(1,4), F(3,4)], [F(1,2)]*2, [0,4], [2,4]
    assert [dot(a,b) for b in (v,vp) for a in (p,pp)] == [3,2,F(7,2),3]
    assert dot([q-t for t,q in zip(p,pp)], [y-x for x,y in zip(v,vp)]) == F(1,2)
    print("Cache: closure counts and two-position cancellation agree")


def allocation():
    def bits(rows, books):
        n = rows * 4096
        size = n//8 * 2 + books * 2**(16//books) * 8 * 2 + 2*rows
        return F(8*size, n)
    assert bits(4096,1) == F("2.50390625") and bits(4096,2) == F("2.0078125")
    assert bits(128,1) == F("18.00390625") and bits(146,1) > 16 > bits(147,1)
    old, new = [3,1,3,3,3,3,1,2], [2,1,3,3,3,3,3,2]
    assert [sum(p) for p in (old,new)] == [19,20]
    assert [[sum(p[i:i+2])/2 for p in (old,new)] for i in (0,6)] == [[2,1.5],[1.5,2.5]]
    assert ((6*3-8)/8, (6-8)*3/8) == (1.25,-0.75)
    print("Allocation: first saving at 147 rows, routing and offset examples agree")


def edits():
    def loss(n):
        return (F(-8,10) + n) ** 2 / 2
    assert loss(0) == F("0.32") and loss(1) == F("0.02") and loss(8) == F("25.92")
    assert loss(0)-loss(8) == 8*(loss(0)-loss(1)) - 28
    with Path(__file__).with_name("edit-results.tsv").open(encoding="utf-8", newline="") as src:
        rows = {(r["start"], int(r["bits"]), r["policy"]): r for r in csv.DictReader(src, delimiter="\t")}
    assert len(rows) == 30
    sets = ("heldout_ptq", "heldout_essay", "fresh_essay")
    for start, wins in (("rtn",3), ("gptq",1)):
        short, stale = [rows[start,2,p] for p in ("shortlist_32","same_count")]
        assert short["edits"] == stale["edits"]
        assert sum(float(short[s+"_nll"]) < float(stale[s+"_nll"]) for s in sets) == wins
    for policy, expected in (("exact_8",1), ("refresh_8",24)):
        assert sum(int(rows["rtn",2,policy][s+"_lower_than_start"]) for s in sets) == expected
    base, batch = [rows["gptq",4,p] for p in ("gptq","exact_8")]
    assert float(batch["calibration_mse"]) > 2 * float(base["calibration_mse"])
    assert [float(batch[s+"_nll"]) < float(base[s+"_nll"]) for s in sets] == [True, False, False]
    print("Edits: eight-way interaction and matched controls on the saved result table agree")


if __name__ == "__main__":
    rounding()
    calibration()
    cache()
    allocation()
    edits()
