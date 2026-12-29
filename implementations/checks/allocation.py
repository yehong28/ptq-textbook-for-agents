"""Independent checks. Optional --plans reads an MC-MoE plan directory as opcodes only."""
import argparse
from math import isclose
from pathlib import Path
import pickletools


def binary():
    x = [-2, 0, 1, 5]
    approx = [0] * len(x)
    losses = []
    for _ in range(2):
        r = [a - b for a, b in zip(x, approx)]
        mu = sum(r) / len(r)
        scale = sum(abs(a - mu) for a in r) / len(r)
        approx = [b + mu + scale * ((a > mu) - (a < mu)) for b, a in zip(approx, r)]
        losses.append(sum((a - b) ** 2 for a, b in zip(x, approx)))
    assert losses == [6, 1]
    # U = [[1, 2], [0, 1]], so diag(U.T @ U) is [1, 5].
    assert [1 / u**2 for u in (1, 1)] != [1 / v for v in (1, 5)]
    cost = 1.1 + 1 + 1 / 128
    assert isclose(cost, 2.1078125)
    print(f"BiLLM   SSE {losses}, parameter + flag bits {cost}")


def plans(folder):
    previous, counts, decreases = [], [], []
    for budget in range(12, 21):
        file = folder / f"experts_mixture_bitwidth_combination_{budget}bit.pkl"
        ops = [(op.name, arg) for op, arg, _ in pickletools.genops(file.read_bytes())]
        assert {op for op, _ in ops} <= {
            "PROTO", "FRAME", "EMPTY_DICT", "MEMOIZE", "MARK", "BININT1", "SETITEMS", "STOP"
        }
        v = [arg for op, arg in ops if op == "BININT1"]
        assert len(v) == 32 * 17
        flat = []
        for i in range(32):
            k = i * 17
            assert v[k] == i and v[k+1:k+17:2] == list(range(8))
            row = v[k+2:k+17:2]
            assert sum(row) == budget and {2, 3} <= set(row) <= {1, 2, 3}
            if i == 18 and budget >= 19:
                assert row == {19: [3,1,3,3,3,3,1,2], 20: [2,1,3,3,3,3,3,2]}[budget]
            flat.extend(row)
        counts.append(tuple(flat.count(b) for b in (1, 2, 3)))
        if previous:
            decreases.append(sum(b < a for a, b in zip(previous, flat)))
        previous = flat
    assert counts == [(160,64,32), (158,36,62), (126,68,62), (125,38,93), (94,68,94),
                      (93,38,125), (62,68,126), (61,38,157), (30,68,158)]
    assert decreases == [7, 1, 6, 4, 8, 3, 4, 3]
    return f"2304 widths, {sum(decreases)} decreases across adjacent budgets"


def experts(folder):
    def gain(p):
        return [a ** p - b ** p for a, b in [(10, 8), (4, 1)]]
    assert gain(1) == [2, 3] and gain(2) == [36, 15]
    print("MC-MoE  preferred upgrade B then A,", plans(folder) if folder else "plan files skipped")


def slim():
    def diagonal(search):
        h = [0, 2]
        if search:
            h = [(x or 1) + 0.01 for x in h]
        dead = [i for i, v in enumerate(h) if v == 0]
        h = [x or 1 for x in h]
        return dead, [round(x + 0.01 * sum(h) / len(h), 6) for x in h]
    assert diagonal(True) == ([], [1.0251, 2.0251])
    assert diagonal(False) == ([0], [1.015, 2.015])
    pairs = list(range(1, (4096 // 128) // 2))
    assert len(pairs) == 15
    assert all((i * 2 + (32 - 2*i) * 3 + i * 4) * 128 == 12288 for i in pairs)
    print("SliM-LLM  dead columns and final diagonals, search", diagonal(True), "cached", diagonal(False))


def qep():
    w, x, z = 2, 3, 2
    h, d = 2*z*z, 2*(x-z)*z
    full, partial = w + w*d/h, w + 0.5*w*d/(h+h)
    assert [abs(w*x - q*z) for q in (w, full, partial)] == [2, 0, 1.5]
    assert round(partial) == w
    # Z = I, X = [[1,1],[0,1]], W = [1,0], no damping. W D selects the first row.
    d = [[0, 1], [0, 0]]
    assert [1 + d[0][0], d[0][1]] == [1, 1]
    assert [1 + d[0][0], d[1][0]] == [1, 0]
    print("QEP     corrected weights", full, partial, "unit-grid rounded", round(partial))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, help="MC-MoE/experts_mixture_bit_selection")
    args = parser.parse_args()
    binary()
    experts(args.plans)
    slim()
    qep()
