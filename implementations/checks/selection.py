"""Independent examples and optional read-only checks of two public releases."""
import argparse
import ast
from decimal import Decimal
from math import isclose, log, sqrt
from pathlib import Path


def cola():
    # For two nearly disjoint distributions even the symmetric KL can exceed log(V).
    e = 1e-10
    a, b = (1 + e) / (1 + 2 * e), e / (1 + 2 * e)
    divergence = (a-b)*log(a/b)
    assert divergence > log(2) and 1 - min(1, divergence/log(2)) == 0
    pooled = [sum(values) / 4 for values in zip((1,0), (1,0), (0,2), (0,2))]
    cosine = pooled[0] / sqrt(sum(x*x for x in pooled))
    assert isclose(cosine, 1/sqrt(5))
    counts = [99, 1]
    assert counts[1] / sum(counts) == .01 and 1 / len(counts) == .5
    print(f"COLA     padding changes direction, cosine {cosine:.6f}. Singleton mass 1% to 50%.")


def tables(root):
    folder = root / "results/reorganized/quantization"
    rows = {}
    for path in sorted(folder.glob("*.md")):
        # A second table compares against COLA and has its own Mean row.
        _, heading, rest = path.read_text(encoding="utf-8").partition("## Average across Calibration Groups\n")
        assert heading, path
        summary = rest.split("\n## ", 1)[0]
        rows_md = [[v.strip(" *") for v in s.strip("|").split("|")]
                   for s in summary.splitlines() if s.startswith("|")]
        avg, = [r for r in rows_md if r[0] == "Mean"]
        values = dict(zip(rows_md[0], avg, strict=True))
        name, budget = path.stem.rsplit("_ns", 1)
        delta = None
        if "unique_tokens" in values:
            delta = 100 * (Decimal(values["unique_tokens"]) - Decimal(values["random"]))
        rows[name, int(budget)] = delta
    expected = {"google-gemma-7b": ["-0.21", None, "-0.18", "-0.01"],
                "meta-llama-Llama-3.2-3B": ["1.38", "0.26", "0.00", "-0.17"],
                "Qwen-Qwen3-8B": ["-0.18", None, "0.26", "-0.03"]}
    assert rows == {(k,n): Decimal(v) if v else None for k,arr in expected.items()
                    for n,v in zip((16,128,512,1024),arr,strict=True)}
    deltas = [d for d in rows.values() if d is not None]
    assert (sum(d>0 for d in deltas), sum(d<0 for d in deltas), deltas.count(0)) == (3,6,1)
    return "12 tables, 3 higher / 6 lower / 1 tied / 2 missing"


def zipcal(root):
    sets = [set(row) for row in ("abcd","abc","z")]
    rarity = [sum(1/sum(t in other for other in sets) for t in row) for row in sets]
    assert rarity == [2.5,1.5,1]
    covered, chosen = set(), []
    for _ in range(2):
        winner = max((j for j in range(3) if j not in chosen),
                     key=lambda j: (len(sets[j]-covered), len(sets[j])))
        chosen.append(winner)
        covered.update(sets[winner])
    assert chosen == [0,2] and len(covered) == 5 and len(sets[0] | sets[1]) == 4
    print("ZipCal   distinct concepts 4 vs 5.", tables(root) if root else "Table files skipped.")


def qllm():
    def asymmetric(x):
        step = max(max(x)-min(x),1e-5) / 15
        clamp = lambda n: max(0,min(15,n))
        z = clamp(-round(min(x)/step))
        return [(clamp(round(v/step)+z)-z)*step for v in x]
    x = [-1,0,1,14]
    assert asymmetric(x) == x
    assert [2*round(v/2) for v in x] == [0,0,0,14]
    assert asymmetric([2,3,4,5]) == [2,3,3,3]
    print("qllm-eval  symmetric ties and positive-only saturation distinguish the grids.")


def sources(root):
    files = sorted((root / "benchmarks/TruthfulQA").glob("evaluate*multiple_choice.py"))
    assert len(files) == 4
    trees = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn, = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "preprocess"]
        trees.append(ast.dump(fn))
    assert len(set(trees)) == 1
    return "4 equal preprocessing function trees"


def quant_eval(root):
    def active(newlines):
        role = ["role"]
        seq = role + ["nl"]*newlines + ["answer"]*3 + ["end"] + ["nl"]*newlines
        return seq[len(role)+1:-2]
    assert active(1) == ["answer"]*3
    assert active(2) == ["nl","answer","answer","answer","end"]
    losses = [[.6,.6],[.9]]
    assert min(range(2),key=lambda i:sum(losses[i])/len(losses[i])) == 0
    assert min(range(2),key=lambda i:sum(losses[i])) == 1
    print("quant_eval  active positions 3 vs 5. Mean and sum disagree.",
          sources(root) if root else "Source files skipped.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zipcal", type=Path, help="ZipCal source directory")
    p.add_argument("--quant-eval", type=Path, help="quant_eval source directory")
    args = p.parse_args()
    cola()
    zipcal(args.zipcal)
    qllm()
    quant_eval(args.quant_eval)
