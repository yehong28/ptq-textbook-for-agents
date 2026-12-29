"""Recompute Chapter 18 examples from local fixtures. Python 3.10+, no writes."""

import csv
import json
import math
import subprocess
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "research_opportunities"


def rows(path):
    with (BASE / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, tol=1e-9):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tol):
        raise ValueError(f"Expected {expected}, obtained {actual}")


def sampling():
    # Enumerate all valid contiguous 3-token windows of a 9-token document.
    width, length = 3, 9
    starts = range(1, length-width+2)
    counts = [sum(start <= j < start+width for start in starts)
              for j in range(1, length+1)]
    if counts != [1, 2, 3, 3, 3, 3, 3, 2, 1]:
        raise ValueError("Unexpected position weights")
    check(sum(counts)/len(starts), width)
    check(96*128/(96*128+32*512), 3/7)
    check(8**.5/(1+8**.5), .7388, .00005)
    check((65536/256)/(65536/256+65536/2048), 8/9)
    print("Within-document position counts", counts, "over", len(starts), "windows")


def replay():
    # Derive weights and contrasts from topic losses, independent of stored changes.
    data = rows("pilot/cached_demo.csv")
    index = {(r["layer"], r["stream"], r["assignment"], r["weighting"]): r for r in data}
    pairs = sorted({key[:2] for key in index})
    check(len(data), 81)
    check(len(index), 81)
    check(len(pairs), 9)
    for i, j in pairs:
        ref = index[i, j, "balanced", "token"]
        for group in ("A short", "balanced", "B short"):
            for rule, alpha in (("token", 0), ("sqrt", .5), ("document", 1)):
                r = index[i, j, group, rule]
                check(int(r["cal_tokens"]), 131072)
                check(int(r["short_length"]), 512)
                check(int(r["long_length"]), 2048)
                mass = 4**alpha / (1 + 4**alpha)
                want = {"A short": mass, "B short": 1-mass, "balanced": .5}[group]
                check(float(r["fit_share_A"]), want)
                if rule == "token" and r["codes_sha256"] != ref["codes_sha256"]:
                    raise ValueError("Token baseline differs between assignments")
                for key, share in (("balanced", .5), ("deployment", .25)):
                    value = share*float(r["A_loss"]) + (1-share)*float(r["B_loss"])
                    check(float(r[key+"_loss"]), value)
                    change = 100 * (value / float(ref[key+"_loss"]) - 1)
                    check(float(r[key+"_change_pct"]), change)
    diffs = []
    for group in ("A short", "balanced", "B short"):
        matched = [(index[i,j,group,"document"], index[i,j,group,"token"]) for i,j in pairs]
        changes = []
        for metric in ("A_loss", "B_loss", "balanced_loss", "deployment_loss"):
            changes.append(mean(100*(float(d[metric])/float(t[metric])-1) for d,t in matched))
        print(group, "mean paired changes (%)", *(f"{v:.4f}" for v in changes))
        diffs.append(changes)
    for seen, expected in zip(diffs, ([7.31,15.76],[-.25,-.28],[6.57,-2.06])):
        for x,y in zip(seen[2:], expected):
            check(x, y, .005)
    # Last matched group assigns B to the short windows.
    da, db = [mean(float(d[k])-float(t[k]) for d,t in matched) for k in ("A_loss","B_loss")]
    crossover = -db/(da-db)
    check(crossover, .309839, .000001)
    print(f"B short, raw mean loss differences {da:.8f} {db:.8f}, A crossover {crossover:.6f}")


def question_audit():
    folder = BASE / "overlap"
    # Sum the printed counts across seeds, without claiming unique item counts.
    counts = rows("fragcal/overlap_counts.csv")
    check(len(counts), 4)
    for task, expected in zip(("MMLU","ARC-C","ARC-E","OBQA","HellaSwag"), (4,10,5,22,2)):
        check(sum(int(row[task]) for row in counts), expected)
    # Hypothetical 8-correct gain, 10 flagged rows. Enumerate flagged contributions.
    possible = [100*(8-f)/990 for f in range(-10,11)]
    check(min(possible), -.202, .0005)
    check(max(possible), 1.818, .0005)
    for threshold, total, unique in [(".8",5,3), (".9",4,2)]:
        output = subprocess.check_output([
            sys.executable, "-B", str(folder / "audit.py"),
            str(folder / "example_calibration.jsonl"), str(folder / "example_heldout.jsonl"),
            "--threshold", threshold,
        ])
        report = json.loads(output)
        check(len(report["matches"]), total)
        check(len({pair["heldout_id"] for pair in report["matches"]}), unique)
        print("Synthetic question screen", threshold, total, "pairs touching", unique, "test items")


def task_panel():
    data = rows("fragcal/70b_pairs.csv")
    groups = {
        "selected": ("MMLU","ARC-C","HellaSwag"),
        "other": ("ARC-E","OBQA"),
        "strict": ("BoolQ","LAMBADA","PIQA","TQA MC1","WinoGrande"),
    }
    seeds = ("42","123","456","789")
    check(len(data), 120)
    for method, target in (("SR-V2", .855), ("RTN-opt", .2675), ("GPTQ", 2.3425)):
        gains = {(r["seed"],r["task"]): 100*(float(r["fragcal"])-float(r["pile200"]))
                 for r in data if r["method"] == method}
        check(len(gains), 40)
        panel = {name: [mean(gains[s,t] for t in tasks) for s in seeds]
                 for name,tasks in groups.items()}
        score = sum(len(groups[name])*mean(series)/10 for name,series in panel.items())
        check(score, target)
        check(score, mean(gains.values()))
        if method == "SR-V2":
            check(.3*mean(panel["selected"]), .690)
            check(mean(panel["strict"]), .145)
            source_mean = (3*mean(panel["selected"]) + 2*mean(panel["other"]))/5
            check(source_mean, 1.565)
            check(.2*source_mean + .8*mean(panel["strict"]), .429)
        print(method, "means", *(round(mean(x),4) for x in panel.values()),
              "overall", round(score,4), "strict by seed", [round(x,2) for x in panel["strict"]])
    data = rows("fragcal/70b_w3_seed42.csv")
    for method, want in (("SR-V2",-.384),("GPTQ",-.338),("AWQ",-.184)):
        part = [float(r["change_pp"]) for r in data if r["method"] == method
                and r["task"] in groups["strict"] and r["seed"] == "42"]
        check(len(part), 5)
        check(mean(part), want)


def language_influence():
    # arXiv 2601.18306v1 Table 2. Language order en sw fr xh zh st yo zu ha ig.
    en = (8.300, 8.730, 6.685, 89.283, 12.242, 28.453, 13.022, 17.829, 18.999, 12.696)
    mix = (8.184, 7.222, 6.194, 77.444, 10.787, 20.693, 11.329, 15.176, 14.296, 9.714)
    delta = [e-m for e,m in zip(en,mix)]
    check(mean(en),21.624,.00051)
    check(mean(mix),18.104,.00051)
    check(sum(d>0 for d in delta),10)
    share = delta[3] / sum(delta)
    rest = mean(delta[:3]+delta[4:])
    check(mean(delta), 3.520)
    check(100*share, 33.6, .05)
    check(rest, 2.596, .0005)
    print(f"GPTQ mean PPL drop {mean(delta):.3f}, Xhosa share {share:.2%}, other nine {rest:.3f}")


def recipes():
    # arXiv 2610.28537v2, Table 6, Llama-3.1-8B. Units are tenths of a point.
    scores = {"Web":(651,96), "Reasoning":(621,266), "Code":(608,226),
              "Reason+web":(657,178), "Webreason":(655,151), "All-4":(652,201),
              "RWI442":(627,122)}
    left, right = Fraction(5,28), Fraction(31,96)

    def utility(name, weight):
        qa, gen = scores[name]
        return (1-weight)*qa + weight*gen

    # A linear difference nonnegative at both endpoints stays nonnegative throughout.
    for lo, hi, best in [(0,left,"Reason+web"), (left,right,"All-4"), (right,1,"Reasoning")]:
        for other, w in product(scores, [lo,hi]):
            if utility(best,w) < utility(other,w):
                raise ValueError(f"Unexpected winner at {w}")
        print("Generation weight", lo, "to", hi, "winner", best)
    check(utility("Reason+web",left),utility("All-4",left))
    check(utility("All-4",right),utility("Reasoning",right))
    quarter = Fraction(1,4)
    check(utility("All-4",quarter)/10, 53.925)
    check(utility("Reasoning",quarter)/10, 53.225)
    eligible = [name for name,(qa,_) in scores.items() if qa >= 655]
    check(len(eligible), 2)
    check(max(utility(name,quarter) for name in eligible)/10, 53.725)
    check(100*(.8558-.8483),.75)   # DPQ v1, Table 10, AWQ SQuAD2 agreement.
    check(100*(.6324-.6474),-1.50) # Same panel, label accuracy.


if __name__ == "__main__":
    sampling()
    replay()
    question_audit()
    task_panel()
    language_influence()
    recipes()
    print("Chapter 18 checks passed.")

