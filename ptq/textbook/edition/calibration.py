"""Run python calibration.py, or pass the path to cached_demo.csv.

The four saved topic losses in each pair suffice to change the evaluation
mix. This program scores existing fits. It never rebuilds a model.
"""

import csv
from pathlib import Path
from statistics import fmean
import sys

try_share_a = 0.30  # Change this fraction and predict the new count first.

# Synthetic B-short experiment, sorted by layer and calibration draw.
# Each row is (token A, token B, window A, window B) from cached_demo.csv.
saved_pairs = [
    (0.011359433397951845, 0.011265385987746663, 0.01394776217835527, 0.01017857943718828),
    (0.011109694251696606, 0.01131937910636161, 0.013681461303970356, 0.010204074016785959),
    (0.011303227886202973, 0.011448075984972357, 0.01375277315981714, 0.010142156552054454),
    (0.010168473519004038, 0.011244318948181568, 0.013107615181600961, 0.010149054979431194),
    (0.01041221576820429, 0.011339731365293202, 0.012384360666511844, 0.010302042410023698),
    (0.010385164329563594, 0.011027881092380815, 0.012238493103275969, 0.009956438824829493),
    (0.01132779397474175, 0.010754693322182162, 0.014064452950134605, 0.00936543828680028),
    (0.011272842403079143, 0.0106431081365546, 0.014725794954933638, 0.009398228070920816),
    (0.011171836871682904, 0.010668546682675958, 0.014241103665899209, 0.009405315982238165),
]


def byte_choice(units):
    """A unit is a string of guide positions (u) or question positions (v)."""
    # Average the fraction of v within each unit, giving units equal weight.
    p = fmean(unit.count("v") / len(unit) for unit in units)
    extra = 0.70 - p
    return p, extra


def read_pairs(path, assignment):
    """Pair the actual topic losses, ignoring all precomputed comparisons."""
    by_draw = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source"] != "synthetic" or row["assignment"] != assignment:
                continue
            rule = row["weighting"]
            # The archived 'document' rule gives equal weight to windows.
            if rule in ("token", "document"):
                key = row["layer"], row["stream"]
                pair = by_draw.setdefault(key, {})
                if rule in pair:
                    raise ValueError(f"Duplicate fit for {key}, {rule}")
                pair[rule] = float(row["A_loss"]), float(row["B_loss"])
    if len(by_draw) != 9:
        raise ValueError(f"Expected nine pairs for {assignment}")
    return [by_draw[k]["token"] + by_draw[k]["document"] for k in sorted(by_draw)]


def percent_change(pair, share_a):
    if not 0 <= share_a <= 1:
        raise ValueError("Choose an evaluation share between zero and one")
    ta, tb, wa, wb = pair
    token = share_a * ta + (1 - share_a) * tb
    window = share_a * wa + (1 - share_a) * wb
    if token == 0:
        raise ValueError("A zero baseline has no relative change")
    return 100 * (window / token - 1)


def report(pairs):
    print("A share   First pair    Mean change   Window wins")
    for q in [1, 0, 0.50, 0.25, try_share_a]:
        changes = [percent_change(pair, q) for pair in pairs]
        wins = sum(change < 0 for change in changes)
        print(f"{q:7.1%}   {changes[0]:+9.3f}%    {fmean(changes):+9.3f}%   {wins} of {len(pairs)}")


def main():
    documents = ["u" * 8] + ["vv"] * 4
    windows = ["uu"] * 4 + ["vv"] * 4
    tokens = "".join(documents)
    print("Unit          v share   Extra squared error of byte B")
    for name, units in [("Token", tokens), ("Document", documents), ("Window", windows)]:
        p, extra = byte_choice(units)
        print(f"{name:12}  {p:7.1%}   {extra:+.2f}")

    default = Path(__file__).resolve().parent / "../../research_opportunities/pilot/cached_demo.csv"
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    if len(sys.argv) > 1 or archive.is_file():
        for assignment in ["B short", "A short", "balanced"]:
            print(f"\nSynthetic comparison from CSV, {assignment}")
            report(read_pairs(archive, assignment))
    else:
        print("\nSaved synthetic comparison, B short")
        report(saved_pairs)


if __name__ == "__main__":
    main()
