"""Verify the calibration comparison without a GPU, network, or extra packages."""

from collections import defaultdict
from csv import DictReader
from datetime import date
from decimal import Decimal as D
from fractions import Fraction
from pathlib import Path
from statistics import median
import re

HERE = Path(__file__).resolve().parent
WAVE2 = HERE.parent / "discovery" / "wave2"


def load(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(DictReader(f))
    assert rows and all(None not in r and None not in r.values() for r in rows), name
    return rows


def keyed(rows, key):
    index = {r[key]: r for r in rows}
    assert len(rows) == len(index), key
    return index


def check_ledger():
    screens = keyed(load(WAVE2 / "reading_ledger.csv"), "paper_id")
    ledger = keyed(load("reading_ledger.csv"), "paper_id")
    assert ledger.keys() == {"arXiv:2311.09755", "arXiv:2405.14852", "arXiv:2608.21019"}
    for paper, row in ledger.items():
        prev = screens[paper]
        assert row.keys() == prev.keys()
        assert row["reading_level"] == "primary text"
        assert prev["reading_level"] == "abstract screen"
        assert prev["version_read"] == row["version_read"]
        assert date.fromisoformat(prev["checked_utc"]) <= date.fromisoformat(row["checked_utc"])
        assert row["coverage"] and row["unverified"]
        url = prev["source_url"].replace("/abs/", "/pdf/") + row["version_read"]
        assert row["source_url"] == url
        assert url in (HERE / row["note_file"]).read_text(encoding="utf-8-sig")
    for note in HERE.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", note.read_text(encoding="utf-8-sig")):
            if not target.startswith("https://"):
                assert (HERE / target.partition("#")[0]).is_file(), (note, target)
    print("Matched three primary readings to their versioned screens and checked local links.")
    return ledger


def source_rows(name, count, paper, ledger):
    rows = load(name)
    assert len(rows) == count
    assert all(r["paper_id"] == paper and r["version"] == ledger[paper]["version_read"]
               and r["locator"] for r in rows)
    return rows


def check_williams(ledger):
    groups = defaultdict(list)
    for row in source_rows("williams.csv", 90, "arXiv:2311.09755", ledger):
        groups[row["method"], row["model"]].append(row)
        assert 0 < D(row["mean_accuracy_pct"]) <= 100 and D(row["mean_wikitext_ppl"]) > 0
        assert D(row["sd_accuracy_pp"]) >= 0 and D(row["sd_wikitext_ppl"]) >= 0
    assert len(groups) == 18
    for method, expected in (
        ("GPTQ", ("0.1", "0.2", "0.5", 2, "0.3")),
        ("SpQR", ("0.0", "0.1", "0.4", 8, "0.1")),
    ):
        spreads, costs = [], []
        for (m, _), rows in groups.items():
            if m != method:
                continue
            by_source = keyed(rows, "source")
            assert by_source.keys() == {"C4", "Wikipedia", "RefinedWeb", "CNN-DM", "RedPajama"}
            acc = {s: D(r["mean_accuracy_pct"]) for s, r in by_source.items()}
            ppl = {s: D(r["mean_wikitext_ppl"]) for s, r in by_source.items()}
            spreads.append(max(acc.values()) - min(acc.values()))
            best_joint = max(acc[s] for s in acc if ppl[s] == min(ppl.values()))
            costs.append(max(acc.values()) - best_joint)
        assert len(spreads) == 9
        result = (str(min(spreads)), str(median(spreads)), str(max(spreads)),
                  costs.count(0), str(max(costs)))
        assert result == expected, result
        print(method, "spreads in pp (min, median, max)", result[:3],
              "joint optima", result[3], "max loss", result[4])


def check_pv(ledger):
    rows = source_rows("pv_tuning.csv", 21, "arXiv:2405.14852", ledger)
    for rep, bits, gains in [
        ("GPTQ", "2.14", ("1.56", "-0.27", "23.17")),
        ("VQ", "1.58", ("0.78", "1.86", "9.94")),
        ("AQLM", "2.01", ("0.77", "0.38", "4.61")),
    ]:
        by_method = keyed([r for r in rows if r["representation"] == rep], "tuning_method")
        assert len(by_method) == 7
        assert all(r["bits_per_weight"] == bits and D(r["wiki2_ppl"]) > 0 and D(r["c4_ppl"]) > 0
                   for r in by_method.values())
        a = {method: D(r["mean_accuracy_pct"]) for method, r in by_method.items()}
        pv = a["Subspace PV"]
        diff = (pv - a["STE"], a["Subspace PV plus STE"] - pv, pv - a["Calibration only"])
        assert diff == tuple(map(D, gains))
        print(rep, "PV minus STE, hybrid minus PV, PV minus untuned in pp", gains)


def check_dpq(ledger):
    rows = source_rows("dpq_boundary.csv", 21, "arXiv:2608.21019", ledger)
    by_name = keyed(rows, "method")
    excesses = []
    for row in rows:
        excess = D(row["boundary_acc_delta"]) + D(row["agreement_fp"]) - 1
        assert excess == D(row["derived_acc_delta_minus_disagreement"])
        excesses.append(excess)
    assert min(excesses) == D("0.0620")
    r75 = D(by_name["DPQ-s128-r75"]["agreement_fp"])
    for name, gain in [("GPTQ-WikiText", "10.49"), ("DPQ-boundary-random", "0.82")]:
        assert (r75 - D(by_name[name]["agreement_fp"])) * 100 == D(gain)
    leave_out = keyed(load("dpq_leave_one_out.csv"), "method")
    assert len(leave_out) == 8
    implied = {}
    for method, row in leave_out.items():
        for metric in ["agreement_fp", "boundary_acc_delta", "answerability_rate_delta", "jsd"]:
            value = 8 * D(by_name[method][metric]) - 7 * D(row["table6_" + metric])
            assert value == D(row["implied_excluded_" + metric])
            if metric == "boundary_acc_delta":
                implied[method] = value
    assert implied["DPQ-s128-r75"] == min(implied.values()) == D("1.4683")
    assert max(implied.values()) == D("1.7283")
    assert (8 + 7) * D("0.00005") == D("0.00075")
    # Tables 4 and 10. Differences are r50 minus r75 for broad GPTQ, then r50 minus WikiText for AWQ.
    assert (D("0.8322") - D("0.8180")) * 100 == D("1.42")
    assert (D("0.8558") - D("0.8483")) * 100 == D("0.75")
    assert (D("0.6324") - D("0.6474")) * 100 == D("-1.50")
    print("DPQ minimum excess", min(excesses), "conditional omitted-model range",
          min(implied.values()), max(implied.values()))


def check_sampling():
    docs = ["AAAA", "BBBBBBBB"]
    width = 3
    uniform_doc = Fraction(1, len(docs))
    windows = [doc[i:i + width] for doc in docs for i in range(len(doc) - width + 1)]
    uniform_window = Fraction(windows.count("AAA"), len(windows))
    stream = "".join(docs)
    blocks = [stream[i:i + width] for i in range(0, len(stream), width)]
    packed = Fraction(sum(block.count("A") for block in blocks), len(stream))
    assert (uniform_doc, uniform_window, packed) == (Fraction(1, 2), Fraction(1, 4), Fraction(1, 3))
    assert blocks == ["AAA", "ABB", "BBB", "BBB"]
    # The reference C4 loader accepts length >= width, then uses this inclusive upper bound.
    upper = lambda length: length - width - 1
    assert upper(width) == -1
    assert len(range(upper(4) + 1)) == 1
    assert 128 * 2048 == 262144 and 128 * 512 == 65536
    assert 2**20 == 256 * 4096 == 128 * 8192
    assert 3 * 4 * 2 + 2 * 2 * 4 == 40
    assert (128 + 32 + 32 + 16) == 208
    assert D("67.52") - D("66.47") == D("1.05")
    assert sum(map(D, ["3.08", "0.37", "1.10", "2.05", "0.93"])) / 5 == D("1.506")
    print("Checked sampler distinctions, budgets and planning counts.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    primary = check_ledger()
    check_williams(primary)
    check_pv(primary)
    check_dpq(primary)
    check_sampling()
