"""Check candidate joins and recompute the numerical checks in this directory.

Run python ptq/research_notes/discovery/validate.py from the project root.
Pass --wave2 to include a second batch. No network access or external packages.
"""
from collections import Counter
from csv import DictReader
from datetime import date
from math import isclose
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PTQ = HERE.parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(DictReader(f))
    assert rows and all(None not in row and None not in row.values() for row in rows), path
    return rows


def normalized(s):
    return re.sub(r"[^a-z0-9]+", "", s.casefold().replace("#", "sharp"))


def keyed(path):
    rows = read_csv(path)
    index = {r["paper_id"]: r for r in rows}
    assert len(index) == len(rows), f"Duplicate paper_id in {path}"
    return index


def check_batch(folder, seen_ids, seen_titles, seen_keys):
    candidates = keyed(folder / "new_candidates.csv")
    ledger = keyed(folder / "reading_ledger.csv")
    metadata = keyed(folder / "citation_metadata.csv")
    assert candidates.keys() == ledger.keys() == metadata.keys()
    bib = (folder / "candidates.bib").read_text(encoding="utf-8-sig")
    entries = re.findall(r"@misc\{([^,\s]+),\s*(.+?)\n\}", bib, re.S)
    assert len(entries) == len(candidates)
    by_key = dict(entries)
    for paper_id, candidate in candidates.items():
        article = candidate["arxiv_id"]
        note = ledger[paper_id]
        citation = metadata[paper_id]
        key = citation["short_key"]
        title = normalized(candidate["title"])
        assert article not in seen_ids and title not in seen_titles, (article, title)
        assert key not in seen_keys and key in by_key, key
        assert article == citation["arxiv_id"] and paper_id == "arXiv:" + article
        assert citation["title"] == candidate["title"] and citation["authors"].strip()
        assert re.fullmatch(r"\d{4}\.\d{4,5}", article)
        assert citation["version"] == candidate["version_screened"] == note["version_read"]
        assert candidate["primary_url"] == "https://arxiv.org/abs/" + article
        assert citation["version_url"] == candidate["primary_url"] + citation["version"]
        assert citation["version_url"] in by_key[key]
        assert date.fromisoformat(citation["first_submitted"]) <= date.fromisoformat(
            citation["version_date"]
        ) <= date.fromisoformat(note["checked_utc"])
        assert candidate["scope"] in {
            "core", "evaluation", "extension", "systems", "borderline", "hybrid"
        }
        assert candidate["priority"] in {"1", "2", "3"}
        assert (PTQ / candidate["compare_with_seed_note"]).is_file()
        assert note["reading_level"] in {"primary text", "abstract screen"}
        if note["reading_level"] == "primary text":
            assert (folder / note["note_file"]).is_file()
        else:
            assert not note["note_file"]
        seen_ids.add(article)
        seen_titles.add(title)
        seen_keys.add(key)
    print(folder.name, len(candidates), dict(Counter(x["scope"] for x in candidates.values())))
    print("  coverage", dict(Counter(x["reading_level"] for x in ledger.values())))
    return len(candidates)


def check_tables():
    maca = read_csv(HERE / "maca_table1.csv")
    assert len(maca) == len({(r["model"], r["method"], r["weight_bits"]) for r in maca}) == 36
    for row in maca:
        diff = float(row["maca_accuracy_pct"]) - float(row["baseline_accuracy_pct"])
        assert isclose(diff, float(row["derived_delta_pp"]), abs_tol=1e-8)
    assert sum(float(r["derived_delta_pp"]) > 0 for r in maca) == 35
    costs = read_csv(HERE / "reasoning_cost.csv")
    assert len(costs) == len({
        (r["model"], r["weight_bits"], r["method"], r["benchmark"]) for r in costs
    }) == 96
    for row in costs:
        diff = float(row["quant_accuracy_pct"]) - float(row["bf16_accuracy_pct"])
        ratio = float(row["quant_mean_reasoning_tokens"]) / float(row["bf16_mean_reasoning_tokens"])
        assert isclose(diff, float(row["accuracy_delta_pp"]), abs_tol=1e-8)
        assert isclose(ratio, float(row["derived_decode_break_even_ratio"]), abs_tol=0.0000051)
        # Published task ratios are rounded and the reported lengths are integers.
        assert abs(100 * (ratio - 1) - float(row["reported_ctir_pct"])) < 0.15
    close = [r for r in costs if abs(float(r["accuracy_delta_pp"])) <= 1]
    assert len(close) == 20 and sum(float(r["reported_ctir_pct"]) > 10 for r in close) == 10
    print("  validated 36 MaCa and 96 reasoning comparisons")


def check_arithmetic():
    # Rules for the first hardening step. The repository uses the linear 0.8 quantile.
    outputs = [0.05, 0.30, 0.49, 0.62, 0.85]
    scores = sorted(abs(x - 0.5) for x in outputs)
    cutoff = scores[3] + 0.2 * (scores[4] - scores[3])
    assert isclose(cutoff, 0.37)
    assert [x for x in outputs if abs(x - 0.5) > cutoff] == [0.05]
    assert min(outputs, key=lambda x: abs(x - 0.5)) == 0.49
    assert (32 * 3 + 96 * 2) / 128 == 2.25
    speedups = [50.14 / 34.59, 60.43 / 35.55, 35.84 / 23.27]
    assert round(speedups[0], 2) == 1.45 and round(sum(speedups) / 3, 2) == 1.56
    llada = [47.49, 44.03, 54.06, 74.9, 74.65, 65.85, 69.54, 32.92, 67.48]
    assert round(sum(llada) / len(llada), 2) == 58.99
    assert (9468 - 9389) - (6730 - 6641) == -10
    print("  verified TesseraQ ordering example and TurboQuant, DLLMQuant, Schur Replay arithmetic")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation")
    # Freeze the baseline by using the original source index and two original manual notes.
    seed = read_csv(PTQ / "inbox" / "source-index.csv")
    ids = {r["arxiv_id"] for r in seed}
    titles = {normalized(r["verified_title"]) for r in seed}
    for stem in ("2307.13304-quip", "2507.18553-gptq-babai"):
        ids.add(stem.split("-")[0])
        title = (PTQ / "papers" / (stem + ".md")).read_text(encoding="utf-8-sig").splitlines()[0]
        titles.add(normalized(title.lstrip("# ")))
    keys = set()
    assert check_batch(HERE, ids, titles, keys) == 50
    check_tables()
    check_arithmetic()
    if "--wave2" in sys.argv:
        check_batch(HERE / "wave2", ids, titles, keys)
    print("  distinct IDs with baseline", len(ids))
