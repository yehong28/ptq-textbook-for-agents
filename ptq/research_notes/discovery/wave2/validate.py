"""Run both discovery checks and verify wave 2 citation fields offline."""
from collections import Counter
from csv import DictReader
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return {r["paper_id"]: r for r in DictReader(stream)}


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    subprocess.run([sys.executable, str(HERE.parent / "validate.py"), "--wave2"], check=True)
    candidates = read("new_candidates.csv")
    citations = read("citation_metadata.csv")
    ledger = read("reading_ledger.csv")
    assert len(candidates) == 54
    assert Counter(row["scope"] for row in candidates.values()) == {
        "core": 28, "systems": 10, "evaluation": 6, "hybrid": 6,
        "extension": 2, "borderline": 2,
    }
    assert Counter(row["priority"] for row in candidates.values()) == {"1": 24, "2": 26, "3": 4}
    bib = (HERE / "candidates.bib").read_text(encoding="utf-8-sig")
    entries = dict(re.findall(r"@misc\{([^,\s]+),\s*(.+?)\n\}", bib, re.S))
    for paper, record in candidates.items():
        ref = citations[paper]
        note = ledger[paper]
        assert record["short_name"] == ref["short_name"]
        assert note["reading_level"] == "abstract screen"
        assert note["source_url"] == record["primary_url"]
        assert record["screening_locator"] == "arXiv abstract"
        text = entries[ref["short_key"]]
        names = ref["authors"].split(", ")
        assert all(name.strip() for name in names)
        assert "author = {" + " and ".join(names) + "}" in text
        assert "title = {{" + ref["title"] + "}}" in text
        assert "year = {" + ref["first_submitted"][:4] + "}" in text
        assert "eprint = {" + ref["arxiv_id"] + ref["version"] + "}" in text
        assert "dated " + ref["version_date"] + "}" in text
    leads = ROOT / "tmp" / "discovery-list.md"
    if leads.exists():
        content = leads.read_text(encoding="utf-8-sig")
        found = {c["arxiv_id"] for c in candidates.values() if c["arxiv_id"] in content}
        assert found == {"2405.14852"} and "2405.14852" in content.splitlines()[58]
    else:
        print("  original temporary discovery list absent, skipping list comparison")
    readme = (HERE / "README.md").read_text(encoding="utf-8-sig")
    for path in re.findall(r"\]\(([^)]+)\)", readme):
        if path.startswith("https://"):
            continue
        path = path.partition("#")[0]
        if path.endswith("tmp/discovery-list.md") and not leads.exists():
            continue
        assert (HERE / path).is_file(), path
    print("  verified 54 wave 2 citation entries, abstract screens, counts and local links")


if __name__ == "__main__":
    main()
