"""Reconcile local forum extracts against the pinned source files, offline."""
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ptq/tools"))
import collect_reviews_early as early
import collect_reviews_2027 as later


class Replies:
    def __init__(self, path):
        self.remaining = {}
        self.parents = defaultdict(set)
        self.ids = defaultdict(set)
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                f, n = row["forum_id"], row["note_id"]
                assert n not in self.remaining, n
                self.remaining[n] = row
                self.ids[f].add(n)
                parent = row.get("reply_to",row.get("replyto"))
                if parent and parent != f:
                    self.parents[f].add(parent)

    def check(self,row):
        n = row["note_id"]
        source = json.loads(json.dumps(row, default=lambda dt: dt.isoformat()))
        assert source == self.remaining.pop(n), n

    def write(self, line):
        self.check(early.normalized(json.loads(line)))

    def finish(self):
        assert not self.remaining, list(self.remaining)[:4]
        print(sum(map(len,self.ids.values())), "full normalized rows agree across",
              len(self.ids), "forums with public notes")
        return {f: sorted(p-self.ids[f]) for f,p in self.parents.items() if p-self.ids[f]}


def reconcile(full):
    old = Replies(early.CACHE / "notes.jsonl")
    if full:
        early.extract(early.fetch(early.CACHE, offline=True),
                      early.load_targets(early.INVENTORY), old)
    else:
        with (early.CACHE / "matching.jsonl").open("rb") as raw:
            for line in raw:
                old.write(line)
    gaps = old.finish()

    later.retrieve(offline=True)
    newfile = later.CACHE / "notes.jsonl"
    expected = json.loads((later.CACHE/"manifest.json").read_text(encoding="utf8"))
    with newfile.open("rb") as src:
        assert hashlib.file_digest(src,"sha256").hexdigest() == expected["notes_sha256"]
    new = Replies(newfile)
    with (HERE / "ledger.tsv").open(encoding="utf8") as src:
        ids = {r["forum"] for r in csv.DictReader(src,delimiter="\t") if r["year"] == "2027"}
    numbers = {r["submission_number"] for r in new.remaining.values()}
    targets = ids | new.remaining.keys()
    assert len(ids) == expected["selected_forums"]
    for note in later.selected_notes(sorted(ids)):
        new.check(note)
    gaps.update(new.finish())
    import duckdb
    with duckdb.connect() as con:
        data = con.execute("SELECT forum_id, id, submission_number, reply_to FROM read_parquet(?)",
                           [str(later.ARCHIVE)])
        while rows := data.fetchmany(1024):
            for f, n, number, parent in rows:
                if f not in ids:
                    assert number not in numbers and parent not in targets, (f,n,number,parent)
    print("Absent referenced parent IDs",sum(map(len,gaps.values())), "in", len(gaps), "forums")
    for f in sorted(gaps):
        print(f, ", ".join(gaps[f]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",
                        help="Stream the original 2024–26 tar archive instead of its forum extract.")
    reconcile(parser.parse_args().full)
