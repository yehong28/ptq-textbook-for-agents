"""Find literal overlap in archived official reports. No authorship inference."""
import argparse
import csv
import io
import json
import re
from collections import defaultdict, Counter
from itertools import combinations
from ledger import HERE, WORK

# Manual reading of the shared passages. Tags apply to the passage only.
TAGS = {
    "bibliography": """233-632 364-966 52-872 1033-1828 49-168 1265-1653
    1249-1288 1064-1533 1053-1861 1143-1189 1197-1604""",
    "review form": "952-1828 952-1916 1828-1916",
    "generic assessment": "1079-1084 1073-1655 934-1002 1855-1901",
    "shared background": "1295-1654 1304-1659",
    "benchmark request": "1835-1891",
    "comparison request": "1075-1783",
    "process disclosure": "489-1736",
    "identical summary": "859-859",
    "same report text": "619-1359"
}
LABEL = {pair: key for key, pairs in TAGS.items() for pair in pairs.split()}
N = 30

def tabular(filename, rows, refresh):
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", lineterminator="\n").writerows(rows)
    path = HERE / filename
    if refresh:
        path.write_text(buf.getvalue(), encoding="utf8")
    if path.read_text(encoding="utf8") != buf.getvalue():
        raise ValueError("Inspect the changed pairs and refresh " + filename)

def review_fields(work, queue):
    result = []
    columns = ("summary", "strengths", "weaknesses", "questions")
    newer = ("paper_summary", "critical_strengths", "critical_weaknesses", "questions_for_authors")
    ids = set()
    for cycle in ["early","2027"]:
        with (work/"tmp/ptq_reviews"/cycle/"notes.jsonl").open(encoding="utf8") as src:
            for line in src:
                row = json.loads(line)
                if row["kind"] != "review":
                    continue
                f, note, data = row["forum_id"], row["note_id"], row["content"]
                ids.add(note)
                for old, new in zip(columns, newer):
                    raw = data.get(new, data.get(old, "")) or ""
                    words = re.findall(r"[\w'-]+", raw.casefold())
                    if len(words) >= N:
                        result.append(((int(queue[f]["row"]), f, note), old, raw, words))
    if len(ids) != 6862:
        raise ValueError("Unexpected official review count")
    return sorted(result)

def pairs(fields):
    # Store only a packed location per window. Verify every match by equality.
    lookup = {}
    runs = defaultdict(dict)
    for i, (who, col, raw, words) in enumerate(fields):
        if len(words) >= 1 << 20:
            raise ValueError("Unexpected field size")
        for start in range(len(words)-N+1):
            key = hash(tuple(words[start:start+N]))
            prev = lookup.get(key)
            current = (i << 20) + start
            lookup[key] = current
            if prev is None:
                continue
            ptrs = prev if isinstance(prev, list) else [prev]
            for ptr in ptrs:
                j, pos = divmod(ptr, 1 << 20)
                other, field, value, seq = fields[j]
                if other == who or words[start:start+N] != seq[pos:pos+N]:
                    continue
                if pos and start and seq[pos-1] == words[start-1]:
                    continue
                n = N
                while start+n < len(words) and pos+n < len(seq) and words[start+n] == seq[pos+n]:
                    n += 1
                same = len(raw) if value == raw else 0
                hits = runs[other,who]
                column = field if col == field else field+"/"+col
                hits[column] = max(hits.get(column, (0,0)), (n,same))
            ptrs.append(current)
            lookup[key] = ptrs
    return runs

def main(work, refresh):
    with (HERE/"ledger.tsv").open(encoding="utf8") as src:
        queue = {r["forum"]:r for r in csv.DictReader(src, delimiter="\t")}
    by_title = defaultdict(list)
    for r in queue.values():
        by_title[re.sub("[^a-z0-9]", "", r["title"].lower())].append(r)
    titles = [["row_1","row_2","year_1","year_2","decision_1","decision_2","forum_1","forum_2","title"]]
    for group in by_title.values():
        for a,b in combinations(sorted(group, key=lambda r:r["year"]),2):
            if a["year"] != b["year"] and "Reject" in (a["decision"],b["decision"]):
                titles.append([r[k] for k in ("row","year","decision","forum") for r in (a,b)] + [a["title"]])
    tabular("same-title.tsv", titles, refresh)
    runs = pairs(review_fields(work, queue))
    result = [["row_1","row_2","year_1","year_2","review_1","review_2","shared_passage","field","longest_run","identical_field_chars","link_1","link_2"]]
    kinds = Counter()
    for (a,b), fields in sorted(runs.items()):
        tag = LABEL.get(f"{a[0]}-{b[0]}")
        if (a[0],b[0]) == (1544,1812):
            tag = "benchmark request" if a[2] == "KcKVjHebNl" else "bibliography"
        if not tag:
            raise ValueError(("Check new shared passage", a, b, fields))
        kinds[tag] += 1
        for field,(n,same) in sorted(fields.items()):
            links = [f"https://openreview.net/forum?id={f}&noteId={note}" for _,f,note in (a,b)]
            result.append([a[0],b[0],queue[a[1]]["year"],queue[b[1]]["year"],a[2],b[2],tag,field,n,same or "",*links])
    tabular("overlap.tsv",result,refresh)
    print(len(titles)-1,"cross-year title pairs with a rejection,",len(runs),"review pairs,",dict(kinds))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=type(WORK),default=WORK)
    ap.add_argument("--refresh",action="store_true")
    args = ap.parse_args()
    main(args.workspace, args.refresh)
