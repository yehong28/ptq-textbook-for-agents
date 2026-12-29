"""Screen arXiv-shaped references in all official reports. No authorship inference."""
import argparse
from collections import Counter
import csv
import json
import re
from ledger import HERE, WORK
from overlap import tabular

ID = re.compile(r"(?<!\d)((?:1[0-9]|2[0-9])(?:0[1-9]|1[012])\.\d{4,5})(?!\d)")
STOP = set("a for the and on by of in to or with from via at an as is".split())

def words(s):
    return set(re.findall("[a-z]+", s.lower())) - STOP

def compact(s):
    return re.sub("[^a-z0-9]+", "", s.lower())

def label(aid, title, window, full):
    key = compact(title)
    if key and key in compact(window):
        return "local"
    if key and key in compact(full):
        return "elsewhere"
    if len(words(title) & words(window)) > .75 * max(1, len(words(title))):
        return "similar"
    if re.search(r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/" + re.escape(aid), window):
        return "link"
    return "inspect"

def index(name, key):
    with (HERE/name).open(encoding="utf8") as f:
        return {row[key]:row for row in csv.DictReader(f,delimiter="\t")}

def main(work, refresh):
    queue = index("ledger.tsv", "forum")
    titles = index("arxiv-titles.tsv","id")
    hits = []
    reviewed = set()
    for cycle in ("early","2027"):
        with (work/"tmp/ptq_reviews"/cycle/"notes.jsonl").open(encoding="utf8") as f:
            for line in f:
                note = json.loads(line)
                if note["kind"] != "review":
                    continue
                forum, nid = note["forum_id"], note["note_id"]
                reviewed.add(nid)
                row = queue[forum]
                full = "\n".join(map(str, note["content"].values()))
                for j,match in enumerate(ID.finditer(full),1):
                    aid = match[1]
                    rec = titles[aid]
                    window = full[max(0,match.start()-118):match.end()+80]
                    hits.append([int(row["row"]),row["year"],row["decision"],forum,nid,j,aid,
                                 label(aid,rec["title"],window,full),rec["title"],rec["url"],f"https://openreview.net/forum?id={forum}&noteId={nid}"])
    if len(reviewed) != 6862 or set(titles) != {h[6] for h in hits}:
        raise ValueError("Inspect changes to corpus or metadata")
    cols = "row year decision forum review occurrence id match indexed_title target review_link".split()
    tabular("references.tsv", [cols]+sorted(hits), refresh)
    for name, rows in (("all",hits),("rejected",[h for h in hits if h[2]=="Reject"]),
                       ("2027 rejected",[h for h in hits if h[1:3]==["2027","Reject"]])):
        print(name, len(rows),"occurrences,",len({h[6] for h in rows}),"IDs,",
              len({h[4] for h in rows}),"reviews,",len({h[3] for h in rows}),"papers,",Counter(h[7] for h in rows))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=type(WORK), default=WORK)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    main(args.workspace, args.refresh)
