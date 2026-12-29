"""Trace long exact passages from official reports into same-forum chair notes."""
from collections import Counter, defaultdict
import argparse
import csv
import json
import re
from ledger import HERE, WORK
from overlap import tabular, N

def fields(note, names=None):
    for name, raw in note["content"].items():
        if names is not None and name not in names:
            continue
        words = re.findall(r"[\w'-]+",str(raw).casefold())
        if len(words) >= N:
            yield name, words

def matches(left, right):
    index = defaultdict(list)
    for i in range(len(left)-N+1):
        index[tuple(left[i:i+N])].append(i)
    for j in range(len(right)-N+1):
        for i in index.get(tuple(right[j:j+N]), []):
            if i*j and left[i-1]==right[j-1]:
                continue
            n = N
            while i+n<len(left) and j+n<len(right) and left[i+n]==right[j+n]:
                n += 1
            yield n, i, j

def main(work, refresh):
    with (HERE/"ledger.tsv").open(encoding="utf8") as f:
        queue = {row["forum"]:row for row in csv.DictReader(f,delimiter="\t")}
    reviews = defaultdict(list)
    chairs = []
    for cycle in ("early","2027"):
        with (work/"tmp/ptq_reviews"/cycle/"notes.jsonl").open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                if r["kind"]=="meta":
                    chairs.append(r)
                elif r["kind"]=="review":
                    reviews[r["forum_id"]].append(r)
    names = {"summary","paper_summary","strengths","critical_strengths","weaknesses","critical_weaknesses","questions","questions_for_authors"}
    hits = []
    for chair in chairs:
        forum, mid = chair["forum_id"], chair["note_id"]
        row = queue[forum]
        for col, right in fields(chair):
            for review in reviews[forum]:
                for name, left in fields(review,names):
                    result = max(matches(left,right),default=None)
                    if not result:
                        continue
                    n,i,j = result
                    rid = review["note_id"]
                    links=[f"https://openreview.net/forum?id={forum}&noteId={nid}" for nid in (rid,mid)]
                    hits.append([int(row["row"]),row["year"],row["decision"],forum,rid,mid,name,col,
                                 n,i+1,j+1,len(left),len(right),*links])
    cols = "row year decision forum review chair review_field chair_field longest_run first_review_token first_chair_token review_tokens chair_tokens review_link chair_link".split()
    tabular("chair-overlap.tsv",[cols]+sorted(hits),refresh)
    print(len(chairs),"chair notes,",len({r["forum_id"] for r in chairs}),"forums")
    for cycle in ("all","2027","2026","2025","2024"):
        for dec in ("all","Reject"):
            ids = {r["note_id"] for r in chairs if cycle in ("all",queue[r["forum_id"]]["year"]) and
                   dec in ("all",queue[r["forum_id"]]["decision"])}
            h = [r for r in hits if r[5] in ids]
            print(cycle,dec,len(ids),"chairs,",len({r[5] for r in h}),"with matches,",
                  len({r[5] for r in h if "summary" not in r[6]}),"outside reviewer summary,",
                  len({r[5] for r in h if r[8]==r[12]}),"full chair field")
    print("field pairs",Counter((r[6],r[7]) for r in hits))
if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=type(WORK),default=WORK)
    ap.add_argument("--refresh",action="store_true")
    args = ap.parse_args()
    main(args.workspace, args.refresh)
