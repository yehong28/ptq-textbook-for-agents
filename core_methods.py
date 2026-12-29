"""Attach verified core-paper records to the offline reader and the two outlines.

Run python -B core_methods.py --refresh after editing catalog.tsv or a walkthrough.
Run without arguments to check the distributed copy without the research workspace.
"""
import argparse
from collections import Counter
import csv
from html import escape
import json
import os
from pathlib import Path
import re

from paper_filters import read_index
from written_papers import preview
from ptq.textbook import contents

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "ptq/repository-walkthroughs/core"
TRACE = {"Implementation", "Component", "Reproduction"}
LABELS = {
    "Implementation": "Repository walkthrough",
    "Component": "Partial implementation",
    "Reproduction": "Independent implementation",
    "Related code": "Related code comparison",
    "Baseline only": "Baseline comparison",
    "Paper only": "Paper only",
}


def catalog():
    with (CORE / "catalog.tsv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for k in ("key", "paper_id"):
        assert len({r[k] for r in rows}) == len(rows), k
    for r in rows:
        if r["category"] == "method":
            assert r["evidence"] in LABELS and (ROOT / r["source"]).is_file(), r
            if r["repository"]:
                assert re.fullmatch("[0-9a-f]{40}", r["revision"]), r
    return rows


def classified(paper):
    return paper['tables']['Paper metadata'][0].get('Type') == 'Method' and any(
        c.get('Section') == 'Core papers' for c in paper['tables'].get('Chapter', []))


def attach(data):
    papers = {p["id"]: p for p in data["papers"]}
    for row in catalog():
        if row["category"] != "method":
            continue
        paper = papers[row["paper_id"]]
        notes = paper["writeups"]
        path = row["source"]
        members = row["chapters"].split(",")
        assert all(c in data["chapters"] for c in members), row
        body = (ROOT / path).read_text(encoding="utf-8-sig")
        found = [n for n in notes if n.get("coreKey")==row["key"] or n["kind"]=="Method walkthrough"]
        assert len(found) <= 1, row
        if found:
            note = found[0]
            assert Path(note["source"]).name == Path(path).name
        else:
            note = {"chapters": []}
            notes.append(note)
        if "/core/" in path:
            note["preview"] = row["note"]
        note.update(kind="Method walkthrough" if row["evidence"] in TRACE else "Method analysis",
                    source=path, body=body, coreKey=row["key"], coreEvidence=row["evidence"],
                    classifiedCore=classified(paper))
        note.setdefault("preview", preview(body))
        note["chapters"] = list(dict.fromkeys([*note["chapters"], *members]))


def directory(rows, data):
    selected = [r for r in rows if r["category"]=="method"]
    counts = Counter(r["evidence"] for r in selected)
    both_books = [r for r in rows if any(c.startswith("I") for c in r["chapters"].split(","))]
    books = sum(r["category"]=="method" for r in both_books)
    out = ["# Core methods in the textbook", "",
           "[Book I](../../textbook/post-training/README.md) · [Book II](../../textbook/qat-finetuning/README.md) · [Conference walkthroughs](../README.md) · [Downloadable catalog](catalog.tsv)", "",
           f"The 23 chapter outlines name {len(both_books)} distinct core papers. Of these, {books} introduce a method or algorithm. The topic guides add {len(selected)-books} more methods. The {len(selected)} entries below include quantization, adaptation, training and decoding algorithms. Papers whose primary contribution is a comparative study are listed separately. Each work counts once across chapters and publication versions.", "",
           "Use the paper links in the tables to read the Markdown directly on GitHub. In the downloaded reader, choose **Core method walkthroughs**. The chapter names beside each entry refer to the two book outlines and the topic guides.", "",
           "| Evidence | Papers | What the link establishes |", "|---|---:|---|"]
    explanations = {
        "Implementation": "Follows the method through a pinned implementation. Some commands have documented blockers.",
        "Component": "Traces the available part of the method. Remaining steps come from the manuscript.",
        "Reproduction": "Follows an independent implementation. Author equivalence remains open.",
        "Related code": "Checks specific operations in related software. The paper’s full method remains unverified.",
        "Baseline only": "Shows where the paper changes a verified comparator. Its own implementation remains unverified.",
        "Paper only": "Describes the main-body algorithm and states what could not be checked in source.",
    }
    for k, meaning in explanations.items():
        out.append(f"| {k} | {counts[k]} | {meaning} |")
    out += ["", "Verification covers the cited source and the arithmetic described in each entry. No model runs or benchmark reproductions are implied. A repository entry can overlap the conference collection. Counts from the two directories cannot be added.", ""]
    ids = {p["id"] for p in data["papers"] if classified(p)}
    out += ["## Exact catalog filter", "",
            f"These {len(ids)} entries have both **Chapter → Section = Core papers** and **Paper metadata → Type = Method**. In the offline reader, choose **Core papers tagged Method**. The longer lists below also include algorithms from the book outlines and topic guides with other or missing metadata.", "",
            " · ".join(f'[{r["title"]}]({os.path.relpath(ROOT/r["source"], CORE).replace(os.sep,"/")}) ({r["evidence"]})'
                       for r in selected if r["paper_id"] in ids), ""]
    groups = [("Post-training quantization", "I."), ("Training and fine-tuning", "II."),
              ("Additional methods from the topic guides", "agent/"), ("Comparative studies", "study")]
    for title, prefix in groups:
        out.extend(["## "+title, "", "| Paper | Chapters | Evidence | What to check |", "|---|---|---|---|"])
        for row in rows:
            if row["category"]=="study":
                if prefix!="study":
                    continue
            elif not row["chapters"].startswith(prefix):
                continue
            link = os.path.relpath(ROOT / row["source"], CORE).replace(os.sep,"/") if row["source"] else row["paper_url"]
            locations = row["chapters"].replace("agent/","").replace(",",", ")
            note = row["note"].replace("|",r"\|")
            out.append(f'| [{row["title"]}]({link}) | {locations} | {row["evidence"]} | {note} |')
        out.append("")
    return "\n".join(out)


def update_books(rows, refresh):
    by_key = {r["key"]:r for r in rows}
    seen = set()
    for book in contents.BOOKS:
        for f in sorted((contents.HERE/book[0]).glob("[0-9][0-9]-*.md")):
            old = f.read_text("utf8")
            head, rest = old.split("\n## Core\n", 1)
            main, rest = rest.split("\n## Methods\n", 1)
            def item(m):
                key = contents.identifier(m[1])
                seen.add(key)
                row = by_key[key]
                line = re.sub(r" · \[[^\]]+\]\(\.\./\.\./(?:repository-walkthroughs|preview-eight-new-prompt)/[^)]+\.md\)$","",m[0])
                if row["category"]!="method":
                    return line
                label = LABELS[row["evidence"]]
                href = os.path.relpath(ROOT/row["source"], f.parent).replace(os.sep, "/")
                return f"{line} · [{label}]({href})"
            main = re.sub(r"^- \[[^\]]+\]\((https://[^)]+)\) — .+$", item, main, flags=re.M)
            new = head+"\n## Core\n"+main+"\n## Methods\n"+rest
            if new!=old:
                assert refresh, f
                f.write_text(new,encoding="utf8",newline="\n")
    assert seen=={r["key"] for r in rows if r["chapters"].startswith("I")}, "Unmapped book paper"
    books = [contents.read_book(d) for d in contents.BOOKS]
    indices = [contents.all_sources(b) for b in books]
    both = set(indices[0]) & set(indices[1])
    for i, b in enumerate(books):
        other = books[1-i]
        cross = {k:[dict(n=c["n"],name=c["title"],body=t["body"],kind=t["kind"])
                    for c,t in indices[1-i][k]] for k in sorted(both)}
        data = dict(**b, info=contents.summary(b)[0], shared=cross,
                    other=other["folder"], otherTitle=other["title"])
        tpl = contents.render_template("contents.html.in")
        html = tpl.replace("@TITLE@",escape(b["title"])).replace("@BOOK@",json.dumps(data,ensure_ascii=False).replace("</","<\\/"))
        f = contents.OUT / (b["folder"]+".html")
        if refresh:
            f.write_text(html,encoding="utf8",newline="\n")
        assert f.read_text("utf8")==html, f
    print(len(seen), "distinct core papers in the two books")


def main(refresh):
    rows = catalog()
    data = read_index()
    if refresh:
        from build_paper_index import write_index
        attach(data)
        write_index(data)
        (CORE/"README.md").write_text(directory(rows, data),encoding="utf8",newline="\n")
    assert (CORE/"README.md").read_text("utf8")==directory(rows, data)
    update_books(rows, refresh)
    entries = {n["coreKey"]:(p,n) for p in data["papers"] for n in p["writeups"] if n.get("coreKey")}
    assert set(entries)=={r["key"] for r in rows if r["category"]=="method"}
    for r in rows:
        if r["category"]=="study":
            continue
        p,n=entries[r["key"]]
        assert p["id"]==r["paper_id"] and n["source"]==r["source"]
        assert n["body"]==(ROOT/n["source"]).read_text("utf-8-sig")
        assert n["coreEvidence"]==r["evidence"] and set(r["chapters"].split(","))<=set(n["chapters"])
        if r['revision']:
            assert r["revision"] in n["body"], r
    marked = [p for p in data['papers'] if classified(p)]
    assert {p['id'] for p in marked} == {p['id'] for p,n in entries.values() if n["classifiedCore"]}
    print(len(marked),"topic-guide core papers explicitly classified Method")
    print(len(entries),"core methods",Counter(n["coreEvidence"] for _,n in entries.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    main(parser.parse_args().refresh)
