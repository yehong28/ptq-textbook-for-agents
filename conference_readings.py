"""Add the editorial readings to the complete index, keyed by submission or paper ID."""
import csv
import json
import re
from collections import Counter
from urllib.parse import urlsplit

from lookup import ROOT
from written_papers import preview


LABELS = {"source-backed": "Source-backed reading", "partial": "Partial source evidence",
          "insufficient": "Insufficient source evidence", "bibliographic": "Bibliographic record only"}


def saved_manuscript_reading(paper, ledger, lesson):
    """Present the paper-specific analysis from its signed-off reading record.

    Keep section boundaries. Author replies and editorial inferences must never
    become manuscript results just because they contain a number or table link.
    """
    note = next(n for n in paper["writeups"] if n["kind"] == "Paper and review reading")
    content = note["body"].partition("\n## Reviewer evidence")[0]
    content = re.sub(r"<!--.*?-->", "", content, flags=re.S).strip()
    parts = re.split(r"^## (.+)$", content, flags=re.M)
    introduction = parts[0].splitlines()[1:]
    scope = next((line for line in introduction if line.startswith("Coverage")), "")
    after_title = [line for line in introduction if not line.startswith("Coverage")]
    preamble = "\n".join(after_title).strip()
    # Records written without section headings start with a source line,
    # followed by paragraphs that already distinguish the paper and discussion.
    first, blank, rest = preamble.partition("\n\n")
    intro = rest.strip() if blank and ("http" in first or first.startswith("ICLR")) else ""
    sections = [(title.strip(), body.strip()) for title, body in zip(parts[1::2], parts[2::2])]
    material = []
    if intro:
        material.append("##### What the paper studies and what the evidence shows\n\n" + intro)
    if sections:
        # Include the manuscript exposition up to the discussion. The source
        # record sometimes spreads the design and results over several sections.
        for title, body in sections:
            if material and (re.search(r"review|rebuttal|objection|chair|discussion", title, re.I)
                             or title == sections[-1][0]):
                break
            material.append(f"##### {title}\n\n{body}")
    if not material:
        raise ValueError(f"No paper exposition found in {note['source']}")
    if lesson:
        material.append("##### Our interpretation of the idea\n\n" + lesson)
    elif len(sections) > 1 and not re.search(r"review|rebuttal|discussion", sections[-1][0], re.I):
        title, body = sections[-1]
        material.append(f"##### {title}\n\n{body}")
    url = f"https://openreview.net/pdf?id={paper['id']}"
    checked = f"[Submission manuscript]({url}) · [OpenReview forum](https://openreview.net/forum?id={paper['id']})"
    if scope:
        checked += "\n\n" + scope.removeprefix("Coverage").lstrip(" |")
    if ledger["status"] != "complete":
        checked += "\n\nThe reading ledger flags this submission for " + ledger["source"] + "."
    material.append("##### Evidence checked\n\n" + checked)
    return {"id": paper["id"], "status": "source-backed" if ledger["status"] == "complete" else "partial",
            "evidence": "Saved manuscript and discussion reading", "source": url,
            "bodySource": note["source"], "body": "\n\n".join(material)}


def add_conference_readings(index):
    papers = {p["id"]: p for p in index["papers"]}
    if len(papers) != len(index["papers"]):
        raise ValueError("Duplicate paper identity in full collection")
    existing = {key for key, p in papers.items()
                if any(n["kind"] == "Conference paper reading" for n in p["writeups"])}
    records = {}
    for path in sorted((ROOT / "conference-readings").glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text("utf8").splitlines(), 1):
            row = json.loads(line)
            key = row["id"]
            if key not in papers or key in records or key in existing:
                raise ValueError(f"Conflicting reading identity at {path.name}:{line_no}: {key}")
            if row["status"] not in LABELS or not row["body"].strip():
                raise ValueError(f"Invalid reading at {path.name}:{line_no}")
            url = urlsplit(row["source"])
            if url.scheme not in ("https", "http") or not url.netloc:
                raise ValueError(f"Missing paper source link at {path.name}:{line_no}")
            records[key] = row
    with (ROOT / "reviews/readings/ledger.tsv").open(encoding="utf8", newline="") as stream:
        ledger = {r["forum"]: r for r in csv.DictReader(stream, delimiter="\t")}
    with (ROOT / "reviews/readings/lessons.tsv").open(encoding="utf8", newline="") as stream:
        lessons = {r["forum"]: r["lesson"] for r in csv.DictReader(stream, delimiter="\t")}
    for key, paper in papers.items():
        if key not in existing and key not in records and paper["reading"]:
            records[key] = saved_manuscript_reading(paper, ledger[key], lessons.get(key, ""))
    missing = papers.keys() - existing - records.keys()
    if missing:
        raise ValueError(f"{len(missing)} records lack an accounted-for reading, including {min(missing)}")
    index["fields"]["Reading evidence"] = ["Status", "Evidence basis", "Source"]
    for key, p in papers.items():
        if key in existing:
            note = next(n for n in p["writeups"] if n["kind"] == "Conference paper reading")
            status = "Source-backed reading"
            basis = "Existing conference chapter reading"
            source = p["url"] or note["source"]
        else:
            r = records[key]
            status, source = LABELS[r["status"]], r["source"]
            basis = r.get("evidence") or status
            chapters = list(dict.fromkeys(c for n in p["writeups"] for c in n["chapters"]
                                          if c != "unassigned"))
            chapters.extend(c for c in ["agent/" + n["Topic"] for n in p["tables"].get("Chapter", [])]
                            if c not in chapters)
            excerpt = preview(r["body"])
            if not excerpt:
                # Very short evidence notices and excerpt-based readings may open with a citation.
                lines = (line.strip().removeprefix("> ") for line in r["body"].splitlines())
                excerpt = next((line for line in lines if line and not line.startswith(("#", "[", "**"))), status)
            p["writeups"].insert(0, {"kind": "Conference paper reading", "body": r["body"],
                                      "source": source, "preview": excerpt,
                                      **({"bodySource": r["bodySource"]} if "bodySource" in r else {}),
                                      "chapters": chapters or ["unassigned"], "evidenceStatus": status})
        p["tables"]["Reading evidence"] = [{"Status": status, "Evidence basis": basis, "Source": source}]
    return Counter(p["tables"]["Reading evidence"][0]["Status"] for p in papers.values())
