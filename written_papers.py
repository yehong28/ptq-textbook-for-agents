"""Collect the existing write-ups and their editorial chapter assignments."""
import csv
import re
from collections import defaultdict
from lookup import ROOT, normalize, work_id


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def preview(text):
    # Prefer the authors of the notes' explanatory prose to the bibliographic preamble.
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if block.startswith(("#", "|", "Coverage", "Source:", ">")) or not block:
            continue
        # Count whole formulas as tokens so truncation never drops a closing delimiter.
        # Protect multiplication signs and literal code from the Markdown cleanup too.
        spans = []
        def protect(match):
            spans.append(match[0])
            return f"\ue000{len(spans)-1}\ue001"
        line = re.sub(r"(?<!\\)\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\(.+?\\\)"
                      r"|(?<!\\)\$(?!\s)(?:\\.|[^\\\n$])+?(?<!\s)\$|`[^`\n]+`", protect, block)
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"[*`]", "", line)
        if line.startswith(("- ", "PDF:", "Paper ID:", "ICLR ", "ICML ", "NeurIPS ")) or len(line.split()) < 14:
            continue
        words = line.split()
        excerpt = " ".join(words[:62]) + (" …" if len(words) > 62 else "")
        return re.sub(r"\ue000(\d+)\ue001", lambda m: spans[int(m[1])], excerpt)
    return ""


def collect(papers, literature, urls, titles, chapter_passages):
    by_id = {p["id"]: p for p in papers}
    chapters = {}
    notes = defaultdict(list)
    for path in sorted((ROOT / "core").glob("*.md")):
        chapters["agent/" + path.stem] = ["For-AI textbook", path.read_text("utf8").splitlines()[0][2:]]
    def add(ident, kind, text, source, assigned):
        notes[ident].append({"kind": kind, "body": text, "source": source, "preview": preview(text),
                             "chapters": list(dict.fromkeys(assigned)) or ["unassigned"]})

    identifiers = {}
    for p in papers:
        for c in p["tables"].get("Chapter", []):
            identifiers[work_id(c["Source URL"])] = p["id"]
    for row in rows(literature):
        key = work_id(row["url"])
        ident = identifiers.get(key)
        if not ident:
            # Catalog notes outside the chapter lists can still have a verified forum identity.
            forum = work_id(row.get("review_forum", ""))
            matches = urls.get(key) or titles.get(normalize(row["title"]), set())
            ident = forum if forum in by_id else next(iter(matches)) if len(matches) == 1 else "literature:" + key
        identifiers[key] = ident
        if ident not in by_id:
            paper = {"id": ident, "title": row["title"], "label": row["short_name"] or row["title"],
                     "venue": "", "year": "", "url": row["url"], "reading": "",
                     "tables": {"Paper metadata": [{"Authors": row.get("authors", "")}],
                                "Literature catalog": [row]}}
            papers.append(paper)
            by_id[ident] = paper
        path = literature.parent / row["notes_file"]
        add(ident, "Paper notes", path.read_text("utf8"), "../ptq/" + row["notes_file"],
            ["agent/" + c["Topic"] for c in by_id[ident]["tables"].get("Chapter", [])])

    lessons = {r["forum"]: r["topic"] for r in rows(ROOT / "reviews/readings/lessons.tsv", "\t")}
    for topic in dict.fromkeys(lessons.values()):
        chapters["review/" + topic] = ["Research judgment", (ROOT / "reviews" / (topic + ".md")).read_text("utf8").splitlines()[0][2:]]
    for p in papers:
        if not p["reading"]:
            continue
        assigned = ["agent/" + c["Topic"] for c in p["tables"].get("Chapter", [])]
        if p["id"] in lessons:
            assigned.append("review/" + lessons[p["id"]])
        add(p["id"], "Paper and review reading", (ROOT / p["reading"]).read_text("utf8"), p["reading"], assigned)

    book = literature.parent / "textbook"
    conference = book / "main-conference"
    section_ids = {r["section"]: r["forum_id"] for r in rows(conference / "coverage.csv")}
    consumed = set()
    for prefix, group, folder in [("I", "Book I · Post-training", book / "post-training"),
                                  ("II", "Book II · Training and fine-tuning", book / "qat-finetuning"),
                                  ("A", "Appendix", conference / "appendix")]:
        for path in sorted(folder.glob("[0-9][0-9]*.md")):
            content = path.read_text("utf8")
            n = int(path.name[:2])
            chapter = f"{prefix}.{n}"
            chapters[chapter] = [group, str(n) + ". " + content.splitlines()[0][2:]]
            if prefix != "A":
                content = content.split("<!-- CONFERENCE CHAPTERS -->", 1)[1].split("<!-- END CONFERENCE CHAPTERS -->", 1)[0]
            headings = list(re.finditer(r"^#### ([IA]+\.\d+\.\d+)\s+[^\n]+$", content, re.M))
            for i, heading in enumerate(headings):
                ident = section_ids[heading[1]]
                if ident not in by_id or ident in consumed:
                    raise ValueError(f"Unexpected conference write-up {ident}")
                end = headings[i+1].start() if i+1 < len(headings) else len(content)
                text = content[heading.start():end].strip()
                add(ident, "Conference paper reading", text, "../output/main-conference.html#paper-" + ident,
                    [chapter, *["agent/" + c["Topic"] for c in by_id[ident]["tables"].get("Chapter", [])]])
                consumed.add(ident)
        if prefix == "A":
            continue
        for row in rows(folder / "sources.csv"):
            key = work_id(row["URL"])
            matches = urls.get(key, set())
            ident = identifiers.get(key) or (key if key in by_id else next(iter(matches)) if len(matches) == 1 else "source:" + key)
            if ident not in by_id:
                paper = {"id": ident, "title": row["Source"], "label": row["Source"], "url": row["URL"],
                         "venue": "", "year": "", "reading": "", "tables": {"Paper metadata": [{}]}}
                by_id[ident] = paper
                papers.append(paper)
            identifiers[key] = ident
            chapter = prefix + "." + row["Chapter"]
            for note in notes[ident]:
                if note["kind"] == "Paper notes":
                    note["chapters"] = list(dict.fromkeys([c for c in note["chapters"] if c != "unassigned"] + [chapter]))
            add(ident, "Chapter entry", row["Contribution"], row["URL"],
                [chapter, *["agent/" + c["Topic"] for c in by_id[ident]["tables"].get("Chapter", [])]])
    if consumed != set(section_ids.values()):
        raise ValueError("Conference chapter readings differ from the section inventory")
    for ident, topic, passage in chapter_passages:
        add(ident, "Chapter evidence", passage, "core/" + topic + ".md", ["agent/" + topic])
    chapters["unassigned"] = ["Other write-ups", "No assigned chapter"]
    for p in papers:
        p["writeups"] = notes.get(p["id"], [])
    return chapters
