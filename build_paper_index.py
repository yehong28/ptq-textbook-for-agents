"""Refresh the portable paper index from the conference workbook and ICLR export."""
import argparse
import csv
import json
import posixpath
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from lookup import ROOT, load, normalize, work_id
from written_papers import collect, preview
from conference_readings import add_conference_readings

TABLE_IDS = {
    "Reading list": "Paper ID", "By benchmark": "Paper ID", "Ratings": "Forum ID",
    "Research notes": "Paper ID", "Model audit": "Paper ID", "Candidate audit": "ID",
}


def workbook_tables(path):
    """Use the workbook's cached values, column addresses and hyperlink formulas."""
    with ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ["".join(t.text or "" for t in item.iterfind(".//{*}t"))
                       for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        for sheet in sheets:
            name = sheet.get("name")
            if name not in TABLE_IDS:
                continue
            target = targets[next(v for k, v in sheet.attrib.items() if k.endswith("}id"))]
            member = posixpath.join("xl", target) if not target.startswith("/") else target[1:]
            rows = ET.fromstring(book.read(member)).findall(".//{*}sheetData/{*}row")
            headers = {}
            records = []
            link_fields = set()
            for row in rows:
                number = int(row.get("r"))
                if number < 3:
                    continue
                record = {}
                for cell in row.findall("{*}c"):
                    column = re.match(r"[A-Z]+", cell.get("r"))[0]
                    value = cell.findtext("{*}v", "")
                    if cell.get("t") == "s" and value:
                        value = strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iterfind(".//{*}t"))
                    if number == 3:
                        if value:
                            headers[column] = value
                        continue
                    if column not in headers:
                        continue
                    field = headers[column]
                    if value:
                        record[field] = value
                    formula = cell.findtext("{*}f", "")
                    link = re.match(r'HYPERLINK\("((?:[^"]|"")*)"', formula, re.I)
                    if link:
                        key = field + " URL"
                        link_fields.add(key)
                        record[key] = link[1].replace('""', '"')
                if record:
                    if not record.get(TABLE_IDS[name]):
                        raise ValueError(f"{name} row {number} has no paper identifier")
                    records.append(record)
            yield name, [*headers.values(), *sorted(link_fields)], records


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        return reader.fieldnames, [{k: v for k, v in row.items() if v} for row in reader]


def build(workbook, metadata, literature):
    tables = {}
    by_id = defaultdict(dict)
    for name, fields, rows in workbook_tables(workbook):
        tables[name] = fields
        for row in rows:
            by_id[row[TABLE_IDS[name]]].setdefault(name, []).append(row)
    if set(tables) != set(TABLE_IDS):
        raise ValueError("Expected the six paper-level tabs of the conference workbook")
    tables["ICLR metadata"], rows = read_csv(metadata)
    for row in rows:
        by_id[row["forum_id"]]["ICLR metadata"] = [row]

    # Only identity-bearing fields can associate a chapter with a workbook row.
    # Links to prior work, baselines and benchmark evidence are never identity keys.
    urls = defaultdict(set)
    titles = defaultdict(set)
    for ident, sections in by_id.items():
        for section, fields in {
            "Reading list": ("Full title", "Paper URL"),
            "Research notes": ("OpenReview URL",),
            "Ratings": ("Preprint URL",),
            "Candidate audit": ("Proceedings title", "OpenReview URL", "Record URL"),
            "ICLR metadata": ("title", "forum_url", "preprint_url"),
        }.items():
            for row in sections.get(section, []):
                for field in fields:
                    value = row.get(field)
                    if value:
                        if "title" in field.lower():
                            titles[normalize(value)].add(ident)
                        else:
                            urls[work_id(value)].add(ident)
    tables["Literature catalog"], catalog = read_csv(literature)
    catalog_by_key = {work_id(r["url"]): r for r in catalog if r.get("url")}
    catalog_titles = {work_id(r["url"]): r["title"] for r in catalog if r.get("url")}
    tables["Chapter"] = ["Topic", "Section", "Paper", "Aliases", "Cue", "Index passage", "Source URL"]
    chapter_passages = []
    for entry in load():
        key = work_id(entry.url)
        matches = urls.get(key, set())
        title = catalog_titles.get(key, entry.name)
        if not matches:
            matches = titles.get(normalize(title), set())
        ident = key if key in by_id else next(iter(matches)) if len(matches) == 1 else "chapter:" + key
        row = {"Topic": entry.topic, "Section": entry.section, "Paper": entry.name,
               "Aliases": " / ".join(entry.aliases), "Cue": entry.cue,
               "Index passage": f"papers/{entry.topic}.md:{entry.line}", "Source URL": entry.url}
        by_id[ident].setdefault("Chapter", []).append(row)
        for _, label, url, passage in entry.facts:
            chapter_passages.append((ident, entry.topic, f"{passage}\n\n[{label}]({url})"))
        if key in catalog_by_key:
            sources = by_id[ident].setdefault("Literature catalog", [])
            if catalog_by_key[key] not in sources:
                sources.append(catalog_by_key[key])
    _, ledger = read_csv(ROOT / "reviews/readings/ledger.tsv", "\t")
    reading_paths = {r["forum"]: "reviews/readings/" + r["record"] for r in ledger
                     if r.get("record") and (ROOT / "reviews/readings" / r["record"]).is_file()}
    papers = []
    common_fields = ["Venue", "Year", "Type", "Authors", "Institutions", "Quantized part",
                     "Tested precision", "Models evaluated", "Reference model", "Params (B)",
                     "Bits per weight", "Benchmark group", "Primary benchmark", "Secondary benchmarks"]
    tables = {"Paper metadata": common_fields, **tables}
    for ident, sections in by_id.items():
        def first(name):
            return sections.get(name, [{}])[0]
        main, audit, iclr, chapter = map(first, ["Reading list", "Candidate audit", "ICLR metadata", "Chapter"])
        venue = main.get("Venue") or audit.get("Venue") or ("ICLR" if iclr else "")
        year = main.get("Year") or iclr.get("year") or audit.get("Year", "")
        common = {"Venue": venue, "Year": year,
                  "Authors": main.get("Authors") or iclr.get("authors") or audit.get("Authors")
                  or first("Literature catalog").get("authors", ""),
                  "Type": main.get("Type") or (iclr.get("scope") if iclr.get("scope") in
                                               {"Method", "Study", "Hybrid"} else "")}
        for column, export in {"Institutions": "institutions", "Quantized part": "target",
                               "Tested precision": "tested_format", "Models evaluated": "models",
                               "Reference model": "reference_model", "Params (B)": "params_b",
                               "Bits per weight": "weight_bits", "Benchmark group": "benchmark",
                               "Primary benchmark": "primary", "Secondary benchmarks": "secondary"}.items():
            common[column] = main.get(column) or iclr.get(export, "")
        sections["Paper metadata"] = [{k: v for k, v in common.items() if v}]
        title = (main.get("Full title") or iclr.get("title") or audit.get("Proceedings title")
                 or catalog_titles.get(work_id(chapter.get("Source URL", ""))) or chapter["Paper"])
        papers.append({"id": ident, "title": title, "label": main.get("Paper") or iclr.get("short_name")
                       or chapter.get("Paper") or title, "venue": venue,
                       "year": year, "url": main.get("Paper URL") or iclr.get("forum_url")
                       or audit.get("Record URL") or chapter.get("Source URL", ""),
                       "reading": reading_paths.get(ident, ""), "tables": sections})
    chapters = collect(papers, literature, urls, titles, chapter_passages)
    papers.sort(key=lambda p: (p["label"].casefold(), p["year"], p["id"]))
    return {"fields": tables, "chapters": chapters, "papers": papers}


def add_repository_readings(index):
    collection = ROOT / "implementations/collection"
    _, inventory = read_csv(collection / "papers.tsv", "\t")
    ids = {int(r["row"]): r["id"] for r in inventory}
    papers = {p["id"]: p for p in index["papers"]}
    labels = {"code": "Source code", "partial": "Partial implementation",
              "no-implementation": "No implementation found"}
    index["fields"]["Repository evidence"] = ["Coverage", "Repository", "Revision"]
    count = 0
    for path in sorted((collection / "code-readings").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            record = json.loads(line)
            paper = papers[record["id"]]
            if ids[record["row"]] != paper["id"] or "Repository evidence" in paper["tables"]:
                raise ValueError(f"Duplicate or mismatched repository reading in {path}: {record['id']}")
            repo, commit = record["repo"], record["revision"]
            url = f"https://github.com/{repo}"
            body = record["body"].strip()
            if not re.fullmatch("[a-f0-9]{40}", commit) or f"]({url}/blob/{commit}/" not in body:
                raise ValueError(f"Missing pinned source for {record['id']}")
            coverage = labels[record.get("status", "code")]
            paper["tables"]["Repository evidence"] = [
                {"Coverage": coverage, "Repository": repo, "Revision": commit}]
            notes = paper["writeups"]
            chapter_ids = next(n["chapters"] for n in notes if n["kind"] == "Conference paper reading")
            notes.insert(1, {"kind": "Repository reading", "body": body, "preview": preview(body),
                             "chapters": chapter_ids, "evidenceStatus": coverage,
                             "source": f"{url}/tree/{commit}"})
            count += 1
    return count


def add_walkthroughs(index):
    """Expose local paper-to-source chapters when built in the shared workspace."""
    manifest = ROOT.parent / "repository-walkthroughs" / "inventory.tsv"
    if not manifest.is_file():
        return 0
    papers = {p["id"]: p for p in index["papers"]}
    count = 0
    for row in read_csv(manifest, "\t")[1]:
        if row["depth"] != "source walkthrough":
            continue
        path = row["walkthrough"]
        paper = papers[row["id"]]
        if not re.fullmatch(r"(repository-walkthroughs|preview-eight-new-prompt)/[a-zA-Z0-9._-]+\.md", path):
            raise ValueError(f"Invalid local walkthrough path {path!r}")
        if not (ROOT.parent / path).is_file():
            raise FileNotFoundError(path)
        reference, = paper["tables"]["Repository evidence"]
        notes = paper["writeups"]
        if (reference["Revision"] != row["revision"] or reference["Repository"] != row["repo"]
                or any(n["kind"] == "Method walkthrough" for n in notes)):
            raise ValueError(f"Inconsistent walkthrough for {row['id']}")
        body = (ROOT.parent / path).read_text(encoding="utf-8-sig")
        if reference["Revision"] not in body:
            raise ValueError(f"Walkthrough has no matching revision for {row['id']}")
        chapters = next(n["chapters"] for n in notes if n["kind"] == "Repository reading")
        notes.insert(2, {"kind": "Method walkthrough", "source": "../" + path, "body": body,
                         "blobBase": f"https://github.com/{row['repo']}/blob/{row['revision']}/",
                         "preview": preview(body), "chapters": chapters})
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--literature", type=Path, default=ROOT.parent / "ptq/literature_index.csv")
    args = parser.parse_args()
    index = build(args.workbook, args.metadata, args.literature)
    coverage = add_conference_readings(index)
    print(f"{add_repository_readings(index)} repository readings")
    print(f"{add_walkthroughs(index)} source walkthroughs")
    from core_methods import attach
    attach(index)
    write_index(index)
    print(f"{len(index['papers'])} records in paper-index.html")
    print(dict(coverage))


def write_index(index):
    payload = json.dumps(index, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "paper-index.html.in").read_text(encoding="utf-8")
    vendor = ROOT / "vendor/katex-0.16.25"
    renderer = "/* KaTeX 0.16.25\n" + (vendor / "LICENSE").read_text("utf8") + "\n*/\n"
    renderer += (vendor / "katex.min.js").read_text("utf8")
    output = ROOT / "paper-index.html"
    output.write_text(template.replace("{{KATEX}}", renderer).replace("{{PAPER_DATA}}", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
