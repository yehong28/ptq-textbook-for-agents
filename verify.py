"""Check Markdown routes, claim locators and retrieval. Add --numerics for NumPy probes."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

from lookup import ARXIV, CLAIM, PAPER, ROOT, load, search, work_id, source_index, source_hits
from reviews.audit import check as check_review_sources
from paper_filters import read_index, filter_papers, parse_filters


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_paper_filters(entries):
    index = read_index()
    papers = index["papers"]
    for paper in papers:
        readings = [note for note in paper["writeups"] if note["kind"] == "Conference paper reading"]
        require(len(readings) == 1, "Expected one conference reading or evidence notice for " + paper["id"])
        require(len(paper["tables"].get("Reading evidence", [])) == 1,
                "Missing reading status for " + paper["id"])
    actual = Counter(r["Index passage"] for p in papers for r in p["tables"].get("Chapter", []))
    expected = Counter(f"papers/{e.topic}.md:{e.line}" for e in entries)
    require(actual == expected, "Refresh the paper index after changing chapter placements")
    conditions = ["By benchmark.Benchmark or metric=GSM8K", "By benchmark.Role=Primary"]
    matched = filter_papers(papers, parse_filters(conditions, index["fields"]), "", "all", None)
    expected_ids = {p["id"] for p in papers if any(r.get("Benchmark or metric") == "GSM8K"
                    and r.get("Role") == "Primary" for r in p["tables"].get("By benchmark", []))}
    require(expected_ids and {p["id"] for p in matched} == expected_ids,
            "Benchmark and role must refer to the same source row")
    require(all(note["body"].strip() and note["source"] and note["chapters"]
                and set(note["chapters"]) <= index["chapters"].keys()
                for p in papers for note in p["writeups"]), "Write-up lacks a valid chapter, text or source")
    subset = list(filter_papers(papers, parse_filters(["Venue=ICML"], index["fields"]),
                                "", "writeups", None, "I.1"))
    require(subset and all(p["writeups"] and all("I.1" in n["chapters"] for n in p["writeups"])
                           for p in subset), "Wrong chapter passages returned")


def verify_implementations(entries, works):
    folder = ROOT / "implementations"
    traces = folder / "traces"
    records = source_index()
    by_key = {row["key"]: row for row in records}
    require(len(records) == len(by_key) == len({r["origin"] for r in records}),
            "Duplicate source keys or repositories")
    require(set(by_key) == {f.stem for f in traces.glob("*.md")}, "Unindexed trace or missing file")
    guide = (folder / "README.md").read_text(encoding="utf-8")
    urls, files, counts = set(), set(), Counter()
    for path in traces.rglob("*.md"):
        body = path.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", body):
            if link.startswith("https://github.com/"):
                match = re.fullmatch(r"(https://github.com/[^/]+/[^/]+)/blob/([a-f0-9]{40})/([^#]+)#L(\d+)(?:-L(\d+))?", link)
                require(match and int(match[5] or match[4]) >= int(match[4]) > 0, f"Invalid source pin {link}")
                require(any(r["origin"] == match[1] and r["commit"] == match[2] for r in records),
                        f"Unknown revision {link}")
                urls.add(link)
                files.add((match[1], match[3]))
                counts[path.stem] += 1
            elif link.startswith("https://"):
                if ARXIV.fullmatch(link):
                    require(ARXIV.fullmatch(link)[2] and work_id(link) in works, "Unknown manuscript " + link)
                else:
                    require(re.fullmatch(r"https://openreview\.net/(?:forum\?id=[\w-]+(?:&noteId=[\w-]+)?|pdf\?id=[\w-]+#page=[1-9]\d*)", link),
                            "Unexpected external reference " + link)
            else:
                target = (path.parent / link).resolve()
                require(target.is_relative_to(ROOT) and target.is_file(), f"Missing target {path}: {link}")
                require(target.name in {p.name for p in target.parent.iterdir()}, str(target))
    for key, row in by_key.items():
        trace = (traces / (key + ".md")).read_text(encoding="utf-8")
        chapter = (folder / (row["chapter"] + ".md")).read_text(encoding="utf-8")
        require(row["commit"] in trace and work_id(row["paper"]) in works and row["paper"] in trace,
                "Missing paper or source revision for " + key)
        require(counts[key] == int(row["ranges"]) >= 5, "Source count differs for " + key)
        require(all(f"](traces/{key}.md)" in s for s in (guide, chapter)), "Missing route to " + key)
        require(f"](../checks/{row['probe']}.py)" in trace, "Missing probe link for " + key)
        require(source_hits(entries, key)[0][0]["key"] == key, "Source lookup failed for " + key)
    require({r[0]["key"] for r in source_hits(entries, "QServe")} == {"omniserve", "deepcompressor"},
            "Missing producer or consumer for QServe")
    require(any(r[0]["key"] == "SliM-LLM" for r in source_hits(entries, "dead columns")),
            "Missing passage match")
    require(not source_hits(entries, "nonexistent-repository-12345678"), "Unexpected source match")
    scripts = sorted((folder / "checks").glob("*.py"))
    require({s.stem for s in scripts} == {r["probe"] for r in records}, "Unlinked source probes")
    print(f"{len(records)} repositories, {len(urls)} pinned ranges, {len(files)} files, {len(scripts)} method probes")
    return [folder / "comparisons.py", *scripts]


def verify():
    entries = list(load())
    topics = {e.topic for e in entries}
    works = {work_id(e.url) for e in entries}
    routes = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\(core/([a-z-]+)\.md\)", routes)
    require(Counter(linked) == Counter(sorted(topics)), "Route each topic exactly once")
    claims = 0
    for folder in ("core", "details", "papers"):
        require({p.stem for p in (ROOT/folder).glob("*.md")} == topics, "Topic mismatch in "+folder)
    for path in [ROOT/"AGENTS.md", ROOT/"README.md", *ROOT.glob("*/*.md")]:
        text = path.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("https://"):
                require(work_id(link) in works, f"Unindexed reference in {path}: {link}")
            else:
                relative, _, anchor = link.partition("#")
                target = (path.parent / relative).resolve() if relative else path
                require(target.is_relative_to(ROOT) and target.is_file(), f"Broken link in {path}: {link}")
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                    require(anchor in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings},
                            f"Missing anchor in {path}: {link}")
                # Windows file lookup can hide case mismatches.
                require(target.name in {p.name for p in target.parent.iterdir()}, str(target))
        if path.parent.name in {"core", "papers"}:
            pattern = CLAIM if path.parent.name == "core" else PAPER
            bullets = [line for line in text.splitlines() if line.startswith("- ")]
            require(bullets and all(pattern.fullmatch(line) for line in bullets), f"Unsearchable entry in {path}")
            if pattern is CLAIM:
                claims += len(bullets)
    require(sum(len(e.facts) for e in entries) == claims, "Unmatched or duplicate claim")
    for entry in entries:
        if entry.section == "Core papers":
            require(entry.facts, "Missing core evidence for "+entry.name)
        for _, label, url, _ in entry.facts:
            require("," in label and re.search(r"\d", label), "Missing locator for "+label)
            match = ARXIV.fullmatch(url)
            if match:
                require(match[2], "Missing arXiv version for "+label)
        require(entry.section and entry.cue, f"Missing search cue for {entry.name}")
        for query in (entry.name, *entry.aliases, work_id(entry.url)):
            matches = search(entries, query, entry.topic)
            require(any(entry in group for group in matches[:3]), f"Missed {query} in {entry.topic}")
    for q, expected in [("GPTQ","weights"),("KIVI","cache"),("OBQ","weights"),
                        ("QuIP#","vectors"),("QuIP","rotations"),("AWQ","weights")]:
        require(search(entries, q)[0][0].topic == expected, "Unexpected first read for "+q)
    require(len(search(entries, "PolarQuant")) == 2, "Distinguish the two PolarQuant papers")
    require(len(search(entries, "AYOT")) == 1, "Resolution of this alias changed")
    require(not search(entries, "no-existing-paper-12345678"), "Unknown term matched")
    scripts = [ROOT / "checks" / (t.replace("-", "_")+".py") for t in sorted(topics)]
    require(all(file.is_file() for file in scripts), "Missing probe")
    scripts.extend(verify_implementations(entries, works))
    verify_paper_filters(entries)
    check_review_sources()
    print(f"{len(topics)} topics, {len(works)} works, {len(entries)} placements, {claims} located claims")
    return scripts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerics", action="store_true")
    args = parser.parse_args()
    if args.numerics:
        for script in verify():
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script)],
                                    cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
            if result.returncode:
                sys.exit(result.stdout + result.stderr)
            print("PASS", script.relative_to(ROOT).as_posix())
    else:
        verify()
