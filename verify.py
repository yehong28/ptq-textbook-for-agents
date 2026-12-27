"""Check Markdown routes, claim locators and retrieval. Add --numerics for NumPy probes."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

from lookup import ARXIV, CLAIM, PAPER, ROOT, load, search, work_id


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
                target = (path.parent / link).resolve()
                require(target.is_relative_to(ROOT) and target.is_file(), f"Broken link in {path}: {link}")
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
            print("PASS", script.name)
    else:
        verify()
