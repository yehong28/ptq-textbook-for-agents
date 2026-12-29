"""Find a PTQ claim or topic in Markdown. Python 3.10+, no third-party packages."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = re.compile(r"^- \[([^\]]+)\]\((https://[^)]+)\) · (\d{4})(?: · (.*?))? — (.+)$")
CLAIM = re.compile(r"^- \[([^\]]+)\]\((https://[^)]+)\) — (.+)$")
ARXIV = re.compile(r"(?:(?:https?://)?arxiv\.org/(?:abs|pdf|html)/|arxiv:)?"
                   r"(\d{4}\.\d{4,5})(v\d+)?(?:\.pdf)?(?:[#?].*)?", re.I)
# For cross-listed methods, prefer the defining idea over a secondary use.
PRIMARY = {"2004.10568": "weights", "2210.17323": "weights", "2206.01861": "activations",
           "2410.09426": "rotations", "2406.01721": "rotations", "2412.14363": "mixed-precision",
           "2308.13137": "reconstruction", "2505.07004": "reconstruction"}


def work_id(url):
    match = ARXIV.fullmatch(url)
    if match:
        return match[1]
    forum = re.search(r"openreview\.net/.*[?&]id=([^&#]+)", url)
    return forum[1] if forum else url


def normalize(s):
    # Keep the hashes in QuIP# and MC# distinct from the unadorned names.
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(re.findall(r"[\w#]+", s))


@dataclass(frozen=True)
class Entry:
    name: str
    aliases: tuple[str, ...]
    url: str
    topic: str
    section: str
    cue: str
    line: int
    facts: tuple[tuple[int, str, str, str], ...]


def load(root=ROOT):
    for path in sorted((root / "papers").glob("*.md")):
        slug = path.stem
        facts = defaultdict(list)
        core = (root / "core" / path.name).read_text(encoding="utf-8")
        for number, row in enumerate(core.splitlines(), 1):
            match = CLAIM.fullmatch(row)
            if match:
                label, url, text = match.groups()
                facts[work_id(url)].append((number, label, url, text))
        heading = ""
        for number, row in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if row.startswith("## "):
                heading = row[3:]
            match = PAPER.fullmatch(row)
            if match:
                name, url, _, aliases, cue = match.groups()
                yield Entry(name, tuple(aliases.split(" / ")) if aliases else (),
                            url, slug, heading, cue, number, tuple(facts[work_id(url)]))


def rank(query, entry):
    ident = work_id(query.strip())
    if ident == work_id(entry.url) or query == entry.url:
        return 0
    needle = normalize(query)
    names = [normalize(n) for n in (entry.name, *entry.aliases)]
    if needle in names:
        return 0
    if needle.replace(" ", "") in [n.replace(" ", "") for n in names]:
        return 1
    if any(n.startswith(needle + " ") for n in names):
        return 2
    if any(needle in n for n in names):
        return 3
    tags = normalize(" ".join([entry.topic, entry.cue, entry.section]))
    if needle in tags:
        return 4
    body = tags + " " + " ".join(names) + " " + normalize(" ".join(f[3] for f in entry.facts))
    if set(needle.split()) <= set(body.split()):
        return 5
    return 99


def search(entries, query, topic=None):
    if not normalize(query):
        return []
    found = []
    for entry in entries:
        if topic and entry.topic != topic:
            continue
        score = rank(query, entry)
        if score < 99:
            found.append((score, entry))
    if not found:
        return []
    # Resolve aliases across topics, but do not mix similarly named papers
    # into an exact lookup.
    exact = {work_id(e.url) for s, e in found if s == 0}
    if exact:
        found = [(0, e) for e in entries if work_id(e.url) in exact and (not topic or topic == e.topic)]
    def priority(pair):
        score, e = pair
        home = PRIMARY.get(work_id(e.url), e.topic)
        return score, not e.facts, e.section != "Core papers", e.topic != home, e.topic, e.line
    found.sort(key=priority)
    results = {}
    for _, e in found:
        results.setdefault(work_id(e.url), []).append(e)
    return list(results.values())


@lru_cache(maxsize=1)
def source_index():
    with (ROOT / "implementations/index.tsv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def source_hits(entries, query, topic=None):
    """Match a checkout, an indexed work, or a passage in a source trace."""
    eligible = {work_id(e.url) for e in entries if not topic or e.topic == topic}
    rows = [r for r in source_index() if work_id(r["paper"]) in eligible]
    needle = normalize(query)
    if not needle:
        return []
    def match(key):
        return normalize(key).replace(" ", "") == needle.replace(" ", "")
    exact = [r for r in rows if match(r["name"]) or match(r["key"])]
    if not exact:
        ids = {work_id(e.url) for e in entries if rank(query, e) <= 1}
        exact = [r for r in rows if work_id(r["paper"]) in ids]
    if exact:
        return [(r, 1, r["cue"]) for r in exact]
    hits = []
    tokens = set(needle.split())
    for r in rows:
        path = ROOT / "implementations/traces" / (r["key"] + ".md")
        best = None
        for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            # Keep labels and omit long URLs.
            row = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", raw)
            words = normalize(row)
            if not tokens <= set(words.split()):
                continue
            score = (needle not in words, i)
            if best is None or score < best[0]:
                first = min((row.casefold().find(w) for w in tokens if w in row.casefold()), default=0)
                start = max(first - 75, 0) if len(row) > 260 else 0
                if start:
                    start = row.rfind(" ", 0, start) + 1
                end = start + 260
                if end < len(row):
                    cut = row.rfind(" ", start + 180, end)
                    if cut > 0:
                        end = cut
                snippet = ("…" if start else "") + row[start:end].strip()
                best = score, snippet + ("…" if end < len(row) else "")
        if best:
            hits.append((best[0], r, best[1]))
    return [(r, score[1], body) for score, r, body in sorted(hits, key=lambda m: m[0])]


def format_source(row, line, passage):
    return (f"{row['name']}  |  implementations/traces/{row['key']}.md:{line}\n"
            f"  {passage}\n"
            f"  Compare in implementations/{row['chapter']}.md  |  "
            f"python -B implementations/checks/{row['probe']}.py\n"
            f"  {row['origin']}/tree/{row['commit']}")


def format_hit(group, query):
    entry = group[0]
    requested = ARXIV.fullmatch(query)
    lines = [entry.name + "  |  core/" + entry.topic + ".md"]
    if entry.facts:
        n, label, link, text = entry.facts[0]
        lines.extend([f"  {text}", f"  {label}  {link}  (core/{entry.topic}.md:{n})"])
    else:
        link = entry.url
        lines.append(f"  Index cue: {entry.cue}  {link}")
    if requested and requested[2] and ARXIV.fullmatch(link) and requested[2] != ARXIV.fullmatch(link)[2]:
        lines.append("  Version differs or is unpinned. Check the requested revision.")
    if entry.topic == "research" and "openreview.net/" in entry.url:
        # Give the reader the passage in the chapter, including the exact quotation when present.
        key = work_id(entry.url)
        for page in sorted((ROOT / "reviews").glob("*.md")):
            passage = page.read_text(encoding="utf-8").splitlines()
            matches = [i for i, row in enumerate(passage) if f"?id={key}&noteId=" in row]
            if matches:
                loc = next((i-2 for i in matches if i>=2 and passage[i-2].startswith("> ")), matches[0])
                heading = next((s.lstrip("# ") for s in reversed(passage[:loc]) if s.startswith("#")), "")
                lines.append(f"  reviews/{page.name}:{loc+1}  {heading}")
                if passage[loc].startswith("> "):
                    lines.append("    "+passage[loc])
    lines.append("  " + "  |  ".join(f"papers/{e.topic}.md:{e.line}" for e in group))
    for row in source_index():
        if work_id(row["paper"]) == work_id(entry.url):
            lines.append(f"  implementations/traces/{row['key']}.md  |  {row['cue']}")
    return "\n".join(lines)


def main():
    entries = list(load())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="method, identifier, URL, or short phrase")
    parser.add_argument("--topic", choices=sorted({e.topic for e in entries}))
    parser.add_argument("--code", action="store_true", help="find a repository, method or phrase in implementation traces")
    from paper_filters import SCOPES, run as run_filters
    parser.add_argument("--fields", action="store_true", help="list spreadsheet tabs and filterable fields")
    parser.add_argument("--filter", action="append", default=[], metavar="FIELD=VALUE",
                        help="repeat to combine conditions. Use =, ~ (contains), <, <=, > or >=.")
    parser.add_argument("--scope", choices=SCOPES, help="select a collection in the spreadsheet index")
    parser.add_argument("--chapter", help="select written passages assigned to this chapter ID")
    parser.add_argument("--list-chapters", action="store_true", help="list the chapter IDs for written passages")
    parser.add_argument("--json", action="store_true", help="return filtered records and evidence as JSON")
    parser.add_argument("--limit", type=int, help="maximum records (ordinary lookup defaults to 3)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.fields or args.filter or args.scope or args.json or args.chapter or args.list_chapters:
        if args.code:
            parser.error("--code searches implementation traces. Use spreadsheet filters separately.")
        try:
            run_filters(args)
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    if not args.query:
        parser.error("Supply a search term or use --fields, --filter or --scope.")
    if args.limit is None:
        args.limit = 3
    query = " ".join(args.query).strip()
    if args.code:
        hits = source_hits(entries, query, args.topic)
        if not hits:
            print("No source trace matched. Try the method name or a shorter phrase.")
            return 1
        for hit in hits[:args.limit]:
            print(format_source(*hit))
            requested = ARXIV.fullmatch(query)
            if requested and requested[2] and requested[1] + requested[2] != hit[0]["paper"]:
                print(f"  The source trace cites {hit[0]['paper']}. Check the requested manuscript version.")
        if len(hits) > args.limit:
            print(f"{len(hits) - args.limit} more. Narrow with --topic or raise --limit.")
        return 0
    if query in {e.topic for e in entries} and args.topic in (None, query):
        print("core/" + query + ".md")
        return 0
    results = search(entries, query, args.topic)
    if not results:
        print("No match. Try a shorter term, or use the topic routes in AGENTS.md.")
        return 1
    for group in results[:args.limit]:
        print(format_hit(group, query))
    if len(results) > args.limit:
        print(f"{len(results) - args.limit} more. Narrow with --topic or raise --limit.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
