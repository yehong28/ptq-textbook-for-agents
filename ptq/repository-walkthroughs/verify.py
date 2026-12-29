"""Audit pinned source citations without importing code from the papers.

Run python -B repository-walkthroughs/verify.py [--save] from the workspace.
A row in the inventory, a checkout, a short note and a walkthrough are different units.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COL = ROOT / "ptq-textbook-for-agents/implementations/collection"
SWEEP = ROOT / "tmp/repo-sweep"
PREVIOUS = {13: "GPTAQ", 23: "QLLM", 72: "AffineQuant", 80: "QERA", 88: "any-precision",
            209: "MatGPTQ", 228: "MoESQ", 260: "aquakv"}
GAPS = {4, 5, 11, 16, 17, 20, 32}
BLOB = re.compile(r"https://github\.com/([^/]+/[^/]+)/blob/([0-9a-f]{40})/([^#)\s]+)(?:#L(\d+)(?:-L?(\d+))?)?")
LOCAL = re.compile(r"`([^`]+?)(?::L|` · L)(\d+)(?:[-–]L?(\d+))?`?(?: · `)([0-9a-f]{40})`")
FENCE = re.compile(r"^([^\n]+)\n\n```([^\n]+)\n(.*?)^```[ \t]*$", re.M | re.S)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as fd:
        return {int(row["row"]): row for row in csv.DictReader(fd, delimiter="\t")}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def git_tree(root, sha):
    if git(root, "rev-parse", "HEAD").decode().strip() != sha:
        raise ValueError("HEAD differs from citation pin")
    entries = {}
    for item in git(root, "ls-tree", "-rz", sha).split(b"\0"):
        if not item:
            continue
        meta, name = item.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if kind == "blob":
            entries[name] = oid
    return entries


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def check(n, row, note, record, doc):
    sha, repo = row["revision"], row["repo"]
    summary = dict(row=n, id=row["id"], paper=row["paper"], repo=repo, source=row["source"],
                   revision=sha, checkout=row["checkout"], record=record.get("status", ""),
                   scope=note.get("status", "code") if note else "", depth="", walkthrough="", short_ranges=0,
                   walkthrough_ranges=0, excerpts=0, cited_files=0, issues="")
    if doc:
        summary["walkthrough"] = doc.relative_to(ROOT).as_posix()
        summary["depth"] = "method only" if summary["scope"] == "no-implementation" else "source walkthrough"
    elif n in GAPS:
        summary["walkthrough"] = "repository-walkthroughs/source-gaps.md"
        summary["depth"] = "method only"
    elif summary["scope"] == "no-implementation":
        summary["depth"] = "documentation"
    elif note:
        summary["depth"] = "source note"
    else:
        summary["depth"] = "unverified"
    problems = []
    if not row["checkout"]:
        if doc or note or record.get("status") == "local-code":
            raise ValueError("missing checkout for claimed coverage")
        return summary
    root = ROOT / row["checkout"]
    if not note or not record:
        problems.append("missing reading or record")
    elif record.get("coverage") != summary["scope"] or not record.get("repository_reading"):
        problems.append("record coverage mismatch")
    if record.get("revision") and record["revision"] != sha:
        problems.append("record revision mismatch")
    if record.get("checkout") and record["checkout"] != row["checkout"]:
        problems.append("record location mismatch")
    if note and any(note[k] != row[k] for k in ("repo", "revision", "checkout", "id")):
        problems.append("reading identity mismatch")
    if note and not BLOB.search(note["body"]):
        problems.append("no pinned citation in note")
    if row["source"] == "git":
        tree = git_tree(root, sha)
    else:
        tree_path = SWEEP / "trees" / repo / (sha + ".json")
        tree = {e["path"]: e["sha"] for e in json.loads(read(tree_path)) if e["type"] == "blob"}
    cache = {}

    def source(path):
        path = unquote(path)
        if path not in cache:
            f = root / path
            if path not in tree or not f.resolve().is_relative_to(root.resolve()):
                raise ValueError("unknown file " + path)
            if n in (29, 130) and ":" in path:
                raw = git(SWEEP / "objects" / repo, "cat-file", "blob", tree[path])
            else:
                raw = f.read_bytes()
            if blob_id(raw) != tree[path]:
                if row["source"] != "git":
                    raise ValueError("snapshot differs from manifest " + path)
                obj = git(root, "cat-file", "blob", tree[path])
                if raw.replace(b"\r\n", b"\n") != obj.replace(b"\r\n", b"\n"):
                    raise ValueError("checkout differs from Git " + path)
                raw = obj
            if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("LFS pointer " + path)
            cache[path] = raw
        return cache[path]

    def select(ref):
        owner, rev, path, start, end = ref
        if owner.casefold() != repo.casefold() or rev != sha:
            raise ValueError("unmatched pin " + str(ref))
        raw = source(path)
        if not start:
            return raw
        lines = raw.replace(b"\r\n", b"\n").split(b"\n")
        if lines and not lines[-1]:
            lines.pop()
        a, b = int(start), int(end or start)
        if not 1 <= a <= b <= len(lines):
            raise ValueError("invalid line range " + str(ref))
        return b"\n".join(lines[a - 1:b])

    short = set()
    for content in (note.get("body", ""), record.get("method", ""), "\n".join(record.get("sources", []))):
        short.update(BLOB.findall(content))
    if n in GAPS:
        gap = read(HERE / "source-gaps.md").split(f"## {n:03d} · ", 1)[1].split("\n## ", 1)[0]
        short.update(BLOB.findall(gap))
    for ref in sorted(short):
        try:
            select(ref)
            summary["short_ranges"] += int(bool(ref[3]))
        except (ValueError, OSError) as exc:
            problems.append(str(exc))

    if doc:
        s = read(doc)
        if sha not in s:
            problems.append("walkthrough missing pin")
        prose = re.sub(r"^```[^\n]*\n.*?^```[ \t]*$", "", s, flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", prose):
            if link.startswith(("http://", "https://", "#")):
                continue
            target = doc.parent / unquote(link.split("#")[0])
            if not target.exists():
                problems.append("missing local link " + link)
        for ref in BLOB.findall(s):
            try:
                select(ref)
                summary["walkthrough_ranges"] += int(bool(ref[3]))
            except (ValueError, OSError) as exc:
                problems.append(str(exc))
        fences = list(FENCE.finditer(s))
        if len(fences) != len(re.findall(r"^```\S+", s, re.M)):
            problems.append("unparsed fence")
        for match in fences:
            caption, lang, code = match.groups()
            try:
                if lang == "base64":
                    header = s[:match.start()].rstrip().split("\n")[-1]
                    ref = BLOB.findall(header)[-1]
                    member = re.search(r"member `([^`]+)`", header)[1]
                    with zipfile.ZipFile(io.BytesIO(select(ref))) as data:
                        expected = data.read(member)
                    if hashlib.sha256(expected).hexdigest() not in caption or base64.b64decode(code) != expected:
                        raise ValueError("binary member mismatch")
                else:
                    refs = BLOB.findall(caption)
                    if not refs:
                        name, a, b, rev = LOCAL.search(caption).groups()
                        refs = [(repo, rev, name, a, b)]
                        summary["walkthrough_ranges"] += 1
                    if not any(code.removesuffix("\n").encode() == select(ref) for ref in refs):
                        raise ValueError("text differs from cited range")
                summary["excerpts"] += 1
            except (AttributeError, IndexError, ValueError, OSError, KeyError) as exc:
                problems.append(f"line {s.count(chr(10), 0, match.start())+1} {exc}")
    summary["cited_files"] = len(cache)
    summary["issues"] = " | ".join(dict.fromkeys(problems))
    return summary


def audit():
    rows = table(SWEEP / "reading-map.tsv")
    papers = table(COL / "papers.tsv")
    if set(rows) != set(papers) or sorted(rows) != list(range(1, 351)):
        raise ValueError("paper inventory mismatch")
    notes, docs, reading_paths = {}, {}, {}
    if {int(s) for s in re.findall(r"^## (\d{3}) · ", read(HERE / "source-gaps.md"), flags=re.M)} != GAPS:
        raise ValueError("method-only row set changed")
    for path in sorted((COL / "code-readings").glob("*.jsonl")):
        low, high = map(int, path.stem.split("-"))
        for line in read(path).splitlines():
            note = json.loads(line)
            n = note["row"]
            if n in notes or not low <= n <= high:
                raise ValueError("duplicate or misplaced short reading " + str(n))
            notes[n] = note
            reading_paths[n] = path
    for n, stem in PREVIOUS.items():
        docs[n] = ROOT / "preview-eight-new-prompt" / (stem + ".md")
    for doc in HERE.glob("[0-9][0-9][0-9]-*.md"):
        n = int(doc.name[:3])
        if n in docs or n not in rows:
            raise ValueError(doc.name)
        docs[n] = doc

    def verify(n):
        path = COL / "records" / f"{n:03d}.json"
        record = json.loads(read(path)) if path.exists() else {}
        if rows[n]["id"] != papers[n]["id"] or (record and (record["id"] != rows[n]["id"] or record["row"] != n)):
            raise ValueError("record ID mismatch " + str(n))
        reading = reading_paths.get(n)
        if bool(reading) != bool(rows[n]["checkout"]):
            raise ValueError("local tree and short reading disagree at row " + str(n))
        if reading and record.get("repository_reading") != reading.relative_to(COL).as_posix():
            raise ValueError("short reading path mismatch at row " + str(n))
        result = check(n, rows[n], notes.get(n, {}), record, docs.get(n))
        return {"row": n, "batch": int(papers[n]["batch"]), **result,
                "paper_url": papers[n]["url"], "reading": reading.relative_to(ROOT).as_posix() if reading else ""}

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(verify, sorted(rows)))


def verify_published(results):
    """Check the Markdown directory, source queue and searchable edition against disk."""
    sys.path.insert(0, str(ROOT / "ptq-textbook-for-agents"))
    from paper_filters import read_index

    for filename, wanted in (("inventory", results),
                             ("next-source", [r for r in results if r["depth"] == "source note"])):
        with (HERE / (filename + ".tsv")).open(encoding="utf-8-sig", newline="") as stream:
            current = list(csv.DictReader(stream, delimiter="\t"))
        if current != [{k: str(v) for k, v in row.items()} for row in wanted]:
            raise ValueError("Regenerate " + filename + ".tsv with --save")

    directory = read(HERE / "README.md")
    links = re.findall(r"^\| (\d{3}) \| \[.+?\]\(([^)\n]+)\)", directory, re.M)
    listed = {int(n): (HERE / path).resolve() for n, path in links}
    targets = {r["row"]: (ROOT / r["walkthrough"]).resolve()
               for r in results if r["depth"] == "source walkthrough"}
    if listed != targets or len(links) != len(listed):
        raise ValueError("Update source walkthrough links in README.md")
    queue = [r for r in results if r["depth"] == "source note"]
    for title, count in (("Source walkthrough", len(targets)),
                         ("Source note awaiting a walkthrough", len(queue))):
        if f"| {title} | {count} |" not in directory:
            raise ValueError("Update coverage totals in README.md")
    if queue and f'row {queue[0]["row"]:03}, {queue[0]["paper"]}' not in directory:
        raise ValueError("Update the first queued paper in README.md")
    for name in re.findall(r"\]\(([^)\n]+)\)", directory):
        if not name.startswith(("https://", "#")) and not (HERE / name.split("#")[0]).exists():
            raise ValueError("Missing directory link " + name)

    papers = {p["id"]: p for p in read_index()["papers"]}
    short = {}
    for path in (COL / "code-readings").glob("*.jsonl"):
        for line in read(path).splitlines():
            note = json.loads(line)
            short[note["row"]] = note["body"].strip()
    wanted = Counter()
    for row in results:
        n = row["row"]
        paper = papers[row["id"]]
        for kind, expected in (("Repository reading", short.get(n)),
                               ("Method walkthrough", read(targets[n]) if n in targets else None)):
            notes = [w for w in paper["writeups"] if w["kind"] == kind]
            if [w["body"] for w in notes] != ([expected] if expected else []):
                raise ValueError(f"Stale {kind} for row {n}")
            if expected:
                wanted[kind] += 1
            if notes and kind == "Method walkthrough":
                if (COL.parents[1] / notes[0]["source"]).resolve() != targets[n]:
                    raise ValueError(f"Incorrect document path for row {n}")
        if row["checkout"]:
            record, = paper["tables"]["Repository evidence"]
            if record["Revision"] != row["revision"] or record["Repository"] != row["repo"]:
                raise ValueError(f"Stale source pin for row {n}")
    for kind, count in wanted.items():
        if sum(w["kind"] == kind for p in papers.values() for w in p["writeups"]) != count:
            raise ValueError("Unexpected extra " + kind)
    print("Search index and directory agree with source files", dict(wanted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Refresh the inventory after a clean audit.")
    parser.add_argument("--check-index", action="store_true", help="Check the rebuilt paper index, directory and TSVs.")
    options = parser.parse_args()
    results = audit()
    errors = [r for r in results if r["issues"]]
    for r in errors:
        print(r["row"], r["paper"], r["issues"][:260])
    print("Rows by source", Counter(r["source"] for r in results))
    print("Distinct repositories with local files", len({r["repo"].casefold() for r in results if r["checkout"]}))
    print("Rows by reading depth", Counter(r["depth"] for r in results))
    print("Rows by short reading", Counter(r["scope"] for r in results))
    print("Standalone documents", sum(bool(r["walkthrough"]) and r["row"] not in GAPS for r in results))
    for field in ("short_ranges", "walkthrough_ranges", "excerpts", "cited_files"):
        print(field, sum(r[field] for r in results))
    print("Rows with discrepancies", len(errors))
    if errors:
        raise SystemExit(1)
    queue = [row for row in results if row["depth"] == "source note"]
    print("Remaining source walkthroughs", len(queue), "starting at", queue[0]["row"] if queue else "end")
    if options.save:
        for name, rows in (("inventory", results), ("next-source", queue)):
            with (HERE / (name + ".tsv")).open("w", encoding="utf8", newline="") as fd:
                writer = csv.DictWriter(fd, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    if options.check_index:
        verify_published(results)
