"""Check reader verdicts and write the confirmed rows into the explorer template.

    python -I apply.py --texts DIR            # check only
    python -I apply.py --texts DIR --write    # also update tools/benchmark-explorer.html.in

DIR holds the extracted paper texts, which are not committed. `text_path` in work/ is relative to it and
`text_sha256` identifies the exact file.

A pin needs a `full` verdict whose quote is found in the verified paper text.
"""
import hashlib, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parents[1] / "tools" / "benchmark-explorer.html.in"
if "--texts" not in sys.argv:
    sys.exit(__doc__)
TEXTS = Path(sys.argv[sys.argv.index("--texts") + 1])


def squash(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\s\-\u00ad\u2010-\u2015]+", "", text).lower()


papers, verdicts, problems = {}, {}, []
for path in sorted((HERE / "work").glob("batch*.json")):
    for paper in json.loads(path.read_text(encoding="utf-8")):
        papers[paper["paper_id"]] = paper
for path in sorted((HERE / "verdicts").glob("*.jsonl")):
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            v = json.loads(line)
            verdicts[(v["paper_id"], int(v["group"]))] = v
        except (ValueError, KeyError) as error:
            problems.append(f"{path.name}:{n} unreadable: {error}")

review = json.loads((HERE / "review.json").read_text(encoding="utf-8"))
for (pid, group), v in verdicts.items():
    rule = review["downgrade"].get(pid)
    if rule and group in rule["groups"]:
        v.update(verdict="unconfirmed", precision=None, quote="", reason=rule["reason"])
    elif v["verdict"] == "full" and pid in review["label"]:
        v["precision"] = review["label"][pid]

counts, rows, evidence, confirmed, open_groups = Counter(), Counter(), [], {}, []
for pid, paper in papers.items():
    raw = (TEXTS / paper["text_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != paper["text_sha256"]:
        problems.append(f"{pid}: text changed since it was located")
    text = squash(raw.decode("utf-8", errors="replace"))
    for group in paper["groups"]:
        v = verdicts.get((pid, group["group"]))
        verdict = v["verdict"] if v else "missing"
        if verdict in ("full", "not_full"):
            quote = squash(v.get("quote") or "")
            if len(quote) < 8 or quote not in text:
                problems.append(f"{pid} group {group['group']}: quote not found in paper text")
                verdict = "bad_quote"
        counts[verdict] += 1
        rows[verdict] += len(group["row_ids"])
        if verdict == "full":
            item = [v.get("precision") or "full precision", v.get("quote_page"), " ".join(v["quote"].split())]
            if item not in evidence:
                evidence.append(item)
            for row_id in group["row_ids"]:
                confirmed[row_id] = evidence.index(item)
        else:
            open_groups.append({"paper_id": pid, "title": paper["title"], "locator": group["locator"],
                                "method": group["method"], "model": group["model"], "rows": len(group["row_ids"]),
                                "verdict": verdict, "precision": (v or {}).get("precision"),
                                "reason": (v or {}).get("reason")})

print("groups", dict(counts))
print("rows", dict(rows))
print("problems", len(problems))
for problem in problems:
    print("  " + problem)
(HERE / "confirmed.json").write_text(json.dumps({"rows": confirmed, "evidence": evidence}, ensure_ascii=False), encoding="utf-8")
(HERE / "not-pinned.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in open_groups), encoding="utf-8")

if "--write" in sys.argv:
    # Quotes are paper text: escape "<" so none can close the surrounding script element.
    blob = json.dumps({"rows": confirmed, "evidence": evidence}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    with open(TEMPLATE, encoding="utf-8", newline="") as handle:
        source = handle.read()
    source, n = re.subn(r"(/\*checked\*/).*?(/\*end-checked\*/)", lambda m: m[1] + blob + m[2], source, flags=re.S)
    if n != 1:
        sys.exit("template marker not found")
    with open(TEMPLATE, "w", encoding="utf-8", newline="") as handle:
        handle.write(source)
    print("template updated:", len(confirmed), "rows,", len(evidence), "distinct quotes")
