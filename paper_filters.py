"""Search the same snapshot embedded in the offline HTML paper index."""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

INDEX = Path(__file__).with_name("paper-index.html")
MARKER = '<script id="paper-data" type="application/json">'
SCOPES = ("writeups", "indexed", "chapters", "reading-list", "reading-notes", "all")


def read_index():
    source = INDEX.read_text(encoding="utf-8")
    start = source.index(MARKER) + len(MARKER)
    return json.loads(source[start:source.index("</script>", start)])


def parse_filters(expressions, fields):
    groups = defaultdict(list)
    for term in expressions:
        match = re.fullmatch(r"(.+?)\s*(>=|<=|=|~|>|<)(.*)", term)
        if not match:
            raise ValueError(f"Expected FIELD=VALUE, FIELD~TEXT or a numeric comparison: {term}")
        field, op, value = (s.strip() for s in match.groups())
        options = [(table, col) for table, cols in fields.items() for col in cols
                   if field.casefold() in (col.casefold(), (table + "." + col).casefold())]
        if not options:
            raise ValueError(f"Unknown field {field!r}. Use --fields to list column names.")
        table, col = next((key for key in options if key[0] == "Paper metadata"),
                          next((key for key in options if key[0] == "Reading list"), options[0]))
        if len(options) > 1 and table not in ("Paper metadata", "Reading list"):
            raise ValueError(f"Qualify {field!r} with its tab: " + ", ".join(".".join(k) for k in options))
        if op in (">=", "<=", ">", "<"):
            try:
                if not math.isfinite(float(value)):
                    raise ValueError
            except ValueError:
                raise ValueError(f"Expected a finite number for {field!r}") from None
        groups[table].append((col, op, value))
    return groups


def matches(value, op, target):
    if op == "=":
        return value.casefold() == target.casefold()
    if op == "~":
        return target.casefold() in value.casefold()
    try:
        left, right = float(value), float(target)
    except ValueError:
        return False
    return {">": left > right, "<": left < right, ">=": left >= right, "<=": left <= right}[op]


def in_scope(paper, scope):
    tables = paper["tables"]
    return {"all": True, "writeups": bool(paper["writeups"]), "indexed": "Reading list" in tables or "Chapter" in tables,
            "chapters": "Chapter" in tables, "reading-list": "Reading list" in tables,
            "reading-notes": bool(paper["reading"])}[scope]


def filter_papers(papers, groups, query, scope, topic, chapter=None):
    needle = query.casefold()
    for paper in papers:
        if not in_scope(paper, scope):
            continue
        chapters = paper["tables"].get("Chapter", [])
        if topic and not any(c["Topic"] == topic for c in chapters):
            continue
        named = not needle or any(needle in x.casefold() for x in
                                  [paper["title"], paper["id"], paper["label"], paper["url"],
                                   *(r.get(k, "") for r in chapters for k in ("Paper", "Aliases", "Source URL"))])
        notes = [n for n in paper["writeups"] if (not chapter or chapter in n["chapters"])
                 and (named or needle in n["body"].casefold())]
        if (chapter or not named) and not notes:
            continue
        if all(any(all(matches(row.get(col, ""), op, value) for col, op, value in tests)
                   for row in paper["tables"].get(table, [{}])) for table, tests in groups.items()):
            yield {**paper, "writeups": notes} if chapter or needle else paper


def run(args):
    data = read_index()
    if args.list_chapters:
        for key, (group, title) in data["chapters"].items():
            print(f"{key}  |  {group}  |  {title}")
        return
    if args.chapter and args.chapter not in data["chapters"]:
        raise ValueError(f"Unknown chapter {args.chapter!r}. Use --list-chapters for chapter IDs.")
    if args.fields:
        for table, fields in data["fields"].items():
            print(table + "\n  " + " | ".join(fields))
        return
    groups = parse_filters(args.filter, data["fields"])
    scope = args.scope or "writeups"
    papers = list(filter_papers(data["papers"], groups, " ".join(args.query), scope, args.topic, args.chapter))
    selected = papers if args.limit is None else papers[:args.limit]
    if args.json:
        print(json.dumps({"total": len(papers), "papers": selected}, ensure_ascii=False))
        return
    for paper in selected:
        print(f"{paper['label']}  |  {paper['venue']} {paper['year']}  |  {paper['id']}  |  {paper['url']}")
        if paper["writeups"] and (args.chapter or scope == "writeups"):
            note = paper["writeups"][0]
            print("  " + (note["preview"] or note["body"]) + "\n  " + note["source"])
        for row in paper["tables"].get("Chapter", []):
            print("  " + row["Index passage"])
        if paper["reading"]:
            print("  " + paper["reading"])
    print(f"{len(selected)} shown of {len(papers)} matching paper records.")
