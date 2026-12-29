"""Index the discussion notes. The offline check needs only the textbook.
Use --archive to verify quotations and discussion links against both local archives.
Use --refresh to regenerate the two indexes after editing the chapters.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHAPTERS = ["taste","intuition","kill-tests","demand","contributions","contrarian","reviewer-evidence","paired-readings"]
URL = re.compile(r"https://openreview\.net/forum\?id=([A-Za-z0-9]+)&noteId=([A-Za-z0-9]+)")
PAGES = [ROOT/"core/research.md",ROOT/"details/research.md"]+[HERE/f"{s}.md" for s in CHAPTERS]
HEADER = "note forum year decision role signature reply_to field quote_sha256 pages link".split()
NAMES = {
    "Hyo9CqELcu":"Owen-MoE", "VQXQTBmP5X":"QAR", "L9KtDDbUfr":"DQ-OPD",
    "PTL1u5Zn05":"TIGER-Q", "nVAjpjQ5y1":"Config-Owen", "wAc718O8UM":"GEMQ",
    "mJmUiHJyf9":"TRAQ", "BXUnpS9Y2b":"SinkQCB", "7AWQLrUQ0R":"TAQI",
    "HOyAPHHe3q":"NormFix", "W7ENwItdpD":"Contextual Utility", "0Ag8FQ5Rr3":"Super Weight",
    "N06RTPfhCQ":"BW16", "uo5OpAXPn0":"DAMP", "CQDc2CcjFm":"μ-Zero",
    "nsIAFF5JI9":"One Token", "5oSJKHhm1N":"Butterfly Effect",
    "FZvhlChEep":"FR-PTQ", "BidbgdJ7Vv":"ICBQ", "v5Z8GhEgnv":"Qwen2-Audio",
    "GYZUysAiKG":"Weight Averaging", "TDcosiMqmF":"Pythia memorization",
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def references():
    pages = defaultdict(set)
    quotes = {}
    for path in PAGES:
        text = path.read_text(encoding="utf-8")
        page = path.relative_to(ROOT).as_posix()
        for link in re.findall(r"\]\((https://openreview\.net/forum[^)]+)\)",text):
            match = URL.fullmatch(link)
            require(match, f"Use a note-level permalink in {page}: {link}")
            pages[match.groups()].add(page)
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("> "):
                body = line[2:]
                next_line = next(x for x in lines[i+1:] if x.strip())
                link = URL.search(next_line)
                require(link and next_line.startswith("[Reviewer"), f"Quote attribution in {page}:{i+1}")
                key = link.groups()
                require(key not in quotes, f"Duplicate quotation {key}")
                require(1 <= len(body.split()) <= 25, f"Excerpt length {key}")
                quotes[key] = (body, next_line, path.stem)
    for chapter in ("intuition","kill-tests","contrarian"):
        require(any(x[2]==chapter for x in quotes.values()), "Missing quotations in "+chapter)
    return pages, quotes


def table(name):
    with (HERE/name).open(encoding="utf-8",newline="") as src:
        return list(csv.DictReader(src,delimiter="\t"))


def check():
    pages, quotes = references()
    forums = {r["forum"]: r for r in table("forums.tsv")}
    reviews = table("screen.tsv")
    by_id = {x["review"]: x["forum"] for x in reviews}
    require(len(by_id)==len(reviews)==6862 and len(forums)==2020, "Screen coverage changed")
    require(Counter(r["forum"] for r in reviews)==Counter({f:int(r["reviews"]) for f,r in forums.items()}), "Review counts")
    used = set()
    for r in table("notes.tsv"):
        f, n = key = r["forum"],r["note"]
        require(key in pages and key not in used, f"Unknown or repeated reference {key}")
        require(all(r[k]==forums[f][k] for k in ("year","decision")), f"Wrong year or decision {f}")
        require(r["link"]==forums[f]["link"]+"&noteId="+n, f"Link mismatch {n}")
        if r["role"]=="review":
            require(by_id.get(n)==f, f"Wrong review {n}")
        if key in quotes:
            require(r["signature"].lower().startswith("reviewer") and r["role"] in ("comment","review"),f"Wrong speaker {n}")
            require(digest(quotes[key][0])==r["quote_sha256"], f"Changed quotation {n}")
        else:
            require(not r["quote_sha256"],f"Removed quotation {n}")
        require(r["pages"]==" ".join(sorted(pages[key])),f"Stale index {key}")
        used.add(key)
    require(used==set(pages),f"Unindexed notes {set(pages)-used}")
    print(f"{len(set(f for f,n in used))} cited forums, {len(used)} notes, {len(quotes)} reviewer quotations")


def verify_archive(work, refresh):
    from survey import read_inputs, write_tsv, tabulate
    pages, quotes = references()
    manifest,catalog,notes = read_inputs(work)
    stats,screen,forum_rows = tabulate(manifest,catalog,notes)
    require((HERE/"screen.md").read_text(encoding="utf-8")=="\n".join(stats)+"\n","Regenerate screen.md")
    for name, expected in (("screen.tsv",sorted(screen)),("forums.tsv",forum_rows)):
        require([list(r.values()) for r in table(name)]==[list(map(str,row)) for row in expected], f"Rebuild {name}")
    forum_data = {r["forum"]: r for r in table("forums.tsv")}
    older = {}
    ids = {n for f,n in pages if "signature" not in notes[n]}
    with (work/"tmp/ptq_reviews/early/matching.jsonl").open(encoding="utf-8") as src:
        for line in src:
            r=json.loads(line)
            if r["id"] in ids:
                older[r["id"]]=r["signatures"][0].split("/")[-1]
    sources = []
    indexed = defaultdict(set)
    for key,locations in sorted(pages.items()):
        f,n = key
        r = notes[n]
        require(r["forum_id"]==f,f"Wrong forum {key}")
        m = forum_data[f]
        signature = r.get("signature") or older[n]
        field = value = ""
        if key in quotes:
            quote,credit,_ = quotes[key]
            field = next((k for k,t in r["content"].items() if isinstance(t,str) and quote in t),"")
            require(field, f"Quotation differs from raw text {n}: {quote}")
            require(r["kind"] in ("review","comment") and signature.lower().startswith("reviewer"), f"Speaker {n}: {signature}")
            require(signature.split("_")[-1] in credit, f"Credit {signature}: {credit}")
            value = digest(quote)
        sources.append([n,f,m["year"],m["decision"],r["kind"],signature,r.get("reply_to") or r.get("replyto") or "",
                        field,value," ".join(sorted(locations)),m["link"]+"&noteId="+n])
        indexed[f].update(locations)
    if refresh:
        write_tsv(HERE/"notes.tsv",HEADER,sources)
        render_index(indexed,forum_data,len(pages),len(quotes))
    else:
        require([list(r.values()) for r in table("notes.tsv")]==sources, "Notes index differs from the archive")
    print("Archive matches the full screen and the exact text and speaker of each quotation.")


def render_index(indexed,forums,note_count,quote_count):
    counts = Counter(forums[f]["decision"] for f in indexed)
    by_decision = " · ".join(f"{n} {state.lower()}" for state,n in counts.most_common())
    lines = ["# Research judgment · ICLR discussion index", "",
             "[Core ideas](../core/research.md) · [Study design](../details/research.md) · [Specific notes](../reviews/notes.tsv)", "",
             f"The chapters and study guide cite {note_count} distinct notes across {len(indexed)} submissions ({by_decision}), including {quote_count} verbatim reviewer excerpts. The [paper-by-paper reading log](../reviews/readings/coverage.md) tracks additional evidence separately.", "",
             "Use the chapter links to find the argument. The forum titles follow the archived inventory. Decisions apply to this submission only.", ""]
    for main,title in ((True,"Core papers"),(False,"Additional discussions")):
        lines.extend(["## "+title,""])
        for f in sorted(indexed,key=lambda x:forums[x]["title"].casefold()):
            locs = indexed[f]
            if ("core/research.md" in locs)!=main:
                continue
            r = forums[f]
            title = r["title"].replace("[","(").replace("]",")").replace("|","∣")
            alias = NAMES.get(f,"")
            cues = [f"[{s.replace('-',' ')}](../reviews/{s}.md)" for s in CHAPTERS if f"reviews/{s}.md" in locs]
            if not cues:
                cues = ["[study design](../details/research.md)"]
            reading = next((HERE/"readings").glob(f"*/{f}.md"), None)
            if reading:
                cues.append(f"[paper and reviews](../{reading.relative_to(ROOT).as_posix()})")
            item = f"- [{title}]({r['link']}) · {r['year']}"
            if alias:
                item += " · "+alias
            lines.append(item+" — "+r["decision"]+" · "+" · ".join(cues))
        lines.append("")
    lines += ["## Reference checks","",
              "- [A Simplified Fully Quantized Transformer for End-to-end Speech Recognition](https://arxiv.org/abs/1911.03604) · 2019 — Earlier eight-bit speech precedent in the CPU speech review",
              "- [Impact of QCD sum rules coupling constants on neutron stars structure](https://arxiv.org/abs/2501.01234) · 2025 — Unrelated target of a reference in the CompSRT review",
              "- [MambaIRv2](https://arxiv.org/abs/2411.15269) · 2024 — Actual image restoration comparator requested in the CompSRT review",
              "- [NeurIPS 2023 title index](https://papers.neurips.cc/paper_files/paper/2023) · 2023 — Proceedings checked for LightQuant and Light-Quant in the TAH-QUANT discussion",
              "- [ICML 2024 title index](https://proceedings.mlr.press/v235/) · 2024 — Proceedings checked for PipeQuant and Pipe-Quant in the TAH-QUANT discussion",
              "- [Fine-tuning Language Models over Slow Networks using Activation Quantization with Guarantees](https://papers.neurips.cc/paper_files/paper/2022/hash/7a43b8eb92cd5f652b78eeee3fb6f910-Abstract-Conference.html) · 2022 · AQ-SGD — Check the publication year of the activation-compression comparator","",
              "- [LyCORIS](https://www.cyber-meow.com/assets/file/LyCORIS.pdf#page=4) · 2023 — LoKr allows decomposition of both factors in the earlier image adaptation study","",
              "## Source archives","",
              "- [ICLR 2027 review archive](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) · 2027 — OpenReview note snapshot, nielsr, CC BY 4.0",
              "- [ICLR 2024–26 review archive](https://github.com/qhjqhj00/iclr-openreview-reviews/releases/tag/v1.0) · 2026 — Earlier public OpenReview discussion archive, release v1.0"]
    (ROOT/"papers/research.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,default=ROOT.parent)
    parser.add_argument("--archive",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    if args.archive or args.refresh:
        verify_archive(args.workspace,args.refresh)
    check()
