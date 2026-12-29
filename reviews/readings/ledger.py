"""Show whole pages/notes, validate reading markers, build the progress log."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import csv
import json
import re
import sys

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]
MARKER=re.compile(r"<!-- checked pages=([0-9,-]+|none) reviews=([\w,-]+) discussion=([\w,-]+) -->")
NOTE_LINK=re.compile(r"openreview\.net/forum\?id=([\w-]+)&noteId=([\w-]+)")
FIRST=(HERE/"initial.txt").read_text(encoding="utf8").split()
INCOMPLETE={"XHxOMCmzpC":"one-page upload","3CGpIeU212":"substitute",
            "OEXOAMvsc6":"absent appendices","sdrh9JR3sK":"absent appendices",
            "cNE7lJxw6i":"absent appendices","l86eXLKuHS":"absent appendices",
            "xuj4skIhiZ":"absent appendices","CJf168TUPG":"absent appendices",
            "DzzRKx58pI":"absent appendices","WyV00BlzED":"absent appendices",
            "RTYrjX19YU":"absent appendices","3H1szWq0K8":"absent appendices",
            "3giqfYzxBf":"absent appendices","H32vOZB00e":"absent appendices",
            "5ZId9onlW5":"absent appendices","JQAcmekV3J":"separate supplement",
            "e84SGSPW8T":"absent appendices","eScfcPjl2U":"separate supplement",
            "jvTgvKYRDe":"separate supplement","FQ8KX1pxeo":"separate supplement",
            "QwpFlHjX2g":"separate supplement","TI7DwVcwBN":"separate supplement",
            "RTIRFpI696":"absent appendices","SGGmsRFBIS":"absent appendices",
            "STszbpLa5G":"absent appendices","Ad7l5spCAM":"absent appendices",
            "jI57OAExtD":"absent appendices","Le823SjZEc":"separate supplement",
            "giIsHqVQnF":"absent appendices","CwQzoZ1WxH":"absent appendices",
            "m29SV0n6DO":"separate supplement","h17M5TP0Sg":"different manuscript",
            "RLhEGWt94S":"absent appendices","u438df0Uce":"absent appendices",
            "KKVCWwurQQ":"absent appendices","GOt2kP383R":"separate supplement","nhgTmx1TZJ":"absent appendices",
            "zFWKKYz2yn":"separate supplement"}


def page_ids(token):
    if token=="none":
        return set()
    result=set()
    for part in token.split(","):
        lo,hi=map(int,part.split("-") if "-" in part else (part,part))
        if lo<1 or lo>hi:
            raise ValueError(token)
        result.update(range(lo,hi+1))
    return result


def ranges(ids):
    spans=[]
    for n in sorted(ids):
        if spans and spans[-1][1]+1==n:
            spans[-1][1]=n
        else:
            spans.append([n,n])
    return ",".join(str(a) if a==b else f"{a}-{b}" for a,b in spans) or "none"


def chosen(token,available):
    out=available if token=="all" else set() if token=="none" else set(token.split(","))
    if not out<=available:
        raise ValueError("Unknown ID(s) "+str(out-available))
    return out


def read(work,one=None):
    with (work/"tmp/ptq_papers/manifest.csv").open(encoding="utf-8-sig",newline="") as src:
        docs={r["forum_id"]:r for r in csv.DictReader(src)}
    notes=defaultdict(dict)
    for batch in ["early","2027"]:
        with (work/"tmp/ptq_reviews"/batch/"notes.jsonl").open(encoding="utf8") as src:
            for line in src:
                if one and one not in line:
                    continue
                r=json.loads(line)
                f=r["forum_id"]
                if one and one!=f:
                    continue
                if not one:
                    r.pop("content")
                notes[f][r["note_id"]]=r
    return docs,notes


def show(args,doc,notes):
    f=args.show
    print(f,doc["title"],doc["year"],doc["pages"],"pages",doc["pdf_url"])
    if args.pages:
        source=(args.workspace/doc["text_file"]).read_text(encoding="utf8").rstrip()
        raw=source.split("\f")
        if len(raw)!=int(doc["pages"]):
            # Some extracted math delimiters are pairs of form feeds. Require
            # the expected next review-line numbers before joining fragments.
            candidate=re.split(r"\f(?=\d{3,}\n\d{3,}\n)",source)
            if all(p.startswith(f"{54*j:03d}\n{54*j+1:03d}\n") for j,p in enumerate(candidate)):
                raw=[p.replace("\f"," ") for p in candidate]
        if len(raw)!=int(doc["pages"]):
            raise ValueError("Check source page delimiters first.")
        for i in sorted(page_ids(args.pages)):
            print("PAGE",i)
            page=raw[i-1]
            if args.clean:
                # Remove review line numbers and repeated conference headers only.
                labels={str(j).zfill(3) for j in range((i-1)*54,i*54)}
                freq=Counter(s.strip() for s in page.splitlines())
                if labels.issubset(freq):
                    page="\n".join(s for s in page.splitlines() if s.strip() not in labels or freq[s.strip()]>1)
                page=re.sub(r"(?m)^(?:Under review|Published) as a conference paper at ICLR \d{4}[ \t]*$","",page)
                page=re.sub(r"[ \t]*\n+"," ",page)
            print(page)
        return
    if args.notes:
        chosen(args.notes,set(notes))
    if any(not r.get("signature") for r in notes.values()):
        with (args.workspace/"tmp/ptq_reviews/early/matching.jsonl").open(encoding="utf8") as src:
            for line in src:
                if f not in line:
                    continue
                record=json.loads(line)
                if record["id"] in notes and record["forum"]==f and record.get("signatures"):
                    notes[record["id"]]["signature"]=record["signatures"][0].split("/")[-1]
    for n,r in notes.items():
        k=r["kind"]
        if args.notes and n not in args.notes.split(","):
            continue
        if args.kind=="review" and k!="review" or args.kind=="discussion" and k=="review":
            continue
        target=r.get("reply_to",r.get("replyto",""))
        print(n,k,r.get("signature",""),"reply to",target)
        if args.kind or args.notes:
            for field,val in r["content"].items():
                print(field,val)
        else:
            print(" ",sum(len(str(v)) for v in r["content"].values()),"characters")


def build(docs,archive):
    with (HERE.parent/"forums.tsv").open(encoding="utf8",newline="") as src:
        data={r["forum"]:r for r in csv.DictReader(src,delimiter="\t")}
    def tier(f):
        r=data[f]
        return (0 if r["group"] in {"both","catalog"} else 1,
                {"Reject":0,"Accept":1}.get(r["decision"],2),
                0 if r["group"]=="both" else 1,-int(r["year"]),f)
    order=FIRST+sorted(set(docs)-set(FIRST),key=tier)
    assert len(set(order))==len(order)==len(data)==2020 and set(order)==set(data)
    existing={}
    for path in HERE.glob("*/*.md"):
        if path.stem in existing or path.stem not in docs:
            raise ValueError(path)
        existing[path.stem]=path
    tally=Counter()
    decisions=defaultdict(Counter)
    cohorts=defaultdict(Counter)
    rows=[]
    completed=[]
    missing_parents=[]
    gaps=[]
    texts=["# Paper and review reading log","",
           "This is a progress log, separate from the keyword screen. Each entry below links to a reader's evidence. The [complete queue](ledger.tsv) includes every forum, including missing sources and unfinished work. [Procedure and definitions](README.md)",""]
    for i,f in enumerate(order):
        doc=docs[f]
        r=data[f]
        notes=archive[f]
        pages=int(doc["pages"] or 0)
        group="abcd"[i//19] if i<75 else f"batch-{(i-75)//20+1:03d}"
        folder=HERE/group
        dest=folder/(f+".md")
        review={k for k,n in notes.items() if n["kind"]=="review"}
        other=set(notes)-review
        status="pending"
        source=INCOMPLETE.get(f,"manuscript" if doc["status"]=="ok" else "missing")
        if source!="manuscript":
            gaps.append(f"| {i+1} | {f} | {source} |")
        for key, note in notes.items():
            parent=note.get("reply_to",note.get("replyto"))
            if parent and parent!=f and parent not in notes:
                missing_parents.append(f"| {i+1} | {f} | {key} | {parent} |")
        seen=set()
        rr=set()
        dd=set()
        if f in existing:
            if existing[f]!=dest:
                raise ValueError(f"Expected {dest}, got {existing[f]}")
            body=dest.read_text(encoding="utf-8-sig")
            for ff,nn in NOTE_LINK.findall(body):
                if nn not in archive[ff]:
                    raise ValueError(f"{dest}: wrong forum or note {ff} {nn}")
            tags=MARKER.findall(body)
            if len(tags)>1:
                raise ValueError(f"Duplicate marker {f}")
            status="unclassified"
            if tags:
                p,a,b=tags[0]
                seen=page_ids(p)
                if seen and max(seen)>pages:
                    raise ValueError(f"{f} only has {pages} pages")
                rr=chosen(a,review)
                dd=chosen(b,other)
                status="partial"
                if len(seen)==pages and rr==review and dd==other and source=="manuscript":
                    status="complete"
            label=status if source=="manuscript" else status+" · "+source
            completed.append(f"| {i+1} | [{r['title'].replace('|','∣')}]({group}/{f}.md) | {len(seen)}/{pages} | {len(rr)}/{len(review)} | {len(dd)}/{len(other)} | {label} |")
        pending_pages=ranges(set(range(1,pages+1))-seen)
        cohort={"both":"2027 LLM + PTQ", "catalog":"2027 rest of catalog",
                "other27":"2027 outside catalog", "early":r["year"]}[r["group"]]
        outcome=r["decision"] if r["decision"] in {"Reject","Accept"} else "Other"
        cohorts[cohort,outcome].update({
            "total":1, "records":int(f in existing), "pages":pages, "seen":len(seen),
            "reviews":len(review), "read":len(rr), "other":len(other), "discussion":len(dd),
            "full":int(bool(pages) and len(seen)==pages and rr==review and dd==other),
            "complete":int(status=="complete")})
        bucket=decisions[r["decision"]]
        bucket.update({"forums":1, "records":int(f in existing), "complete":int(status=="complete"),
                       "reviewed":int(bool(review) and rr==review), "available":int(bool(review)),
                       "reviews":len(review),"read":len(rr)})
        tally.update({"records":int(f in existing), "complete":int(status=="complete"),
                      "notes_done":int(bool(review) and rr==review and dd==other),
                      "whole":int(pages>0 and len(seen)==pages and source in {"manuscript","absent appendices","separate supplement"}),
                      "pages":len(seen),"total_pages":pages,"official":len(rr),"all_official":len(review),
                      "others":len(dd),"all_others":len(other),"missing":int(source=="missing")})
        rows.append([i+1,group,f,r["year"],r["decision"],source,
                     status,len(seen),pages,len(rr),len(review),len(dd),len(other),
                     ",".join(sorted(review-rr)) or "-",",".join(sorted(other-dd)) or "-",
                     dest.relative_to(HERE).as_posix(),r["title"],pending_pages])
    assert tally["all_official"]==6862 and tally["all_others"]==21278
    texts+=["| Recorded work | Count |","|---|---:|",
            f"| Forums with a saved record | {tally['records']} / {len(rows)} |",
            f"| All available submission pages read, including files lacking appendices | {tally['whole']} / {len(rows)} |",
            f"| Full extracted pages read, including partial papers | {tally['pages']} / {tally['total_pages']} |",
            f"| Official reviews read in full | {tally['official']} / {tally['all_official']} |",
            f"| Other notes read in full | {tally['others']} / {tally['all_others']} |",
            f"| Reviewed forums with every archived review and other note read | {tally['notes_done']} / {sum(v['available'] for v in decisions.values())} |",
            f"| All pages and archived notes read, excluding known manuscript gaps | {tally['complete']} / {len(rows)} |","",
            "| Decision | All forums | Records | All reviews read / forums with reviews | Individual reviews read | Complete including paper |",
            "|---|---:|---:|---:|---:|---:|",
            *[f"| {label or 'Unrecorded'} | {v['forums']} | {v['records']} | {v['reviewed']}/{v['available']} | {v['read']}/{v['reviews']} | {v['complete']} |"
              for label,v in sorted(decisions.items(),key=lambda kv:(kv[0]!="Reject",kv[0]))],"",
            "A zero denominator means no such source was available. [Source gaps](gaps.md) lists known incomplete manuscripts and replies to absent parent notes. Reading all available notes is different from recovering an unavailable reply. A reader may use excerpts of other pages without claiming those pages in full.","",
            "## Reading coverage by year and decision","",
            "These rows are disjoint. The 2027 LLM + PTQ group uses the catalog's abstract labels. The rest of the catalog excludes that group. Other decisions include withdrawals, desk rejections and unresolved outcomes. Full archive means every extracted page and available note. Complete also requires a matching manuscript without known missing sections. See the [original screen](../screen.md) for inclusion rules.","",
            "| Group | Decision | Records | Pages | Reviews | Other notes | Full archive | Complete |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label in ("2027 LLM + PTQ","2027 rest of catalog","2027 outside catalog","2026","2025","2024"):
        for outcome in ("Reject","Accept","Other"):
            v=cohorts[label,outcome]
            if v["total"]:
                texts.append(f"| {label} | {outcome} | {v['records']}/{v['total']} | {v['seen']}/{v['pages']} | {v['read']}/{v['reviews']} | {v['discussion']}/{v['other']} | {v['full']}/{v['total']} | {v['complete']}/{v['total']} |")
    assert sum(v["total"] for v in cohorts.values())==len(rows)
    # Each guide must preserve the complete queue and the link to the right paper.
    for group,name in (("both","guide.md"),("catalog","guide-wide.md"),
                       ("other27","guide-neighbors.md"),("2026","guide-2026.md"),
                       ("2024/2025","guide-early.md")):
        guide=(HERE/name).read_text(encoding="utf8")
        linked=re.findall(r"^\| (\d+) \| [^|]+ \| \[.+?\]\(([^)]+)\) \|$",guide,re.M)
        expected=[(str(row[0]),row[15]) for row in rows
                  if (data[row[2]]["group"]==group or row[3] in group.split("/")) and row[4]=="Reject"]
        if sorted(linked)!=sorted(expected) or any(not (HERE/path).is_file() for _,path in expected):
            raise ValueError(f"Check {name} for missing, duplicate or mismatched records.")
    texts+=["","[181 LLM + PTQ rejections](guide.md) · [164 other catalog rejections](guide-wide.md) · [265 outside the catalog](guide-neighbors.md) · [206 from 2026](guide-2026.md) · [192 from 2024 and 2025](guide-early.md)","",
            "## Individual reading records","",
            "| Queue | Paper | Pages | Reviews | Other notes | Status |","|---:|---|---:|---:|---:|---|",*completed]
    with (HERE/"ledger.tsv").open("w",encoding="utf8",newline="") as out:
        writer=csv.writer(out,delimiter="\t",lineterminator="\n")
        writer.writerow("row folder forum year decision source status pages_read pages reviews_read reviews other_read other pending_reviews pending_other record title pending_pages".split())
        writer.writerows(rows)
    (HERE/"coverage.md").write_text("\n".join(texts)+"\n",encoding="utf8")
    flags=[]
    with (HERE/"exceptions.tsv").open(encoding="utf8", newline="") as src:
        for note in csv.DictReader(src,delimiter="\t"):
            n=int(note["row"])
            row=rows[n-1]
            if row[2]!=note["forum"] or row[6]=="pending":
                raise ValueError(f"Missing source exception record at {n}")
            flags.append(f"| {n} | [{row[2]}]({row[15]}) | {note['issue']} |")
    sources=["# Source gaps","", "[Reading log](coverage.md) · [Full queue](ledger.tsv)","",
             "## What reading the discussion revealed","",
             "These examples require reading the exchange. They include experiments reported secondhand, separate supplements, and a review attached to the wrong paper. The right column names material that could not be checked directly or explains the exception. Follow each record for the available testimony. A response count of zero cannot distinguish silence from an incomplete archive. The review count measures documents read, including the misplaced PaceVLA review. These flags overlap the lists below and are updated as readers find further evidence.","",
             "| Queue | Record | Evidence to check before reuse |","|---:|---|---|",*flags,"",
             "## Missing or incomplete submission documents","",
             "A matching preprint can inform the analysis but cannot certify what the reviewers saw. Appendices introduced only in later revisions are identified within each record, separately from omissions in the submitted text.","",
             "| Queue | Forum | Source problem |","|---:|---|---|",*gaps,"",
             "## Replies with absent parents","",
             f"{len(missing_parents)} archived notes refer to a parent that is absent from the same forum. These are mechanically detectable gaps. There may also be unlinked missing material, including replies described only by chairs. A chair's summary cannot supply a verbatim author quotation.","",
             "Run `python -B reviews/readings/check_sources.py --full` from the textbook directory to compare the normalized notes with both original source archives offline. This check establishes what made it into the local files. It cannot establish what was public at a different time.","",
             "| Queue | Forum | Present reply | Absent parent |","|---:|---|---|---|",*missing_parents]
    (HERE/"gaps.md").write_text("\n".join(sources)+"\n",encoding="utf8")
    print(dict(tally))


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf8")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=Path,default=WORK)
    ap.add_argument("--show")
    ap.add_argument("--pages")
    ap.add_argument("--clean",action="store_true")
    ap.add_argument("--kind",choices=["review","discussion","all"])
    ap.add_argument("--notes")
    args=ap.parse_args()
    docs,notes=read(args.workspace,args.show)
    if args.show:
        show(args,docs[args.show],notes[args.show])
    else:
        build(docs,notes)
