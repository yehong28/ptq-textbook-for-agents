"""Search across the five guides or rebuild the cross-index from the marked reports."""
import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
GUIDES = ("guide.md","guide-wide.md","guide-neighbors.md","guide-2026.md","guide-early.md")
CHAPTERS = ("taste","intuition","kill-tests","demand","contributions","contrarian")
LABELS = ("What is the new idea?", "Which intuition should I test?",
          "What is the cheapest decisive control?", "What decision is still hard to make?",
          "What is the contribution worth?", "Which assumption might be wrong?")
SHORTLIST = (32,38,921,11,28,44,45,49,64,1076,2)

def records(name):
    with (HERE/name).open(encoding="utf8",newline="") as src:
        yield from csv.DictReader(src,delimiter="\t")

def check(ok, detail):
    if not ok:
        raise ValueError(detail)

def sync(name, content, refresh):
    path=HERE/name
    if not path.exists() or path.read_text(encoding="utf8")!=content:
        check(refresh,"Outdated "+name+". Run lessons.py --refresh")
        path.write_text(content,encoding="utf8")

def collect():
    lessons={}
    for name in GUIDES:
        axis=None
        for line in (HERE/name).read_text(encoding="utf8").splitlines():
            if m:=re.match(r"^## ([1-6])\.", line):
                axis=int(m[1])
            if m:=re.fullmatch(r"\| (\d+) \| ([^|]+) \| \[.+\]\(([^)]+)\) \|", line):
                i=int(m[1])
                check(axis and i not in lessons,(name,i))
                lessons[i]=(axis,m[2],m[3],name)
    papers={int(r['row']):r for r in records("ledger.tsv") if r["decision"]=="Reject"}
    check(set(papers)==set(lessons) and len(papers)==1008,"Guide coverage")
    reports=defaultdict(list)
    for r in records("reviewers.tsv"):
        if r["decision"]=="Reject":
            reports[int(r["row"])].append(r)
    gaps={int(r["row"]) for r in records("exceptions.tsv")}
    out=[]
    for i,p in papers.items():
        a,lesson,path,name=lessons[i]
        group=reports[i]
        check(path==p["record"] and len(group)==int(p["reviews"]) and
              all(r["forum"]==p["forum"] for r in group),(path,i))
        strong=sum(r["strict_keep"]=="yes" for r in group)
        count=Counter(r["substance"] for r in group)
        labels=" · ".join(f"{r['reviewer']} {r['human_led_pct']}% {r['substance']}" for r in group)
        out.append(dict(row=i,year=p["year"],chapter=a,topic=CHAPTERS[a-1],lesson=lesson,
                        title=p["title"],forum=p["forum"],record=path,guide=name,
                        original_shortlist=int(i in SHORTLIST),manuscript=p["source"],
                        exceptions_entry=int(i in gaps),reviews=len(group),
                        substantive=count["substantive"],mixed=count["mixed"],
                        superficial=count["superficial"],misplaced=count["misplaced"],
                        unclear=count["unclear"],strict=strong,assessments=labels,
                        discussion="https://openreview.net/forum?id="+p["forum"]))
    return sorted(out,key=lambda r:(r["chapter"],-int(r["year"]),r["row"]))

def validate(rows):
    # Cross-check every static cohort claim used in the accompanying prose.
    def totals(sub):
        return (len(sub),sum(x["reviews"] for x in sub),sum(x["substantive"] for x in sub),
                sum(x["strict"] for x in sub),sum(x["strict"]>0 for x in sub),
                sum(x["strict"]>=2 for x in sub))
    check(totals(rows)==(1008,3466,2760,1878,966,669),"Four-year comparison")
    check(totals([r for r in rows if r["year"]=="2027"])==(610,1901,1654,1113,588,405),"2027 totals")
    # Guard the small matched comparison as well as its much larger reference population.
    pairs=[r for r in records("same-title.tsv") if r["year_2"]=="2027" and r["decision_1"]==r["decision_2"]=="Reject"]
    check(len(pairs)==4,"Same-title matched panels")
    for pos,expected in (("1",(4,15,12,4)),("2",(4,12,9,7))):
        forums={p["forum_"+pos] for p in pairs}
        check(totals([r for r in rows if r["forum"] in forums])[:4]==expected,"Paired readings")
    initial=[r for r in rows if r["original_shortlist"]]
    check(totals(initial)[:5]==(11,38,30,17,10),"Shortlist")
    note=(HERE/"new-ideas.md").read_text(encoding="utf8")
    check(all("]("+r["record"]+")" in note for r in initial),"Shortlist records")
    early=[r for r in rows if r["year"]!="2027" and not r["strict"]]
    check((len(early),sum(r["substantive"]>0 for r in early))==(20,18),"Earlier exclusions")
    check({r["row"] for r in early if not r["substantive"]}=={1010,1029},"Review substance")
    check(sum(r["manuscript"]!="manuscript" for r in rows)==35,"Known manuscript gaps")
    files=[r for r in records("ledger.tsv") if r["decision"]=="Reject"]
    check(all(r["pages"]==r["pages_read"] and r["reviews"]==r["reviews_read"]
              and r["other"]==r["other_read"] for r in files),"Remaining rejection material")
    check(sum(int(r["pages_read"]) for r in files)==24006 and sum(int(r["other_read"]) for r in files)==11709,"Paper and discussion counts")
    check(tuple(sum(int(r[k]) for r in files if int(r["row"]) in SHORTLIST)
                for k in ("pages_read","reviews_read","other_read"))==(299,38,174),"Shortlist sources")
    for name in ("exclusions.md","exclusions-early.md"):
        lost=(HERE/name).read_text(encoding="utf8")
        paths=re.findall(r"\]\(([^)]+/\w+\.md)\)",lost)
        expected=[r["record"] for r in rows if r["strict"]==0 and (r["year"]=="2027")==(name=="exclusions.md")]
        check(sorted(paths)==sorted(expected),name)

def rebuild(rows, refresh):
    stream=StringIO()
    writer=csv.DictWriter(stream,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    sync("lessons.tsv",stream.getvalue(),refresh)
    doc=["# Finding a lesson across all 1,008 rejections","",
         "[All lessons and reviewer estimates in one table](lessons.tsv) · [Individual reports](reviewers.md) · [How to interpret the estimates](../reviewer-evidence.md) · [The original eleven](new-ideas.md)","",
         "Choose a question first. A discussion of image compression may contain the missing control for a language model. Each paper has one editorial starting point. Counts describe where the editors put the lesson. They cannot measure how often reviewers raised that issue or how many papers were original.","",
         "| Chapter | 2024 | 2025 | 2026 | 2027 | Papers | ≥1 strict report | ≥2 strict reports |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,label in enumerate(LABELS,1):
        subset=[r for r in rows if r["chapter"]==a]
        per_year=Counter(r["year"] for r in subset)
        values=[per_year[str(y)] for y in range(2024,2028)]
        values.extend([len(subset),sum(r["strict"]>0 for r in subset),sum(r["strict"]>=2 for r in subset)])
        doc.append(f"| [{a}. {label}](../{CHAPTERS[a-1]}.md) | "+" | ".join(map(str,values))+" |")
    doc+=["| All | 57 | 135 | 206 | 610 | 1,008 | 966 | 669 |","",
          "A strict report is substantive, has an estimated 70% or greater chance of human-led reasoning and passes the [documented exclusions](provenance.md). These guesses are uncalibrated. Two such reports can disagree. They need not address the lesson, which can also come from an author experiment or our own check. The table preserves [the 22 newer](exclusions.md) and [20 earlier](exclusions-early.md) papers that have no strict reports.","",
          "## Read the evidence","",
          "Filter the table by chapter, year or topic. Search the lesson column for a decision such as calibration, timing or transfer. The assessments column lists the individual estimates and substance labels. Use the record path relative to this directory for the specific reasons, counterarguments and links. The manuscript field identifies known missing sections. The exceptions field points to the [additional caveats](gaps.md). Other omissions can remain.","",
          "The [language model guide](guide.md), [other catalog guide](guide-wide.md), [neighboring submissions](guide-neighbors.md), [2026 guide](guide-2026.md) and [2024–25 guide](guide-early.md) give the lessons in reading order.","",
          "## Search locally","",
          "From the textbook directory, run any of these searches. The first finds candidate controls, the second looks for two or more eligible reviewers on the same submission, and the third deliberately suppresses reviewer authority. The last two find the original eleven or a specific discussion.","",
          chr(96)*3+"text",
          "python -B reviews/readings/lessons.py --chapter 3 budget",
          "python -B reviews/readings/lessons.py --year 2027 --minimum 2 --chapter 2",
          "python -B reviews/readings/lessons.py --no-strict",
          "python -B reviews/readings/lessons.py --shortlist",
          "python -B reviews/readings/lessons.py --row 1029",
          chr(96)*3,"",
          "Read one example that supports a rule and another where it fails. Name the observation that would decide which case you face. Check who actually made each claim before crediting a reviewer."]
    sync("lessons.md","\n".join(doc)+"\n",refresh)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--chapter",type=int,choices=range(1,7))
    parser.add_argument("--year",choices=("2024","2025","2026","2027"))
    parser.add_argument("--row",type=int)
    parser.add_argument("--shortlist",action="store_true")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--minimum",type=int,choices=range(1,7))
    mode.add_argument("--no-strict",action="store_true")
    parser.add_argument("terms",nargs="*")
    args=parser.parse_args()
    rows=collect()
    validate(rows)
    rebuild(rows,args.refresh)
    if not any(vars(args).values()) or (args.refresh and sum(map(bool,vars(args).values()))==1):
        print(f"Validated {len(rows)} lessons and {sum(r['reviews'] for r in rows)} reports.")
        return
    matches=0
    for r in rows:
        if any(getattr(args,k) is not None and r[k]!=getattr(args,k) for k in ("chapter","year","row")):
            continue
        if args.shortlist and not r["original_shortlist"]: continue
        if args.minimum and r["strict"]<args.minimum: continue
        if args.no_strict and r["strict"]: continue
        body=" ".join(r[k] for k in ("title","lesson","forum","topic")).casefold()
        if not all(t.casefold() in body for t in args.terms): continue
        matches+=1
        print(f"\n{r['row']} · {r['year']} · {r['topic']} · {r['title']}\n{r['lesson']}")
        print(f"{r['strict']}/{r['reviews']} strict · {r['assessments']}")
        print(f"reviews/readings/{r['record']} · {r['discussion']}")
    print(f"{matches} matching lessons.")

if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    main()
