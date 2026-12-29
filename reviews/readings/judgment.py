"""Index manual reviewer assessments. No scores are inferred by this script."""
import argparse
import csv
import json
from io import StringIO
from pathlib import Path
import re
from collections import Counter, defaultdict
from ledger import HERE, WORK, read

ROW = re.compile(r"^\| \[([^\]]+)\]\(https://openreview\.net/forum\?id=([\w-]+)&noteId=([\w-]+)\) \| ([3-8]0) \| (substantive|mixed|superficial|misplaced|unclear) \| ([^|\n]+?) \|$",re.M)
LABEL = re.compile(r" · \[(?:Human-led estimate \d+% · \w+|Assessment pending)\]\(readings/[^)]+\)")
CREDIT = re.compile(r"^\[Reviewer.*?\]\(https://openreview\.net/forum\?id=([\w-]+)&noteId=([\w-]+)\)")
GUIDE = "[How to read these estimates](../reviewer-evidence.md)"
ALL = "row forum year decision review reviewer human_led_pct substance reason quotation_notes record source process process_source forum_concern forum_source strict_keep".split()

def table(path):
    with path.open(encoding="utf8",newline="") as src:
        return list(csv.DictReader(src,delimiter="\t"))

def check(cond, detail):
    if not cond:
        raise ValueError(detail)

def emit(path, text, refresh):
    old = path.read_text(encoding="utf8") if path.exists() else ""
    if text != old:
        check(refresh, f"Rebuild {path.name} with --refresh")
        path.write_text(text,encoding="utf8")

def names(archive, relevant, work):
    result = {n:x["signature"].split("/")[-1] for f in relevant for n,x in archive[f].items() if x.get("signature")}
    need = {n for f in relevant for n,r in archive[f].items() if n not in result and r["kind"] in ("review","comment")}
    if need:
        with (work/"tmp/ptq_reviews/early/matching.jsonl").open(encoding="utf8") as src:
            for line in src:
                r=json.loads(line)
                if r["id"] in need:
                    result[r["id"]]=r["signatures"][0].split("/")[-1]
                    archive[r["forum"]][r["id"]]["signature"]=result[r["id"]]
    return {k:v.split("_")[-1] for k,v in result.items()}

def process_records(records, ledger, archive, sig, refresh):
    assigned = {}
    uncertain = {}
    overview = ["# Evidence about review preparation and reuse", "", GUIDE+" · [All individual estimates](reviewers.md) · [Source table](provenance.tsv)", "",
        "These are leads from a separate search of the archived reports and discussion, checked against the named notes, including [literal overlap](overlap.tsv). Identical passages establish repetition only. A row can appear before the full manuscript reading is finished. The paper log determines reading coverage. A declaration is a statement by its speaker, a flag is a reason to look more closely, and silence is uninformative. Different years expose different portions of the discussion. The list is unsuitable for estimating prevalence.", "",
        "**Reviewer** identifies the subject of a statement. **Unassigned** means there is a forum-level concern and no safe individual attribution. **Chair only** concerns how the chair prepared the report. No percentage is inferred from these tags. A report can have both a high engagement estimate and disclosed assistance.", "",
        "| Paper | Year | Reviewer | Source | What the record establishes |", "|---|---:|---|---|---|"]
    for event in records:
        row, f, note, who, code, why = (event[x] for x in ("row","forum","note","reviewers","category","evidence"))
        paper = ledger[int(row)-1]
        check(paper["forum"] == f and note in archive[f], ("Process record mismatch", row, note))
        speaker = archive[f][note]["kind"]
        assigned_to = {"?":"Unassigned", "-":"Chair only"}.get(who, who.replace(",", ", "))
        if who == "?":
            check(f not in uncertain, ("Duplicate unattributed statement", f))
            uncertain[f] = code, note
        elif who != "-":
            people = {sig[n] for n, data in archive[f].items() if data["kind"]=="review"}
            for person in who.split(","):
                check(person in people and (f,person) not in assigned, ("Process subject", row, person))
                if speaker in ("review","comment"):
                    check(sig[note]==person, ("Process speaker", row, person))
                assigned[f,person] = code, note
        link = "https://openreview.net/forum?id="+f+"&noteId="+note
        label = f"[{row}]({paper['record']})" if paper["status"]!="pending" else row+" (pending)"
        source = {"meta":"chair", "review":"review", "comment":"follow-up", "response":"authors"}[speaker]
        overview.append(f"| {label} | {paper['year']} | {assigned_to} | [{source}]({link}) | {why} |")
    emit(HERE/"provenance.md","\n".join(overview)+"\n",refresh)
    return assigned, uncertain

def compare_cycles(ledger, archive, entries):
    papers={r["forum"] for r in ledger if r["decision"]=="Reject"}
    reviews=[r for r in entries if r[1] in papers]
    check(Counter(r[1] for r in reviews)==Counter({r["forum"]:int(r["reviews"]) for r in ledger if r["forum"] in papers}),"Assess every rejected paper before comparing years")
    returns={(f,n["signature"].split("_")[-1]) for f in papers for n in archive[f].values()
             if n["kind"]=="comment" and n.get("signature","").startswith("Reviewer_")}
    def returned(r):
        return (r[1],r[5]) in returns
    def substantial(r):
        return r[7]=="substantive"
    def eligible(r):
        return r[-1]=="yes"
    def fraction(rows,test):
        return sum(map(test,rows))/len(rows)
    lines=["","## Do this year's reviewers raise less useful objections?","",
        "Every regular rejection in this inventory is included once. A report is substantive if it makes at least one consequential observation. A report can pass that test and still contain trivial requests. The strict column additionally requires a human-led estimate of 70% or more and applies the exclusions above. The last two columns count papers, regardless of whether the eligible reviewers agree.","",
        "| ICLR | Papers | Reviews | Substantive | Mixed | Other | Strict | Papers with ≥1 | Papers with ≥2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    distribution=[]
    follows=[]
    paired=[]
    for year in ("2024","2025","2026","2027","All"):
        rows=[r for r in reviews if year=="All" or r[2]==year]
        by_forum=defaultdict(list)
        for r in rows:
            by_forum[r[1]].append(r)
        v=Counter(r[7] for r in rows)
        histogram=Counter(int(r[6]) for r in rows)
        distribution.append(f"| {year} | "+" | ".join(str(histogram[n]) for n in range(30,90,10))+" |")
        strong=Counter(r[1] for r in rows if eligible(r))
        lines.append(f"| {year} | {len(by_forum)} | {len(rows)} | {v['substantive']} ({fraction(rows,substantial):.1%}) | {v['mixed']} | {len(rows)-v['substantive']-v['mixed']} | {sum(strong.values())} | {len(strong)} | {sum(k>=2 for k in strong.values())} |")
        def split(block):
            return [r for r in block if returned(r)],[r for r in block if not returned(r)]
        yes,no=split(rows)
        follows.append(f"| {year} | {len(yes)} | {fraction(yes,substantial):.1%} | {fraction(yes,eligible):.1%} | {len(no)} | {fraction(no,substantial):.1%} | {fraction(no,eligible):.1%} |")
        pairs=[(a,b) for a,b in map(split,by_forum.values()) if a and b]
        def delta(test):
            return sum(fraction(a,test)-fraction(b,test) for a,b in pairs)*100/len(pairs)
        paired.append(f"| {year} | {len(pairs)} | {delta(substantial):+.1f} | {delta(eligible):+.1f} |")
    return lines+["","### Where did the human-led estimates land?","",
        "Counts of official reports on rejected papers. These are editorial estimates of who led the reasoning. They cannot measure tool use or authenticate text. The rubric is asymmetric. Visible technical engagement often moves a guess above 50%. A lack of evidence ordinarily leaves it at 50%. A guess below 50% calls for a specific concern. Even an entirely unrelated paragraph can have a human explanation.","",
        "| ICLR | 30% | 40% | 50% | 60% | 70% | 80% |","|---|---:|---:|---:|---:|---:|---:|",*distribution,"",
        "Do not sum or average these guesses to estimate the fraction written by people. Inspect reports with [documented concerns or assistance](provenance.md) separately, including those with high estimates.","",
        "### What if one reviewer returns to the discussion?","",
        "Match a reviewer to an archived official comment by the same local signature in the same forum. Even a bare acknowledgment counts. No visible comment can mean missing correspondence. It says nothing definite about effort. These are report counts and percentages within each group.","",
        "| ICLR | With comment | Substantive | Strict | Without comment | Substantive | Strict |",
        "|---|---:|---:|---:|---:|---:|---:|",*follows,"",
        "Now keep only papers with both kinds of reviewer. Calculate the difference in pass rates within each paper, with comment minus without, then average across papers with equal weight. The units are percentage points.","",
        "| ICLR | Papers with both | Substantive difference | Strict difference |","|---|---:|---:|---:|",*paired,"",
        "Matching holds the manuscript fixed. It still leaves differences in who received a reply, what became public, who had time to return and which reports invited a test. The estimates deliberately use evidence from discussion, so some association with returning is built in. Neither comparison estimates AI prevalence, validates the percentages, or measures the effect of writing a follow-up. Year also changes the paper mix, archive and reviewing process. Readers assigned judgments with the paper and year visible."]

def main(refresh=False, work=WORK):
    _, archive=read(work)
    ledger=table(HERE/"ledger.tsv")
    active={r["forum"] for r in ledger if r["status"]!="pending"}
    process=table(HERE/"provenance.tsv")
    sig=names(archive,active | {x['forum'] for x in process},work)
    assigned, uncertain=process_records(process,ledger,archive,sig,refresh)
    set_aside=set()
    credits=defaultdict(list)
    for r in table(HERE.parent/"notes.tsv"):
        if r["quote_sha256"]:
            credits[r["forum"],r["signature"].split("_")[-1]].append(r["note"])
    matches={}
    entries=[]
    ids=set()
    total=Counter()
    done=Counter()
    pending=[]
    for r in ledger:
        f=r["forum"]
        path=HERE/r["record"]
        if f not in active: continue
        reviewers={n for n,t in archive[f].items() if t["kind"]=="review"}
        if not reviewers: continue
        total[r["year"]]+=int(r["reviews_read"])
        body=path.read_text(encoding="utf-8-sig")
        if "## Reviewer evidence" not in body:
            pending.append(r["row"])
            continue
        ev=body.split("## Reviewer evidence\n",1)[1].split("<!-- checked")[0]
        seen=set()
        for who,ff,n,estimate,value,why in ROW.findall(ev):
            check(f==ff and n in reviewers and n not in ids,(r["row"],who,n))
            name=sig[n]
            check(who.split()[-1].casefold()==name.casefold(),(r["row"],name,who))
            check(len(why)>20,(n,why))
            seen.add(n)
            ids.add(n)
            done[r["year"]]+=1
            cited=credits[f,name]
            code, source_id = assigned.get((f,name), ("",""))
            process_link = "https://openreview.net/forum?id="+f+"&noteId="+source_id if source_id else ""
            general, other_id = uncertain.get(f, ("",""))
            other_link = "https://openreview.net/forum?id="+f+"&noteId="+other_id if other_id else ""
            excluded = bool(general or (code and not code.startswith("denies-")))
            if excluded:
                set_aside.update(cited)
            for note in cited:
                matches[f,note]=(r["record"],estimate,value)
            keep = value == "substantive" and int(estimate) >= 70 and not excluded
            entries.append([r['row'],f,r['year'],r['decision'],n,name,estimate,value,why," ".join(cited),r['record'],"https://openreview.net/forum?id="+f+"&noteId="+n,code,process_link,general,other_link,"yes" if keep else "no"])
        check(seen==reviewers,(r["row"],"Review table missing or malformed",reviewers-seen))
        check(r["reviews_read"]==r["reviews"],(f,"Assess after reading"))
    # Keep verbatim lines untouched. Annotate the immediately following credit.
    all_quotes={n for group in credits.values() for n in group}
    marked=set()
    for chapter in ("intuition","kill-tests","contrarian","taste","demand","contributions"):
        path=HERE.parent/(chapter+".md")
        text=path.read_text(encoding="utf8")
        lines=text.splitlines()
        for i,line in enumerate(lines):
            hit=CREDIT.match(line)
            if not hit or hit[2] not in all_quotes: continue
            f,n=hit.groups()
            marked.add(n)
            label="[Assessment pending](readings/reviewers.md)"
            if (f,n) in matches:
                record,e,v=matches[f,n]
                label=f"[Human-led estimate {e}% · {v}](readings/{record}#reviewer-evidence)"
            lines[i]=LABEL.sub("",line).rstrip()+" · "+label
        emit(path,"\n".join(lines)+"\n",refresh)
    check(marked==all_quotes,("Missing attribution",all_quotes-marked))
    buf=StringIO()
    writer=csv.writer(buf,delimiter="\t",lineterminator="\n")
    writer.writerow(ALL)
    writer.writerows(entries)
    emit(HERE/"reviewers.tsv",buf.getvalue(),refresh)
    by_year=" · ".join(f"{y} — {done[y]}/{total[y]}" for y in sorted(total,reverse=True))
    lines=["# Reviewer evidence index","",GUIDE+" · [Filterable table](reviewers.tsv) · [Process statements and overlap](provenance.md) · [Paper log](coverage.md)","",
        "The human-led percentages are uncalibrated editorial guesses about who supplied the reasoning. **50% means indeterminate.** No entry authenticates the prose. The separate value judgment concerns the usefulness of the review. Select the queue number for the paper and full discussion context, or the reviewer for the original report. Each reviewer appears once per submission even if quoted several times.","",
        f"Assessed **{len(entries)} of {sum(total.values())} reviews read in full** across an inventory of 6,862. The chapters label **{len(matches)} of {len(all_quotes)} quotations**. Unassessed reviews remain pending. A follow-up inherits the assessment for that reviewer's thread.","",
        "Assessments among reviews read, by year. "+by_year+".","",
        "## Which excerpts still have strong support?","",
        "This check asks how much of the quoted evidence remains if a reader insists on both a substantial objection and a strong indication of human engagement. A surviving excerpt still requires independent verification. An excluded one can contain a correct calculation.","",
        "The last column applies the same threshold and also sets aside identified notices, disputed sources and disclosed assistance, including translation. For unattributed concerns it removes every review in the forum. This extreme check tests dependence on the documented cases. Passing it cannot establish an absence of assistance.","",
        "| Chapter | Excerpts | Assessed | Substantive | Substantive and ≥70% | Also set aside documented concerns and assistance |","|---|---:|---:|---:|---:|---:|"]
    for ch in ("intuition","kill-tests","contrarian"):
        which=[hit.groups() for line in (HERE.parent/(ch+".md")).read_text(encoding="utf8").splitlines()
               if (hit:=CREDIT.match(line)) and hit[2] in all_quotes]
        items=[matches[k] for k in which if k in matches]
        values=[x for x in items if x[2]=="substantive"]
        strong=[k for k in which if k in matches and matches[k][2]=='substantive' and int(matches[k][1])>=70]
        lines.append(f"| [{ch.replace('-',' ').title()}](../{ch}.md) | {len(which)} | {len(items)} | {len(values)} | {len(strong)} | {sum(k[1] not in set_aside for k in strong)} |")
    groups={r["forum"]:r["group"] for r in table(HERE.parent/"forums.tsv")}
    assessed_ids=Counter(r[1] for r in entries)
    lines += compare_cycles(ledger,archive,entries)
    complete_27={r["forum"] for r in ledger if r["decision"]=="Reject" and r["year"]=="2027" and int(r["reviews"])==assessed_ids[r["forum"]] and r["reviews"]!="0"}
    lines += ["","## What changes for the 2027 rejections?","",
        "The first two sets exhaust the 2027 rejected papers in the catalog. The first set also matches the language-model PTQ screen. Both are discovery filters. A paper's presence here says nothing about its novelty. The [main guide](guide.md) and [companion guide](guide-wide.md) give one transferable test per paper. The outside group includes neighboring uses of quantization, and the last row combines the catalog and outside groups.","",
        f"These comparisons include only papers with every report assessed, **{len(complete_27)} of 610** rejections in this year's inventory. See the [paper log](coverage.md) for missing appendices and other limitations.","",
        "Read this table as a sensitivity analysis. **At least one** counts papers with an eligible review. **At least two** is a starting point for checking agreement. Two eligible reviewers may discuss different things, and one can have seen the other's response. Real agreement requires reading what each actually says.","",
        "| Set | Papers | Reviews assessed | Substantive | Mixed | Other | Substantive and ≥70% | After exclusions | At least one | At least two |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cohorts={}
    for label, subset in [("Language-model overlap",{"both"}),("Companion",{"catalog"}),("Catalog",{"both","catalog"}),("Outside catalog",{"other27"}),("All assessed",{"both","catalog","other27"})]:
        forums=cohorts[label]={f for f in complete_27 if groups[f] in subset}
        reviews=[r for r in entries if r[1] in forums]
        count=Counter(r[7] for r in reviews)
        strong=[r for r in reviews if r[7]=="substantive" and int(r[6])>=70]
        eligible=Counter(r[1] for r in strong if r[-1]=="yes")
        lines.append(f"| {label} | {len(forums)} | {len(reviews)} | {count['substantive']} | {count['mixed']} | {len(reviews)-count['substantive']-count['mixed']} | {len(strong)} | {sum(eligible.values())} | {len(eligible)} | {sum(n>=2 for n in eligible.values())} |")
    lines+=["","The last three columns apply the same documented exclusions as the quotation table. A paper with no eligible reviews can still teach a lesson through its own tables or a checkable calculation. A substantive review contains at least one useful observation. This classification does not endorse every criticism in the report. Other includes misplaced, superficial and unclear reports. These counts cannot measure AI use.","",
            "## How much does the cutoff matter?","",
            "Count only substantive reports, then set aside the same documented concerns and assistance as above. Each block starts with no confidence cutoff. The thresholds are reading preferences. Differences in available discussion can strongly affect what passes them.","",
            "| Group | Minimum human-led estimate | Reports retained | Papers with at least one | Papers with at least two | Papers with none |","|---|---|---:|---:|---:|---:|"]
    check(cohorts["All assessed"]==complete_27,"Unexpected 2027 group")
    for label in ("Catalog","Outside catalog","All assessed"):
        cohort=cohorts[label]
        for low in (0,50,60,70,80):
            by_forum=Counter(r[1] for r in entries if r[1] in cohort and r[7]=="substantive" and int(r[6])>=low
                             and not r[14] and (not r[12] or r[12].startswith("denies-")))
            if low==70:
                check(by_forum==Counter(r[1] for r in entries if r[1] in cohort and r[-1]=="yes"),label)
                if label=="All assessed":
                    excluded_papers=sorted((int(r['row']),r['record']) for r in ledger if r['forum'] in cohort-by_forum.keys())
            lines.append(f"| {label} | {str(low)+'%' if low else 'Any'} | {sum(by_forum.values())} | {len(by_forum)} | {sum(n>=2 for n in by_forum.values())} | {len(cohort)-len(by_forum)} |")
    early={r['forum']:r['record'] for r in ledger if r["decision"]=="Reject" and r["year"]!="2027"}
    remaining={path for f,path in early.items() if f not in {r[1] for r in entries if r[-1]=="yes"}}
    lost=(HERE/"exclusions-early.md").read_text(encoding="utf8")
    check(sorted(remaining)==sorted(re.findall(r"\]\(([^)]+/\w+\.md)\)",lost)), "Update exclusions-early.md")
    lines+=["",f"[{len(remaining)} earlier papers that lose every eligible report](exclusions-early.md) give a second exercise using the manuscripts alone."]
    exclusions=(HERE/"exclusions.md").read_text(encoding="utf8")
    check({path for _,path in excluded_papers}==set(re.findall(r"\]\(([^)]+/\w+\.md)\)",exclusions)), "Update exclusions.md")
    lines+=["","**[What would be lost at 70%?](exclusions.md)** These 2027 rejection files would contribute no review after both exclusions. Read the underlying experiments before dropping the lesson.","",
            " · ".join(f"[{i}]({path})" for i,path in excluded_papers)]
    lines+=["","In the [filterable table](reviewers.tsv), `strict_keep` marks the 70% rule across all papers read. `process` applies to a named reviewer. `forum_concern` is deliberately separate and attributes nothing to an individual. Both have direct source links where available. Blank fields mean no statement was recorded here. They cannot rule out assistance.","","## Assessments","",
        "| Queue | Year | Reviewer | Human-led guess | Value | Evidence and limitation |","|---:|---:|---|---:|---|---|"]
    for row,f,y,_,n,name,e,v,why,cited,path,link,code,source,general,other_link,keep in entries:
        if source:
            why += " [Process source]("+source+")"
        if general:
            why += " [Forum statement without individual attribution]("+other_link+")"
        lines.append(f"| [{row}]({path}#reviewer-evidence) | {y} | [{name}]({link}) | {e}% | {v} | {why} |")
    emit(HERE/"reviewers.md","\n".join(lines)+"\n",refresh)
    print(f"{len(entries)}/{sum(total.values())} reviews assessed. {len(matches)}/{len(all_quotes)} excerpts. {len(pending)} pending papers.")
    return pending

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    main(args.refresh)
