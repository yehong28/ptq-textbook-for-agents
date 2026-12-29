"""Reproduce the review screen from the research workspace. Standard library, Python 3.10+."""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
# Within a single field, one vote per review per concept. Cue words are disjoint
# from judgments: the question can just as well be asking why X is unnecessary.
CUES = {
    "Originality": r"\b(?:novel(?:ty)?|originality|innovat(?:ive|ion)|new (?:perspective|insight|direction|angle|paradigm|formulation|idea|problem)s?)\b",
    "Explanation": r"\b(?:mechanis\w*|causal\w*|theoret\w*|theory|theorem\w*|proofs?|intuition|explain\w*|why)\b",
    "Comparator": r"\b(?:baselines?|compar(?:e[sd]?|ing|isons?)|alternative[s]?|competitors?)\b",
    "Isolation": r"\b(?:ablat\w*|isolate\w*|isolation|disentangl\w*|confound\w*|controlled comparison\w*|control experiment\w*)\b",
    "Transfer": r"\b(?:generali[sz]\w*|transfer\w*|out.of.distribution|other (?:models?|architectures?|tasks?|families)|across (?:models?|tasks?|architectures?|datasets?)|model families|cross.model)\b",
    "Scale": r"\b(?:larger (?:language )?models?|larger scale|scalability|model sizes?|model scales?|(?:65|70|72|120|123|235|405|397|671)B)\b",
    "Runtime": r"\b(?:throughput|latency|speed[- ]?ups?|runtime|wall[- ]clock|inference speed|kernels?|tokens?/s)\b",
    "Memory": r"\b(?:memory|VRAM|DRAM|offload\w*|peak RAM|OOM|out.of.memory|GPU RAM)\b",
    "Storage": r"\b(?:effective bits?|bits? per (?:parameter|weight)|bpp|bpw|metadata|storage overhead|index overhead|packing overhead|actual bit\w*|real bit\w*)\b",
    "Calibration": r"\bcalibrat(?:e|es|ed|ing|ion)\b",
    "Uncertainty": r"\b(?:error bars?|confidence intervals?|standard deviations?|seeds?|statistical(?:ly)? significan\w*|run.to.run|bootstrapp?\w*)\b",
    "Failure": r"\b(?:fail(?:s|ed|ure|ures|ing)?|breaks down|limitations?|negative results?|underperforms?|counterexamples?|worst[- ]case|collapse\w*)\b",
}
PATTERNS = {k: re.compile(v, re.I) for k,v in CUES.items()}

# The two small, fully read sets in chapter 6. Match within the same fragment
# before consulting manual interpretation. These are not headline cue counts.
PREMISES = {
    "size": (r"\blarger (?:models?|llms?)\b",
             r"sensitiv|robust|less affected|impacted less|easier to quantize"),
    "four-bit": (r"\b(?:4[- ]bits?|int4|w4)\b", r"lossless|solved"),
}
READINGS = {
    "PTQ premise or observation": "MxJIpQcqb1 wCAzUpsBu9 Wfp8Cr2Lb3",
    "reports author explanation": "KPf5tq3biS",
    "opposite in training": "tLtFJaQGps",
    "other question": "mXAbsESMM2 AGd4VSupP0 k0ldXYzfsm",
    "default or solved": "mlslQlXBB8 FbWl7lPH0G tqyPc9Zjpv",
    "particular result": "n9de5VgyIX sYGY2PVs56",
    "questions the evidence": "oClNMdLMVT 8ks4UaCWdW",
    "exact coding or transmission": "LgDcLSSvKH Se2UQbtmXT",
}
READING = {n: label for label, ids in READINGS.items() for n in ids.split()}


def read_inputs(work):
    def rows(file):
        with file.open(encoding="utf-8-sig", newline="") as src:
            return list(csv.DictReader(src))
    manifest = {x["forum_id"]: x for x in rows(work/"tmp/ptq_papers/manifest.csv")}
    catalog = {x["OpenReview link"].split("=")[-1]: x for x in rows(
        work/"ptq/research_notes/review_synthesis/ICLR 2027 quantization submissions.csv")}
    notes = {}
    for year in ("early", "2027"):
        with (work/"tmp/ptq_reviews"/year/"notes.jsonl").open(encoding="utf-8") as src:
            for line in src:
                note = json.loads(line)
                key = note["note_id"]
                if key in notes or note["forum_id"] not in manifest:
                    raise ValueError(key)
                notes[key] = note
    return manifest, catalog, notes


def tabulate(manifest, catalog, notes):
    decisions = {n["forum_id"]: n["content"]["decision"].split()[0]
                 for n in notes.values() if n["kind"] == "decision"}
    for f, x in catalog.items():
        if x["Decision"] in ("Accept", "Reject") and decisions.get(f) != x["Decision"]:
            raise ValueError(f"Decision mismatch for {f}")
    labels = {f for f,x in catalog.items() if "LLM" in x["Model area"]
              and "PTQ" in x["Method type (auto-labeled from abstract)"]}
    counts = defaultdict(Counter)
    rows = []
    for key, note in sorted(notes.items()):
        if note["kind"] != "review":
            continue
        f = note["forum_id"]
        fields = note["content"]
        row = [f, key]
        fragments = []
        for tag, old, new in (("S","strengths","critical_strengths"),
                              ("W","weaknesses","critical_weaknesses"),
                              ("Q","questions","questions_for_authors")):
            field = fields[old] if old in fields else fields[new]
            if f in decisions:
                fragments.extend(re.split(r"[.?!\n]", str(field).lower()))
            hits = [k for k, p in PATTERNS.items() if p.search(str(field))]
            row.append(" ".join(hits) or "-")
            counts[f].update((tag, k) for k in hits)
        counts[f]["reviews"] += 1
        tests = [name for name,(p,q) in PREMISES.items() if
                 any(re.search(p,s) and re.search(q,s) for s in fragments)]
        if bool(tests) != (key in READING):
            raise ValueError("Inspect changed chapter 6 candidate "+key)
        rows.append(row+[str(fields["rating"]).split(":")[0],
                         " ".join(tests) or "-", READING.get(key,"-")])
    groups = {"catalog": set(catalog), "both": labels,
              "other27": {f for f,m in manifest.items() if m["year"]=="2027" and f not in catalog},
              "early": {f for f,m in manifest.items() if m["year"]!="2027"}}
    batches = [("2024–26",groups["early"]), ("Other 2027",groups["other27"]),
               ("Catalog",groups["catalog"]), ("↳ LLM + PTQ",labels), ("All",set(manifest))]
    overview = ["# What keeps coming up in review?", "",
        "These are lexical matches in the archived reviews. A match tells you where to read. It cannot establish novelty, reviewer agreement, rejection reasons or demand for a product. Each forum appears once per cell, even if one reviewer used the term repeatedly.", "",
        "| Cohort | Forums | Reviewed | Reviews | Accepted with reviews | Rejected with reviews |",
        "|---|---:|---:|---:|---:|---:|"]
    for title, forums in batches:
        ids = forums.intersection(counts)
        verdicts = Counter(decisions.get(f) for f in ids)
        overview.append(f"| {title} | {len(forums)} | {len(ids)} | {sum(counts[f]['reviews'] for f in ids)} | {verdicts['Accept']} | {verdicts['Reject']} |")
    def group(key, status):
        return [f for f in groups[key] if f in counts and decisions.get(f)==status]
    reject, accept = group("both","Reject"), group("both","Accept")
    older, current = group("early","Reject"), group("catalog","Reject")
    def pct(a,b):
        return f"{a} ({a/b:.0%})" if b else "—"
    def match(ids, spec):
        return pct(sum(all(counts[f][key] >= threshold for key,threshold in spec)
                       for f in ids), len(ids))
    overview += ["", "LLM + PTQ is a subset of the catalog, using its abstract labels. The earlier search used a different inclusion rule. Some reviewed papers lack a formal decision. The comparisons below drop these, withdrawals and desk decisions.", "",
        "## Questions a submission attracted", "",
        f"| At least one question-field match | Earlier rejects ({len(older)}) | Catalog rejects ({len(current)}) | LLM + PTQ rejects ({len(reject)}) | LLM + PTQ accepts ({len(accept)}) |",
        "|---|---:|---:|---:|---:|"]
    for k in CUES:
        overview.append("| "+k+" | "+" | ".join(match(s,[(("Q", k),1)]) for s in (older,current,reject,accept))+" |")
    overview += ["", "## How often do several reviewers bring it up?", "",
        "For each field, at least two separate reviews of the same submission must match. Reviews may have been edited or informed by the same discussion. The strength and weakness columns are field names. Mentions can have either sign.", "",
        f"| Cue | Strengths, reject ({len(reject)}) | Strengths, accept ({len(accept)}) | Weaknesses, reject | Weaknesses, accept | Questions, reject | Questions, accept |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k in CUES:
        overview.append("| "+k+" | "+" | ".join(match(s,[((tag,k),2)]) for tag in "SWQ" for s in (reject,accept))+" |")
    overview += ["", "## Where to look for disagreement", "",
        "Here the same cue occurs in a strengths field and a weaknesses field somewhere in the forum. One ambivalent review can supply both. The second pair requires at least two strengths mentions in distinct reviews before checking for a weakness.", "",
        "| Cue | Both, reject | Both, accept | Repeated strength plus weakness, reject | Repeated strength plus weakness, accept |",
        "|---|---:|---:|---:|---:|"]
    for k in CUES:
        overview.append("| "+k+" | "+" | ".join(match(s,[(("S",k),m),(("W",k),1)]) for m in [1,2] for s in (reject,accept))+" |")
    profiles = defaultdict(Counter)
    for f, _, _, _, _, rating, _, _ in rows:
        if f in labels and f in decisions:
            profiles[f].update([rating])
    by_score = defaultdict(Counter)
    for f, ratings in profiles.items():
        by_score[tuple(sorted(ratings.elements()))][decisions[f]] += 1
    overview += ["", "## Same rating profile, different outcomes", "",
        "All decided 2027 LLM + PTQ catalog submissions. Ratings are the archived values, which may include edits after author replies. They cannot reconstruct an initial vote. Older cycles use different scales.", "",
        "| Ratings in ascending order | Reject | Accept |",
        "|---|---:|---:|"]
    for profile, totals in sorted(by_score.items(), key=lambda x: (-sum(x[1].values()), x[0])):
        overview.append(f"| {', '.join(profile)} | {totals['Reject']} | {totals['Accept']} |")
    overview += ["", "## Read the underlying evidence", "",
        "Filter [forums.tsv](forums.tsv) by group and outcome, then filter [screen.tsv](screen.tsv) by forum and field. The review ID opens on OpenReview by appending `&noteId=REVIEW` to the forum link. A dash indicates zero matches. The earlier cohort includes other kinds of quantization. A single work can have several submission IDs.", "",
        "All rules are in [survey.py](survey.py). Counts are descriptive and overlap. Vocabulary, review length, review count, archive coverage and the submission mix can all change the rates. A reviewer who puts every request under weaknesses can contribute zero question matches. The chapters use direct reading to interpret individual arguments.", "",
        "[Research guide](../details/research.md) · [Six questions](../core/research.md)"]
    def forum_rows():
        for f,m in sorted(manifest.items()):
            label = ("both" if f in labels else "catalog") if f in catalog else ("early" if f in groups["early"] else "other27")
            yield [f,m["year"],label,decisions.get(f,catalog.get(f,{}).get("Decision","Unresolved")),
                   counts[f]["reviews"],"https://openreview.net/forum?id="+f," ".join(m["title"].split())]
    return overview, rows, list(forum_rows())


def write_tsv(dest, header, rows):
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,default=HERE.parents[1])
    p.add_argument("--out",type=Path,default=HERE)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    summary,screen,forums = tabulate(*read_inputs(args.workspace))
    write_tsv(args.out/"forums.tsv","forum year group decision reviews link title".split(),forums)
    write_tsv(args.out/"screen.tsv","forum review strengths weaknesses questions rating premise reading".split(),sorted(screen))
    (args.out/"screen.md").write_text("\n".join(summary)+"\n",encoding="utf-8")
