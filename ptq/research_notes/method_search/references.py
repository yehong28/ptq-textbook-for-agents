"""Index paper links and cross-reference title snapshots. Uses local research inputs."""
from collections import defaultdict
import gzip
import json
import re

from screen import OUT, PTQ, TMP, read, save

# arXiv abstracts checked directly for papers outside the local metadata snapshot.
manual = {
    "2007.13171": "Train Like a (Var)Pro: Efficient Training of Neural Networks with Variable Projection",
    "2310.01334": "Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy",
    "2607.27042": "GPTQ-2D: Cubic-Time Two-Sided Adaptive Rounding",
    "2608.07814": "Shape Mutating Expert Compression:LorExperts and BTExperts",
    "2612.13752": "What to Protect When You Quantize a Mixture of Experts: Pricing the Router-Preservation Instinct Across Nine MoE Families",
    "2612.19886": "Rescaling Removes Most of the Rounded-Loss Advantage of Training Under NVFP4",
    "2612.40315": "GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs",
}
archived = {
    "4J3ggmwt6k": "Co-Activation Is Not Collaboration: An Interventional Study of Expert Coalitions in Mixture-of-Experts Routing",
    "9OnV0BR8Ie": "JORA: Joint Expert-Output Reweighting for Training-Free MoE Acceleration",
    "wjuv8p0G2J": "BOLD-MoE: Base-Optimized Learning of Orthogonal Dictionaries for Mixture-of-Experts Compression",
}


def main():
    mentions = defaultdict(set)
    names = {}
    for path in OUT.glob("*.md"):
        data = path.read_text(encoding="utf-8")
        for hit in re.finditer(r"\[([^\]]+)\]\(https?://(?:www\.)?(?:arxiv\.org/(?:abs|html|pdf)/(\d+\.\d+)|openreview\.net/(?:pdf|forum)\?id=(\w+)|alphaxiv\.org/abs/(2612\.routelens-moe-quantization-errors))", data):
            label, aid, fid, alpha = hit.groups()
            key = aid or fid or alpha
            mentions[key].add(path.name)
            names.setdefault(key, label)
    known = {d["paper_id"].split(":")[-1]:d["title"] for file in
             [PTQ / "literature_index.csv", PTQ / "research_notes/scale_discovery/scale_candidates.csv"]
             for d in read(file)}
    forums = {r["forum_id"]: r for r in read(TMP / "ptq_papers/manifest.csv")}
    leads = {r["arxiv"] for r in read(OUT / "title_leads.csv")}
    titles = dict(known)
    for fn in sorted((TMP / "arxiv_months").glob("*.gz")):
        for group in json.load(gzip.open(fn)).values():
            for k in group.keys() & mentions.keys():
                titles[k] = group[k]["title"]
    titles.update(manual)
    records = []
    for key, m in sorted(mentions.items()):
        if key.startswith("2612.routelens"):
            family, url = "alphaXiv", "https://www.alphaxiv.org/abs/" + key
            title = "RouteLens: When Do Expert Quantization Errors Add Up? Measuring Interactions and Their Value for Mixed-Precision MoE Allocation"
        elif "." in key:
            family, url, title = "arXiv", "https://arxiv.org/abs/"+key, titles.get(key)
        else:
            family, url, title = "OpenReview", "https://openreview.net/forum?id="+key, forums.get(key,{}).get("title",archived.get(key))
        if not title:
            print("Missing metadata", key, names[key])
        possible = forums.get(key,{}).get("arxiv_id","")
        records.append(dict(collection=family, identifier=key, title=title or names[key],
                            in_memos=" ".join(sorted(m)), source=url,
                            earlier_arxiv_index=("yes" if key in known else "no") if family=="arXiv" else "",
                            matched_title_filter=("yes" if key in leads else "no") if family=="arXiv" else "",
                            possible_arxiv_overlap=possible if possible in mentions else ""))
    save(records,"references.csv")
    for category in ["arXiv","OpenReview","alphaXiv"]:
        print(category,sum(x["collection"]==category for x in records))
    print("Earlier indexed IDs",len(set(known)&set(mentions)))
    print("Also in broad title screen",len(leads & set(mentions)))


if __name__ == "__main__":
    main()
