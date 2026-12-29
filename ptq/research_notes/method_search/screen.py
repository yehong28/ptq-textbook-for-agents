"""Rebuild the two discovery indexes from the local research snapshots. No downloads."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
PTQ = OUT.parents[1]
TMP = PTQ.parent / "tmp"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(rows, name):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matches(regex, t):
    return bool(re.search(regex, t, re.I))


def tags(t):
    labels = {
        "experts": r"\bMoEs?\b|mixture.of.experts|experts?\b|rout(?:er|ing)|moequant|quantmoe",
        "KV/long context": r"\bKV|KV\b|key.value|long.context|cache",
        "reasoning/agent": r"reason|agent|judge|reward|chain.of.thought|RLVR|test.time|RLHF",
        "calibration": r"calibra|activation.aware|Hessian|covariance|Fisher|sensitivity|curvature",
        "allocation": r"mixed.precision|allocation|mixed.bit|bit.width|variable.rate|bit.budget",
        "transforms": r"rotat|orthogon|outlier|Hadamard|smooth|isometr|incoheren",
        "structured": r"vector quant|lattice|trellis|codebook|low.rank|additive quant|subspace|spectral",
        "solver": r"round|grid|solver|discrete|second.order|coordinate|GPTQ|refin|compensat|reconstruct",
        "activation/FP4": r"FP4|MXFP|NVFP|W4A4|activation quant|microscal|float4",
        "systems": r"inference|accelerat|hardware|kernels?|serving|offload|bandwidth|efficient decoding",
        "training": r"training.aware|quantization.aware|\bQAT\b|pre.?training|reinforcement|fine.tun|distill",
    }
    return " / ".join(label for label, regex in labels.items() if matches(regex, t)) or "other"


def screen():
    papers = {}
    for fn in sorted((TMP / "arxiv_months").glob("*.gz")):
        if fn.name != "latest.json.gz" and not fn.name.startswith("2026-"):
            continue
        for group in json.load(gzip.open(fn)).values():
            for pid, row in group.items():
                if re.fullmatch(r"26(?:0[1-9]|1[0-2])\.\d{4,5}", pid) and row["date"] <= "2026-12-26":
                    papers[pid] = row
    known = {d["paper_id"].split(":")[-1] for file in
             [PTQ / "literature_index.csv", PTQ / "research_notes/scale_discovery/scale_candidates.csv"]
             for d in read(file)}
    forums = defaultdict(set)
    for item in read(TMP / "arxiv_months/matches.csv"):
        forums[item["arxiv_id"]].add(item["forum_id"])
    quant = r"quanti[sz]|\bPTQ\b|\bQAT\b|low[ -]bit|\b[1234](?:\.\d+)?[ -]bit|\b(MX|NV)?FP[2468]\b|GPTQ|binary|binariz|ternary|bits per weight|\bW[234]A|bitnet"
    language = r"language model|\b(ML|V|D)?LLMs?\b|large reasoning|transformers?\b|mixture.of.experts|\bMoEs?\b|quantmoe|moequant|Llama|Qwen|deepseek|GPTQ|\bKV\b|KV.cache|key.value cache|decoder.only|agentic|reasoning model|post.training quantization|microscal|weight.only|W[234]A|BitNet|autoregressive decoding"
    exclude = r"diffusion (models?|transformers?)|video diffusion|vision transformers?|vision.language|VLMs?\b|VLA\b|segmentation|3D Gaussian|medical image|super.resolution|object detection|image compression|crypto|quantum|graph neural|reinforcement learning for robotics|time series"
    leads = []
    for pid, p in sorted(papers.items(), reverse=True):
        t = p["title"]
        if matches(quant, t) and matches(language, t) and not matches(exclude, t):
            leads.append(dict(arxiv=pid, date=p["date"], title=t, tags=tags(t),
                              in_200_or_30="yes" if pid in known else "no",
                              possible_forum_ids=" ".join(sorted(forums[pid])),
                              url="https://arxiv.org/abs/"+pid))
    save(leads, "title_leads.csv")
    print("arXiv snapshot", len(papers), "through",max(p["date"] for p in papers.values()),
          "title leads",len(leads),"in prior indexes",sum(p["in_200_or_30"]=="yes" for p in leads))
    print(Counter(p["arxiv"][:4] for p in leads))


def scan():
    # Full-text matches are triage indicators. References to other methods can match.
    patterns = {
        "expert_joint": r"(?:co.activat\w*|cross.expert|inter.expert|joint.{0,15}expert|expert.{0,22}joint|expert.{0,18}interact|expert.{0,14}cancell)",
        "routes": r"(?:rout(?:e|er|ing).{0,25}(?:perturb|swap|flip|change|drift|noise|inconsisten|misalign|stabil|uncertain))",
        "scales": r"(?:(?:scale|scaling factor|magnitude).{0,22}(?:least.square|joint|refit|re.fit|updat|recover|refin|calibrat)|(?:joint|refit|re.fit|optimizing|learnable|refin).{0,20}(?:scale|magnitude))",
        "shift": r"(?:quantized (?:prefix|activations?|trajectory|inputs?)|asymmetric (?:calibration|reconstruction)|upstream (?:error|quantization)|error propagation|cross.layer (?:error|compensat))",
        "state": r"(?:recurrent state|hybrid attention|Gated DeltaNet|linear attention|state.space model)",
        "reason": r"(?:reasoning (?:trajectory|trace|step|boundary)|end.of.think|stop token|self.correction|overthink)",
        "big_model": r"(?<![\d.])(?:70|72|80|120|122|180|235|300|405|480|671)[ -]?[bB]\b",
    }
    rows=[]
    for rec in read(TMP / "ptq_papers/manifest.csv"):
        if not rec["priority"].startswith("LLM + PTQ") or rec["status"]!="ok":
            continue
        path=TMP / "ptq_papers" / (rec["forum_id"]+".txt")
        t = re.sub(r"\s+", " ", path.read_text(encoding="utf-8", errors="replace").replace("\u00ad",""))
        counts = {k:len(re.findall(p,t,re.I)) for k,p in patterns.items()}
        rows.append(dict(forum=rec["forum_id"], year=rec["year"], title=rec["title"],
                        **counts, source=rec["pdf_url"], snapshot=rec["text_file"]))
    save(sorted(rows,key=lambda x:(-x["expert_joint"],-x["routes"],x["forum"])), "forum_signals.csv")
    print("LLM + PTQ texts",len(rows), {k:sum(r[k]>0 for r in rows) for k in patterns})


if __name__ == "__main__":
    screen()
    scan()
