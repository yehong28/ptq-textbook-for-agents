"""Table of contents, shared by the reader, print edition and source tree."""
from pathlib import Path
import csv
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
parts = {
    1: "Numerical foundations",
    4: "Post-training quantization",
    8: "Alternative weight representations",
    12: "Transformer components",
    15: "Training and adaptation",
    18: "Inference and evaluation",
}
# Slug, title, baseline, the methods readers will find, optional old draft name,
# start of the papers section. After conversion, headings in the source govern.
plan = [
    ("scalar", "Scalar quantization", "Integer grids, scales and zero points", "Clipping, AWQ, GPTQ, H-Scale", "07-grid", "From absolute"),
    ("formats", "Floating point and microscaling", "Floating-point range and tensor scales", "FP8, MXFP4, NVFP4, MR-GPTQ", "", "FP8 and"),
    ("error", "Quantization error and sensitivity", "Weight, output and task loss", "AdaRound, BRECQ, GuidedQuant, OWQ", "08-curvature", "AdaRound and"),
    ("weights", "Weight-only quantization", "Independent rounding and input statistics", "Optimal Brain Quantization, GPTQ", "09-gptq", "Optimal Brain Quantization"),
    ("activations", "Activation quantization and outliers", "Channel ranges and equivalent rescaling", "AWQ, SmoothQuant, LLM.int8()", "11-scaling", "Weight-only search"),
    ("reconstruction", "Cross-layer error and reconstruction", "Fit a layer on the inputs it will receive", "QEP, GPTAQ, BRECQ, OmniQuant", "10-propagation", "QEP and"),
    ("calibration", "Calibration data", "Random windows and weighted samples", "Self-calibration, CoverCal, FragCal-DC", "", "Self-calibration replaces"),
    ("rotations", "Rotations in transformers", "An orthogonal change of basis", "QuaRot, SpinQuant, online transforms", "12-rotations", "QuaRot and"),
    ("vectors", "Vector and additive quantization", "Nearest vectors and table fitting", "VPTQ, AQLM, QuIP#", "13-codebooks", "VPTQ and"),
    ("allocation", "Mixed precision and sparse exceptions", "Allocate a fixed budget across groups", "OWQ, SpQR, Q-Palette", "14-allocation", "OWQ and"),
    ("binary", "Binary and ternary networks", "Sign projection and optimal zero selection", "XNOR-Net, BiLLM, BitNet b1.58", "", "XNOR-Net"),
    ("attention", "Attention arithmetic", "Quantizing the two attention products", "SageAttention and its successors", "", "SageAttention centers"),
    ("cache", "KV-cache quantization", "Append keys and values at low precision", "KIVI, KVQuant, positional rotations", "15-cache", "KIVI chooses"),
    ("experts", "Mixture-of-experts quantization", "Uniform expert precision and routing", "MoEQuant, EAQuant, AlphaQ", "", "MoEQuant and"),
    ("qat", "Quantization-aware training", "Simulated quantization and gradients", "OmniQuant, LLM-QAT, distillation", "17-training", "OmniQuant learns"),
    ("training", "Low-precision training", "Update error and memory accounting", "Mixed precision, FP8, 8-bit optimizers", "low-precision-training", "Mixed precision separates"),
    ("adapters", "Fine-tuning quantized models", "A frozen base with a trainable residual", "LoRA, QLoRA, LoftQ", "", "LoRA and"),
    ("kernels", "Inference kernels and serving", "Packed products and memory traffic", "QServe, fusion and runtime dispatch", "16-kernels", "QServe reconstructs"),
    ("reasoning", "Quantizing reasoning models", "Token errors and branching trajectories", "ScaleQ and trajectory calibration", "", "ScaleQ and"),
    ("evaluation", "Evaluation and reliability", "Paired decisions and token scoring", "Artifact screening, rebuilds and uncertainty", "18-evaluation", "Broken on Arrival"),
]
labels = ["Core", "Methods", "Future work"]

def prepare():
    for n, (slug,title,base,methods,old,split) in enumerate(plan,1):
        target = HERE / f"{n:02d}-{slug}.md"
        if target.exists():
            continue
        p = HERE / ((old or slug) + ".md")
        if not p.exists():
            print("Pending",p.name)
            continue
        text = p.read_text("utf-8").strip()
        if text.count("## Research | ") < 2:
            print("Pending research",p.name)
            continue
        sections = re.split(r"^## ", text, flags=re.M)
        _, intro = sections[0].strip().split("\n",1)
        out = [f"# {title}",intro.strip(),"## Core"]
        active = 0
        for sec in sections[1:]:
            if sec.startswith(split) and active == 0:
                out.append("## Methods")
                active = 1
            if sec.startswith("Research | "):
                assert active > 0,(p,split)
                if active == 1:
                    out.append("## Future work")
                    active = 2
                sec = sec.removeprefix("Research | ")
            out.append("### " + sec.strip())
        assert active == 2, p
        body = "\n\n".join(out) + "\n"
        # Only move draft files created in this directory, never overwrite another chapter.
        assert target.parent == p.parent == HERE and not target.exists()
        p.rename(target)
        target.write_text(body,encoding="utf-8")

def chapter(n,desc,part):
    slug,title,base,methods = desc[:4]
    path = HERE/f"{n:02d}-{slug}.md"
    if not path.exists():
        return None
    text = path.read_text("utf-8").strip()
    head,*chunks = re.split(r"^## ",text,flags=re.M)
    heading,lead = head.strip().split("\n",1)
    assert heading == "# "+title, (path,heading)
    assert len(chunks)==3, path
    sections = []
    for i,chunk in enumerate(chunks):
        h,*rest = re.split(r"^### ",chunk,flags=re.M)
        assert h.strip()==labels[i] and len(rest)>=1,path
        for j,s in enumerate(rest):
            name,body = s.strip().split("\n",1)
            sections.append(dict(group=i,first=j==0,title=name,body=body.strip()))
    assert sum(s["group"]==2 for s in sections)>=2
    return dict(n=n,key=slug,title=title,base=base,methods=methods,file=path.name,
                lead=lead.strip(),part=part,sections=sections)

def load():
    out=[]
    for n,desc in enumerate(plan,1):
        if n in parts:
            part=parts[n]
        c=chapter(n,desc,part)
        if c:
            out.append(c)
    return out

def write():
    chapters=load()
    pilots=[]
    for p in sorted((HERE/"pilots").glob("*.md")):
        t,b=p.read_text("utf-8").strip().split("\n",1)
        assert t.startswith("## ")
        pilots.append(dict(key=p.stem,title=t[3:].strip(),body=b.strip(),file="pilots/"+p.name))
    with (ROOT/'ptq/literature_index.csv').open(encoding='utf-8-sig',newline='') as fd:
        papers={r["pdf_file"]:r["url"].replace("/abs/","/pdf/") for r in csv.DictReader(fd) if r["pdf_file"]}
    cache=ROOT/"tmp/pdfs"
    cache.mkdir(parents=True,exist_ok=True)
    data=dict(chapters=chapters,pilots=pilots,papers=papers,labels=labels,parts=parts)
    (cache/"book.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    words=sum(len(s['body'].split()) for c in chapters for s in c['sections'])
    print(len(chapters),"chapters,",words,"words,",sum(len(c["sections"]) for c in chapters),"sections")


if __name__ == '__main__':
    write()
