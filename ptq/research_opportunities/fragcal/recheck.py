"""Recalculate model-level effects from the rounded tables in arXiv:2611.11079v1."""
import csv
import itertools
import re
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parent
text = (OUT.parents[1]/"inbox/text/FragCal.txt").read_text(encoding="utf-8-sig")
pages = [""] + [" ".join(t.replace("−", "-").split())
                for t in re.split(r"--- PDF page \d+ ---", text)[1:]]
assert "2611.11079v1" in pages[1]
pattern = r"[❍●](\S+) (\S+) (W\S+) Pile-200 ([0-9.]+) ([0-9.]+) ([-+][\d.]+) ([-+][\d.]+)"
seed_pattern = r"[❍●](\S+) (\S+) (42|123|456|789) ([0-9.]+) ([0-9.]+) ([-+][\d.]+)"


def save(filename, records):
    with (OUT/filename).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def signflip(values):
    """Exact two-sided test over model signs. Include ties in the tail."""
    vals = [int(round(val*10000)) for val in values]
    target = abs(sum(vals))
    count = sum(abs(sum(s*x for s,x in zip(signs,vals)))>=target
                for signs in itertools.product((-1,1),repeat=len(vals)))
    return count/(2**len(vals))


def summarize(name, panel, values):
    # t(0.975) at 4 and 5 df. The sample unit is the model.
    n = len(values)
    margin = {5:2.7764451052, 6:2.5705818356}[n]*stdev(values)/sqrt(n)
    drop = [mean(values[:i]+values[i+1:]) for i in range(n)]
    return dict(test=name,panel=panel,models=n,positive=sum(x>0 for x in values),
                mean_pp=round(mean(values),5),t95_lower_pp=round(mean(values)-margin,5),
                t95_upper_pp=round(mean(values)+margin,5),sign_flip_two_sided=signflip(values),
                leave_one_out_min_pp=round(min(drop),5),leave_one_out_max_pp=round(max(drop),5))


records = []
effect = {}
for pg in [14,15]:
    for method,model,fmt,base,new,delta,gc in re.findall(pattern,pages[pg]):
        key = (method,model,fmt)
        assert key not in effect
        effect[key] = float(delta)
        # 2 rounded fractional accuracies and 1 rounded percentage-point delta.
        assert abs((float(new)-float(base))*100 - float(delta)) <= .015001
        keep = key != ("OmniQuant","Mistral-7B","W2G128")
        records.append(dict(method=method,model=model,format=fmt,pile200_accuracy=base,
                            fragcal_accuracy=new,delta_pp=delta,gap_closed_pct=gc,
                            table4_panel=int(keep),source=f"Table 11 p.{pg}"))
assert len(records)==96
save("models.csv",records)
models = sorted(set(k[1] for k in effect))
groups = sorted(set((k[0],k[2]) for k in effect))
assert len(models)==6 and len(groups)==16
summary = []
for method,fmt in groups:
    values = [effect[method,m,fmt] for m in models]
    summary.append(summarize(method+" "+fmt,"all",values))
    if (method,fmt)==("OmniQuant","W2G128"):
        summary.append(summarize(method+" "+fmt,"functional subset",
                                 [effect[method,m,fmt] for m in models if m!="Mistral-7B"]))
matched = []
for m in models:
    sr,oq,gp,aw = [effect[method,m,"W3G128"] for method in ("SR-V2","OmniQuant","GPTQ","AWQ")]
    matched.append(dict(model=m,sr_minus_awq_pp=round(sr-aw,3),
                        iterative_minus_single_pp=round((sr+oq-gp-aw)/2,3)))
save("matched_w3.csv",matched)
for k in ("sr_minus_awq_pp","iterative_minus_single_pp"):
    summary.append(summarize(k,"W3G128", [r[k] for r in matched]))
save("effects.csv",summary)

seeds = []
for pg in (24,25):
    for method,model,seed,base,new,delta in re.findall(seed_pattern,pages[pg]):
        seeds.append(dict(method=method,model=model,seed=seed,pile200_accuracy=base,
                          fragcal_accuracy=new,delta_pp=delta,source=f"Table 23 p.{pg}"))
assert len(seeds)==40
for method in ("RTN-opt","SR-V2"):
    for model in models:
        if model=="Phi-3-mini":
            continue
        subset = [r for r in seeds if (r["method"],r["model"])==(method,model)]
        assert {r["seed"] for r in subset} == {"42","123","456","789"}
        assert abs(mean(float(r["delta_pp"]) for r in subset)-effect[method,model,"W2G128"]) <= .01001
save("paired_seeds.csv",seeds)

# Table 31 continues over a page break with no repeated method label.
tail = pages[27].split("Table 31:")[1] + " " + pages[28].split("H.4 SignRound")[0]
current = ""
proxy = []
for match in re.finditer(r"[❍●](AWQ|GPTQ|OmniQuant|SR-V2|AQLM)|"
                         r"(\S+) ([-+]\d+\.\d+) ([-+]\d+\.\d+)", tail):
    method,model,mse,delta = match.groups()
    if method:
        current = method
        continue
    model = {"Qwen2.5-7B":"Q2.5-7B-Inst","Phi-3":"Phi-3-mini"}.get(model,model)
    fmt = "W3G128" if current in ("AWQ","GPTQ") else "W2-eq." if current=="AQLM" else "W2G128"
    assert abs(effect[current,model,fmt]-float(delta))<.011
    proxy.append(dict(method=current,model=model,format=fmt,mse_change_pct=mse,accuracy_change_pp=delta,
                      higher_error_higher_accuracy=int(float(mse)>0 and float(delta)>0),
                      source="Table 31 pp.27-28"))
assert len(proxy)==len({(r["method"],r["model"]) for r in proxy})==29
save("reconstruction.csv",proxy)
print("Model rows",len(records),"Seed pairs",len(seeds),"Reconstruction rows",len(proxy))
for method in ("AWQ","GPTQ","OmniQuant","SR-V2","AQLM"):
    subset = [r for r in proxy if r["method"]==method]
    print(method, len(subset), sum(r["higher_error_higher_accuracy"] for r in subset))
