"""Summarize the paired token/sequence runs and find a population break-even point."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
with (ROOT/"paired.csv").open(encoding="utf-8", newline="") as f:
    pairs = list(csv.DictReader(f))

out = []
for group in ("32","128"):
    for fit in ("reference","refreshed","static"):
        fields = [fit+"_short",fit+"_long"]
        variants = []
        for weighting in ("token","sequence"):
            subset = [r for r in pairs if r["group"]==group and r["weighting"]==weighting]
            subset.sort(key=lambda r:int(r["seed"]))
            assert [int(r["seed"]) for r in subset] == list(range(32))
            variants.append(np.array([[float(r[k]) for k in fields] for r in subset]))
        token, sequence = variants
        diffs = sequence - token
        # For a mixture with short-domain mass p, the change in expected
        # domain-normalized loss is p*delta_s + (1-p)*delta_l.
        def crossing(averages):
            d_s, d_l = averages[...,0], averages[...,1]
            assert np.all((d_s < 0) & (d_l > 0))
            return d_l/(d_l-d_s)
        resamples = np.random.default_rng(9139).integers(len(diffs),size=(10000,len(diffs)))
        p = crossing(diffs.mean(axis=0))
        lo,hi = np.percentile(crossing(diffs[resamples].mean(axis=1)),[2.5,97.5])
        row = dict(group=group,fit=fit,paired_seeds=len(diffs),break_even_short_share=p,
                   bootstrap_low=lo,bootstrap_high=hi)
        for name,short in [("short",1),("long",0),("balanced",.5),("token_mix",.2)]:
            mix = np.array([short,1-short])
            changes = 100*((sequence @ mix)/(token @ mix)-1)
            row[name+"_change_pct"] = changes.mean()
            row[name+"_wins"] = int(np.sum(changes<0))
        out.append(row)

with (ROOT/"weighting.csv").open("w",encoding="utf-8",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=out[0].keys())
    writer.writeheader()
    writer.writerows(out)
print("Wrote",len(out),"paired weighting comparisons")
