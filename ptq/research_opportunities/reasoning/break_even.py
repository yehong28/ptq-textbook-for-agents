"""Recompute resource per correct answer using only the printed paper aggregates."""
import csv
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "research_notes/discovery/reasoning_cost.csv"
RATES = (F(5,4), F(3,2), F(2))


def save(name, data):
    with (HERE/name).open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=data[0].keys())
        writer.writeheader()
        for r in data:
            writer.writerow({k:round(float(v),6) if isinstance(v,F) else v for k,v in r.items()})


def possible_count(percent,n):
    # Tables use whole percentages on n=100 and one decimal on AIME.
    tol = F(1,20) if n==30 or "." in percent else F(1,2)
    values = [k for k in range(n+1) if abs(F(100*k,n)-F(percent)) <= tol]
    if len(values)!=1:
        raise ValueError((percent,n,values))
    return values[0]


def joint_bounds(n,b,q):
    return max(0,b+q-n),min(b,q)


def required_rate(b_tokens, q_tokens, b_good, q_good, overhead=0):
    """Overhead in total baseline token-equivalent time, shared by both arms."""
    remaining = F(q_good,b_good)*(b_tokens+overhead)-overhead
    return F(q_tokens,remaining) if remaining>0 else None


def report(b_tokens,q_tokens,b_good,q_good,n):
    out = dict(prompts=n, bf16_correct=b_good, quant_correct=q_good, bf16_tokens=b_tokens,
               quant_tokens=q_tokens, accuracy_change_pp=F(100*(q_good-b_good),n),
               length_ratio=F(q_tokens,b_tokens), bf16_tokens_per_correct=F(b_tokens,b_good),
               quant_tokens_per_correct=F(q_tokens,q_good))
    for f in (0,1000,4000):
        rate = required_rate(b_tokens,q_tokens,b_good,q_good,f*n)
        out[f"rate_at_overhead_{f}"] = rate if rate is not None else "unreachable"
    for rate in RATES:
        out[f"cost_ratio_at_{float(rate)}x"] = out["rate_at_overhead_0"]/rate
    return out


def run():
    with SOURCE.open(encoding="utf-8-sig",newline="") as f:
        source = list(csv.DictReader(f))
    groups = defaultdict(list)
    tasks, panels = [], []
    seen = set()
    for r in source:
        key=(r["model"],r["method"],int(r["weight_bits"]))
        label=(*key,r["benchmark"])
        assert label not in seen
        seen.add(label)
        n=int(r["sample_n"])
        b,q=[possible_count(r[k+"_accuracy_pct"],n) for k in ("bf16","quant")]
        assert b>0 and q>0
        tb,tq=[int(r[k+"_mean_reasoning_tokens"])*n for k in ("bf16","quant")]
        assert abs(float(F(tq,tb))-float(r["derived_decode_break_even_ratio"])) < .000006
        lower,upper = joint_bounds(n,b,q)
        row=dict(model=key[0], method=key[1], bits=key[2], task=r["benchmark"],
                 **report(tb,tq,b,q,n), jointly_correct_min=lower, jointly_correct_max=upper,
                 lost_min=b-upper, lost_max=b-lower, gained_min=q-upper, gained_max=q-lower)
        groups[key].append(row)
        tasks.append(row)
    assert len(tasks)==96 and len(groups)==16
    for key,group in groups.items():
        assert len(group)==6
        total = {k:sum(r[k] for r in group) for k in
                 ("bf16_tokens","quant_tokens","bf16_correct","quant_correct","prompts")}
        panel = report(*total.values())
        assert panel["prompts"]==530
        panels.append(dict(model=key[0],method=key[1],bits=key[2],**panel,
             macro_accuracy_change_pp=mean(r["accuracy_change_pp"] for r in group),
             macro_length_ratio=mean(r["length_ratio"] for r in group),
             joint_correct_min=sum(r["jointly_correct_min"] for r in group),
             joint_correct_max=sum(r["jointly_correct_max"] for r in group)))
    save("task_thresholds.csv",tasks)
    save("panel_thresholds.csv",panels)
    for rate in RATES:
        print(str(float(rate))+"x", "cells above time parity",sum(r["length_ratio"]>rate for r in tasks),
              "above cost parity",sum(r["rate_at_overhead_0"]>rate for r in tasks),
              "faster yet costlier",sum(r["length_ratio"]<rate<r["rate_at_overhead_0"] for r in tasks),
              "panels above cost parity",sum(r["rate_at_overhead_0"]>rate for r in panels))
    return tasks,panels


if __name__=="__main__":
    run()
