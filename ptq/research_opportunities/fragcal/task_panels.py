"""Independent task-level check of arXiv:2611.11079v1 Tables 46–50, 57–59.

Only the displayed cells are available. Preserve counts on the grid of printed
thousandths and compute differences within (method, seed, task) before averaging.
"""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import re
from statistics import mean

OUT = Path(__file__).resolve().parent
text = (OUT.parents[1] / "inbox/text/FragCal.txt").read_text(encoding="utf-8-sig")
pages = [""] + [" ".join(t.replace("−", "-").split()) for t in re.split(r"--- PDF page \d+ ---", text)[1:]]
assert "2611.11079v1" in pages[1]
seeds = (42,123,456,789)
tasks = ("ARC-C","ARC-E","BoolQ","HellaSwag","LAMBADA","MMLU","OBQA","PIQA","TQA MC1","WinoGrande")
panels = {"selected": ("ARC-C","HellaSwag","MMLU"), "other recipe sources": ("ARC-E","OBQA"),
          "strict": ("BoolQ","LAMBADA","PIQA","TQA MC1","WinoGrande")}
assert sorted(sum(panels.values(), ())) == sorted(tasks)
panels["all"] = tasks


def save(filename, items):
    with (OUT/filename).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0].keys())
        writer.writeheader()
        for item in items:
            writer.writerow({key:round(float(v),6) if isinstance(v,F) else v for key,v in item.items()})


def signflip(values):
    target = abs(sum(values))
    return F(sum(abs(sum(x*y for x,y in zip(values,sign))) >= target
                 for sign in product((-1,1),repeat=len(values))), 2**len(values))


def group(task):
    return next(key for key, group in panels.items() if task in group)


def grab(pg, number, width):
    section = pages[pg].split(f"Table {number}:")[1].split("Table ")[0]
    matches = re.findall(r"("+"|".join(tasks+("AVG",))+r") ((?:\.\d+ ){"+str(width-1)+r"}\.\d+)(?!\d)",section)
    assert [r[0] for r in matches] == [*tasks,"AVG"], (pg,number,matches)
    rr = {task: [F(x) for x in values.split()] for task,values in matches}
    for col in range(width):
        m = mean(rr[t][col] for t in tasks)
        assert abs(m-rr["AVG"][col]) <= F(1,1000)
    return rr


def seventy_b():
    ref = grab(35,47,2)
    readings, detail, summaries, per_seed, leave_out, by_method = [], [], [], [], [], {}
    for method,pg,tbl,width,reported in (("SR-V2",34,46,9,.86),("RTN-opt",35,48,8,.26),("GPTQ",36,49,8,2.33)):
        table = grab(pg,tbl,width)
        by_method[method] = effects = {}
        for task in tasks:
            ds = effects[task] = []
            for i, seed in enumerate(seeds):
                a,b = table[task][i],table[task][i+4]
                delta = 100*(b-a)
                ds.append(delta)
                readings.append(dict(method=method,task=task,group=group(task),seed=seed,
                    pile200=a,fragcal=b,change_pp=delta,bf16=ref[task][0],rtn=ref[task][1],source=f"Table {tbl} p.{pg}"))
            detail.append(dict(method=method,task=task,group=group(task),mean_change_pp=mean(ds),
                mean_contribution_to_ten_task_pp=mean(ds)/10,positive_displayed_pairs=sum(d>0 for d in ds),
                ties=sum(d==0 for d in ds),min_pp=min(ds),max_pp=max(ds)))
        for label, items in panels.items():
            vals = [mean(effects[t][i] for t in items) for i in range(4)]
            within = [mean(effects[t]) for t in items]
            summaries.append(dict(method=method, tasks=label, task_count=len(items),
                mean_change_pp=mean(vals),contribution_to_ten_task_pp=sum(within)/10,
                positive_seed_means=sum(v>0 for v in vals),positive_task_means=sum(v>0 for v in within),
                min_seed_pp=min(vals),max_seed_pp=max(vals),
                rounding_floor_pp=mean(vals)-F(1,10),rounding_ceiling_pp=mean(vals)+F(1,10)))
            for i, seed in enumerate(seeds):
                per_seed.append(dict(method=method,group=label,seed=seed,change_pp=vals[i]))
        total = mean(mean(v) for v in effects.values())
        assert abs(float(total)-reported) <= .101
        for skip in tasks:
            leave_out.append(dict(method=method,omitted=skip,remaining_mean_pp=mean(mean(effects[t]) for t in tasks if t!=skip)))
    assert len(readings)==120 and len(detail)==30 and len(summaries)==12
    save("70b_pairs.csv",readings)
    save("70b_by_task.csv",detail)
    save("70b_groups.csv",summaries)
    save("70b_seeds.csv",per_seed)
    save("70b_leave_one_task_out.csv",leave_out)
    print("W2G128, reconstructed response in pp")
    for r in summaries:
        print(r["method"],r["tasks"],*(round(float(r[k]),5) for k in
              ("mean_change_pp","contribution_to_ten_task_pp","min_seed_pp","max_seed_pp")))
    for method in by_method:
        vals = [r["remaining_mean_pp"] for r in leave_out if r["method"]==method]
        print(method,"leave one task out",float(min(vals)),float(max(vals)))
        print([(r["task"],float(r["mean_change_pp"])) for r in detail if r["method"]==method])
    # How much task mass on the selected group flips the GPTQ vs SR-V2 gain ranking?
    def advantage(items):
        return mean(mean(by_method["SR-V2"][t])-mean(by_method["GPTQ"][t]) for t in items)
    a = advantage(panels["selected"])
    b = advantage([t for t in tasks if t not in panels["selected"]])
    print("SR-V2 minus GPTQ response, selected vs remaining seven",float(a),float(b))
    if a*b<0:
        print("break-even selected-task mass",float(-b/(a-b)))


def w3():
    text = pages[36].split("Table 50:")[1]
    pattern = r"("+"|".join(tasks+("AVG",))+r") " + " ".join([r"(\.\d+) (\.\d+) ([-+]\d+\.\d+)"] * 3)
    found = re.findall(pattern, text)
    assert [r[0] for r in found] == [*tasks,"AVG"]
    out, summary = [], []
    for j, method in enumerate(("AWQ","GPTQ","SR-V2")):
        for row in found:
            task = row[0]
            base,new,d = map(F,row[1+3*j:4+3*j])
            assert abs(100*(new-base)-d) <= F(105,1000)
            if task=="AVG":
                shown = mean(x["change_pp"] for x in out if x["method"]==method)
                # Both deltas have 0.01 pp resolution. Independently rounded
                # averages can differ from the mean of rounded cells by ≤0.01.
                excess = max(F(0),abs(shown-d)-F(1,100))
                summary.append(dict(method=method,displayed_delta_pp=d,mean_of_task_deltas_pp=shown,
                                    mean_lower_pp=shown-F(5,1000),mean_upper_pp=shown+F(5,1000),
                                    printed_lower_pp=d-F(5,1000),printed_upper_pp=d+F(5,1000),
                                    separation_pp=excess))
                continue
            out.append(dict(method=method,task=task,group=group(task),seed=42,pile200=base,fragcal=new,change_pp=d))
        print("W3",method,[(label,float(mean(r["change_pp"] for r in out if r["method"]==method and r["task"] in ts))) for label,ts in panels.items()])
    save("70b_w3_seed42.csv",out)
    save("70b_w3_rounding.csv",summary)
    assert [(r["method"], r["separation_pp"]) for r in summary if r["separation_pp"]] == [("GPTQ",F(2,1000))]


def alternatives():
    models = ["Llama-2-7B","Mistral-7B","Q2.5-7B-Inst","Qwen3-1.7B","Qwen3-8B","Phi-3-mini"]
    t = pages[43].split("Table 57:")[1].split("Six-model mean")[0]
    values = re.findall(r"(\S+) ([+-]\d+\.\d+) ([+-]\d+\.\d+)",t)
    assert [r[0] for r in values] == models
    out = [dict(model=k,reference="Pile-200" if k=="Phi-3-mini" else "Pile-128",
                random_qa_pp=F(a),fragcal_pp=F(b),fragcal_minus_random_qa_pp=F(b)-F(a)) for k,a,b in values]
    ds = [r["fragcal_minus_random_qa_pp"] for r in out]
    for i,row in enumerate(out):
        row["mean_excluding_this_model_pp"] = mean(ds[:i]+ds[i+1:])
    print("Random QA",float(mean(ds)),float(signflip(ds)),[float(v) for v in ds], [float(r["mean_excluding_this_model_pp"]) for r in out])
    save("random_qa.csv",out)
    t = pages[44].split("Table 58:")[1].split("S.4")[0]
    data = re.findall(r"(\S+) ([+-]\d+\.\d+) ([0-4])/4",t)
    assert [r[0].replace("Qwen2.5-7B-Instruct","Q2.5-7B-Inst") for r in data] == models[:-1]
    out = [dict(model=k,mean_change_pp=F(a),positive_seeds=int(b)) for k,a,b in data]
    ds = [r["mean_change_pp"] for r in out]
    assert sum(r["positive_seeds"] for r in out)==19
    print("Supplement",float(mean(ds)),float(signflip(ds)))
    save("supplements.csv",out)
    t = pages[44].split("Table 59:")[1].split("The recorded")[0]
    data = re.findall(r"(42|123|456|789) (\d+) (\d+) (\d+) (\d+) (\d+)",t)
    assert [int(r[0]) for r in data]==list(seeds)
    out = [dict(zip(["seed","MMLU","ARC-C","ARC-E","OBQA","HellaSwag"],map(int,row))) for row in data]
    print("Across-seed counts, not unique items",{key:sum(r[key] for r in out) for key in out[0] if key!="seed"})
    save("overlap_counts.csv",out)


if __name__=="__main__":
    seventy_b()
    w3()
    alternatives()
