"""Transcribed public scores, percentage points. Standard library only.

Emit one row per task and a comparison of reported and recomputed means.
A difference is always candidate minus reference. This is table arithmetic.
"""
from pathlib import Path
from math import isclose
from statistics import mean
import csv

ROOT = Path(__file__).resolve().parent
panels = {
    "BitsMoE": ("2606.00079", 7, "HellaSwag ARC-E MathQA MMLU OpenBookQA WinoGrande GSM8K"),
    "GSQ": ("2604.18556", 8, "ARC-C ARC-E HellaSwag PIQA WinoGrande"),
    "RTAQ": ("2611.37751", 8, "GSM8K AIME25 AIME26 GPQA-strict GPQA-flex LCB"),
}
# Each tuple has a paper, a checkpoint, then 3 or more Table 1 rows
# with the named GEMQ comparison from BitsMoE Table 3.
# First row is FP, last row is the named candidate, final cell is printed mean.
groups = [
    ("BitsMoE", "Qwen3-30B-A3B-Base", [
        ("FP16", 81.35,79.80,60.03,78.77,45.00,72.85,83.47,71.61),
        ("GPTQ-2", 70.16,59.97,24.89,39.17,39.40,60.62,4.32,42.65),
        ("HQQ-2", 63.05,37.33,33.17,48.82,36.40,60.85,22.67,43.18),
        ("GEMQ-2", 78.68,81.44,41.61,64.26,44.00,74.35,46.10,61.49),
        ("BitsMoE-1.9", 68.57,77.99,51.22,61.78,38.60,69.53,66.87,62.08),
        ("BitsMoE-3", 78.58,79.88,56.21,75.64,46.80,74.27,82.64,70.57),
        ("BitsMoE-2", 70.43,80.18,52.86,64.36,41.00,70.17,71.04,64.29)]),
    ("BitsMoE", "Qwen3-Next-80B-A3B-Instruct", [
        ("FP16", 82.72,84.64,63.85,84.53,44.20,76.80,77.18,73.42),
        ("GPTQ-2", 70.24,84.30,27.47,54.63,38.60,65.59,18.35,51.31),
        ("HQQ-2", 78.73,83.50,50.95,79.68,43.80,70.40,66.49,67.65),
        ("BitsMoE-1.9", 77.45,83.42,61.74,79.11,44.40,75.22,70.28,70.23),
        ("BitsMoE-3", 81.23,85.35,63.25,83.79,44.20,76.16,77.03,73.00),
        ("BitsMoE-2", 78.05,83.92,61.71,79.95,44.60,74.90,71.80,70.70)]),
    ("GSQ", "Llama-3.1-8B-Instruct", [
        ("FP",55.12,79.63,79.16,80.85,73.80,73.71),
        ("GPTQ-2.25",24.91,27.61,30.50,52.83,51.78,37.53),
        ("QTIP-2.00",50.68,75.42,75.02,78.18,70.09,69.88),
        ("GSQ-2.13",48.12,72.35,73.42,78.07,70.80,68.55)]),
    ("GSQ", "Llama-3.1-70B-Instruct", [
        ("FP",63.48,83.92,84.58,83.95,79.01,78.99),
        ("GPTQ-2.25",38.23,58.63,60.11,72.80,57.14,57.38),
        ("QTIP-2.00",61.69,81.69,82.95,82.43,77.51,77.25),
        ("GSQ-2.13",58.87,79.55,82.11,81.07,76.24,75.57)]),
    ("RTAQ", "Qwen3.6-35B-A3B", [
        ("BF16",96.8,91.1,91.1,82.3,83.0,77.6,87.85),
        ("GPTQ-2.250",95.7,80.0,81.1,71.2,72.9,50.1,75.79),
        ("MC-MoE-2.358",96.3,88.9,85.6,71.9,72.6,72.3,83.07),
        ("GSQ-2.125",96.0,84.4,86.7,79.8,80.6,66.4,82.74),
        ("TileQ-2.320",95.2,82.2,86.7,73.7,71.7,49.4,77.24),
        ("RTAQ-2.022",96.6,90.0,93.3,78.6,79.3,70.2,85.81)]),
    ("RTAQ", "Nemotron-3-Nano-30B-A3B", [
        ("BF16",96.1,87.8,90.0,72.7,73.1,66.2,82.60),
        ("GPTQ-2.250",94.7,85.6,80.0,58.9,59.4,51.9,74.27),
        ("MC-MoE-2.358",94.2,81.1,84.4,63.8,63.8,58.0,76.30),
        ("GSQ-2.125",93.6,82.2,82.2,38.2,37.7,60.1,71.21),
        ("TileQ-2.301",94.0,81.1,74.4,60.6,60.4,52.2,72.44),
        ("RTAQ-2.025",94.3,81.1,85.6,67.2,67.0,60.3,77.68)]),
    ("RTAQ", "Qwen3-Next-80B-A3B-Thinking", [
        ("BF16",96.6,85.6,88.9,75.6,75.3,68.2,82.95),
        ("GPTQ-2.250",96.1,78.9,87.8,65.2,63.3,58.3,77.07),
        ("MC-MoE-2.358",96.1,84.4,91.1,59.6,58.8,57.8,77.72),
        ("GSQ-2.125",96.4,83.3,84.4,62.3,58.2,56.0,76.07),
        ("TileQ-2.307",96.1,80.0,87.8,68.2,68.7,61.6,78.79),
        ("RTAQ-2.016",96.4,84.4,88.9,72.2,70.5,64.1,81.03)]),
]


def write(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def build():
    cells, results = [], []
    for paper, model, rows in groups:
        aid, page, columns = panels[paper]
        tasks = columns.split()
        candidate = rows[-1]
        for row in rows:
            extra = row[0]=="GEMQ-2"
            source = f"https://arxiv.org/pdf/{aid}#page={8 if extra else page}"
            scores = row[1:-1]
            assert len(scores) == len(tasks) and all(0 <= x <= 100 for x in scores)
            delta = [a-b for a,b in zip(candidate[1:-1],scores)]
            paired = delta[:3] + [mean(delta[3:5]),delta[5]] if paper == "RTAQ" else delta
            names = tasks[:3] + ["GPQA",tasks[5]] if paper == "RTAQ" else tasks
            gap = sum(paired)
            major = sorted(range(len(paired)), key=lambda i: paired[i], reverse=gap>=0)
            assert isclose(mean(paired),candidate[-1]-row[-1],abs_tol=.02001)
            ident = dict(paper=paper, model=model, row=row[0], table=3 if extra else 1)
            for task, score, diff in zip(tasks,scores,delta):
                cells.append(dict(**ident, task=task, score_pct=score,
                                  candidate=candidate[0], candidate_minus_row_pp=round(diff,4),
                                  source=source))
            if paper == "RTAQ":
                strict, flex = mean(scores[:4]+scores[5:]), mean(scores[:3]+scores[4:])
                half = (strict+flex)/2
            else:
                strict = flex = half = None
            tolerance = 0.055001 if paper == "RTAQ" else 0.010001
            checks = {k: v for k,v in (("all",mean(scores)),("strict",strict),("flex",flex),("mean_of_extractors",half)) if v is not None}
            matches = [k for k,v in checks.items() if isclose(row[-1],v,abs_tol=tolerance)]
            results.append(dict(**ident, printed=row[-1], equal_columns=round(mean(scores),5),
                                strict_once=round(strict,5) if strict is not None else "",
                                flex_once=round(flex,5) if flex is not None else "",
                                averaged_extractors_once=round(half,5) if half is not None else "",
                                compatible_with_rounding="|".join(matches) or "none",
                                paper_weighted_diff_pp=round(mean(paired),5),
                                strongest_gain_task=names[paired.index(max(paired))] if gap else "",
                                diff_omitting_strongest_gain_pp=round((gap-max(paired))/(len(paired)-1),5),
                                top3_along_gap="|".join(names[i] for i in major[:3]) if gap else "",
                                top3_fraction_of_signed_gap=round(sum(paired[i] for i in major[:3])/gap,5) if gap else "",
                                candidate=candidate[0], candidate_minus_row_equal_columns_pp=round(mean(delta),5),
                                candidate_minus_row_omitting_best_column_pp=round((sum(delta)-max(delta))/(len(delta)-1),5),
                                source=source))
    write("task_scores.csv", cells)
    write("means.csv", results)
    print(len(cells), "task entries,", len(results), "means")
    for r in results:
        if r["paper"] == "RTAQ" or r["compatible_with_rounding"] == "none":
            print(*list(r.values())[:9])


if __name__ == "__main__":
    build()
