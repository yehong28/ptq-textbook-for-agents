# Extreme Low-Bit Inference in Reasoning Models
methods = ["FP16","2bit","+P","+L","+P + L"]
table(6, "Table 2", [dict(method=m) for m in methods[:2]] + [
    dict(method="2bit",metric="relative accuracy loss",direction="lower"),
    dict(method="2bit",metric="think-closed rate",direction=None)] + [dict(method=m) for m in methods[2:]],[
    (dict(model="Qwen3-32B",benchmark="ARC-Easy",protocol="I. Lowbit-stable"), "94.78±0.22 94.36±0.23 0.44 99.92 94.82±0.22 94.19±0.23 94.61±0.23"),
    (dict(model="Qwen3-32B",benchmark="ARC-C",protocol="I. Lowbit-stable"), "95.22±0.31 93.43±0.37 1.88 99.83 93.77±0.37 93.60±0.37 93.69±0.37"),
    (dict(model="Qwen3-32B",benchmark="GSM8K",protocol="I. Lowbit-stable"), "95.83±0.27 93.33±0.35 2.61 99.77 92.49±0.35 93.48±0.35 92.65±0.35"),
    (dict(model="Qwen3",benchmark="Average",protocol="I. Lowbit-stable"), "95.28 93.71 1.64 99.84 93.70 93.76 93.65"),
    (dict(model="Qwen3-32B",benchmark="PIQA",protocol="II. Precision-sensitive"), "93.74±0.29 88.25±0.38 5.86 99.67 88.52±0.38 88.47±0.38 89.01±0.36"),
    (dict(model="Qwen3-32B",benchmark="StrategyQA",protocol="II. Precision-sensitive"), "78.89±0.89 73.36±0.91 7.01 99.85 73.22±0.91 73.51±0.91 72.93±0.95"),
    (dict(model="Qwen3-32B",benchmark="WinoGrande",protocol="II. Precision-sensitive"), "88.48±0.44 77.51±0.60 12.40 98.03 78.06±0.57 78.45±0.57 78.53±0.57"),
    (dict(model="Qwen3",benchmark="Average",protocol="II. Precision-sensitive"), "87.04 79.71 8.42 99.18 79.93 80.14 80.16"),
    (dict(model="Qwen3-32B",benchmark="MATH-500",protocol="III. Process-degraded"), "93.00±0.72 65.00±1.22 30.11 84.20 80.60±0.92 73.20±1.11 87.20±0.87"),
    (dict(model="Qwen3-32B",benchmark="GPQA",protocol="III. Process-degraded"), "66.16±1.82 42.93±1.82 35.11 80.81 48.15±1.91 52.53±1.82 51.85±1.91"),
    (dict(model="Qwen3-8B",benchmark="ARC-E",protocol="III. Process-degraded"), "94.32±0.23 85.14±0.37 9.73 85.77 89.31±0.32 86.08±0.35 88.34±0.33"),
    (dict(model="Qwen3-8B",benchmark="ARC-C",protocol="III. Process-degraded"), "93.09±0.37 75.60±0.62 18.79 76.02 81.31±0.56 76.45±0.62 80.03±0.60"),
    (dict(model="Qwen3-8B",benchmark="GSM8K",protocol="III. Process-degraded"), "96.13±0.27 52.69±0.69 45.19 27.14 65.73±0.65 74.45±0.60 80.06±0.55"),
    (dict(model="Qwen3-8B",benchmark="PIQA",protocol="III. Process-degraded"), "88.36±0.38 67.63±0.55 23.46 53.10 71.80±0.52 67.79±0.55 72.60±0.52"),
    (dict(model="Qwen3-8B",benchmark="StrategyQA",protocol="III. Process-degraded"), "73.65±0.91 62.74±1.02 14.81 81.08 64.05±1.02 67.54±0.95 68.56±0.95"),
    (dict(model="Qwen3-8B",benchmark="WinoGrande",protocol="III. Process-degraded"), "81.29±0.55 52.41±0.70 35.53 31.97 54.59±0.71 58.33±0.69 58.33±0.69"),
    (dict(model="Qwen3",benchmark="Average",protocol="III. Process-degraded"), "85.75 63.02 26.59 65.01 69.44 69.55 73.37"),
    (dict(model="Qwen3-32B",benchmark="AIME2026",protocol="IV. Collapse / fallback-needed"), "70.00±6.67 16.67±5.77 76.19 66.67 16.67±5.77 36.67±6.67 40.00±6.67"),
    (dict(model="Qwen3-8B",benchmark="MATH-500",protocol="IV. Collapse / fallback-needed"), "92.40±0.72 17.20±0.92 81.39 23.60 26.40±1.06 74.20±1.06 76.20±1.06"),
    (dict(model="Qwen3-8B",benchmark="GPQA",protocol="IV. Collapse / fallback-needed"), "59.09±1.82 17.17±1.34 70.94 31.31 17.17±1.34 47.98±1.82 52.53±1.82"),
    (dict(model="Qwen3",benchmark="Average",protocol="IV. Collapse / fallback-needed"), "73.83 17.01 76.17 40.53 20.08 52.95 56.24"),
],metric="accuracy",unit="%",direction="higher", notes="Per-pair accuracy is mean ± SD over three seeds. Average is a regime macro-average. P is FP16 planning and L loop rescue.")
table(7, "Table 3", [dict(method=m,metric=k) for m in methods for k in ["Mean reasoning length","Median reasoning length"]],[
    (dict(benchmark="I. Lowbit-stable"), "861 689 1027 492 1455 552 736 484 982 547"),
    (dict(benchmark="II. Precision-sensitive"), "396 333 738 283 870 347 373 282 477 343"),
    (dict(benchmark="III. Process-degraded"), "1792 1380 12222 11964 8615 6105 949 754 1568 1085"),
    (dict(benchmark="IV. Collapse / fallback-needed"), "9111 8026 24978 29164 25053 30754 4678 3908 4589 4197"),
],model="Qwen3",unit="tokens",protocol="Macro-average over pairs by regime")
table(7,"Table 4",[dict(method=m,metric=k,unit=u) for i,m in enumerate(["2bit","+L","+P + L"]) for k,u in [
    ("Accuracy" if i==0 else "Gain vs 2bit",None),("Speedup vs FP16 batch 1","×"),("Speedup vs FP16 batch 8","×")]],[
    (dict(benchmark="I. Lowbit-stable",protocol="Weighted by regime, N=4867"), "93.86 2.59 1.43 0.00 3.40 1.93 0.00 2.22 1.36"),
    (dict(benchmark="II. Precision-sensitive",protocol="Weighted by regime, N=3792"), "81.96 1.63 0.90 +0.45 3.08 1.74 +0.63 1.93 1.25"),
    (dict(benchmark="III. Process-degraded",protocol="Weighted by regime, N=9357"), "67.89 0.23 0.22 +5.24 2.21 1.98 +8.80 1.81 1.46"),
    (dict(benchmark="IV. Collapse / fallback-needed",protocol="Weighted by regime, N=728"), "17.17 0.44 0.42 +48.35 1.09 1.03 +51.10 1.08 1.02"),
],model="Qwen3",direction="higher")
coverage("Tables 2–4 including direct 2-bit baselines and regime aggregates. Excludes correlation diagnostics, marker suppression and appendix.")
