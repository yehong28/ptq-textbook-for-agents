# xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction
tasks = [dict(benchmark="RULER / " + task, metric="accuracy") for task in "N-S1 N-S2 N-MK1 N-MK2 N-MQ N-MV QA-1 QA-2 VT FWE Avg.".split()]
comp = dict(benchmark="KV cache", metric="compression rate")
table(6, "Table 1", [comp] + tasks, [
    (dict(method="Full Attn", model="Llama-3.1-8B-Instruct"), "1.00 100.00 100.00 98.96 97.92 98.96 97.66 83.33 59.38 97.29 85.42 91.89"),
    (dict(method="KIVI-2", model="Llama-3.1-8B-Instruct", notes="Intra-layer"), "7.10 100.00 96.88 98.96 90.63 91.41 89.58 80.21 55.21 81.46 84.38 86.87"),
    (dict(method="PyramidKV", model="Llama-3.1-8B-Instruct", notes="Intra-layer"), "8.00 100.00 100.00 100.00 96.88 100.00 98.44 83.33 57.29 95.42 68.06 89.94"),
    (dict(method="SnapKV", model="Llama-3.1-8B-Instruct", notes="Intra-layer"), "8.00 100.00 100.00 98.96 94.79 100.00 97.66 83.33 58.33 95.00 68.75 89.68"),
    (dict(method="Single SVD", model="Llama-3.1-8B-Instruct", notes="Intra-layer"), "8.40 25.00 51.04 61.46 96.88 28.91 44.79 47.92 36.46 3.54 61.11 45.71"),
    (dict(method="MiniCache", model="Llama-3.1-8B-Instruct", notes="Inter-layer"), "1.30 89.58 66.67 43.75 10.42 14.06 21.35 61.46 35.42 49.38 58.33 45.04"),
    (dict(method="xKV (Ours)", model="Llama-3.1-8B-Instruct", notes="Inter-layer"), "8.03 100.00 96.88 97.92 97.92 96.09 96.62 78.13 56.25 86.67 78.47 88.50"),
    (dict(method="Full Attn", model="Qwen3-4B-Instruct-2507"), "1.00 100.00 100.00 98.96 100.00 100.00 100.00 70.83 60.42 98.96 92.71 92.19"),
    (dict(method="KIVI-2", model="Qwen3-4B-Instruct-2507", notes="Intra-layer"), "7.10 100.00 93.75 85.42 67.71 93.23 86.98 68.75 56.25 84.17 89.93 82.62"),
    (dict(method="PyramidKV", model="Qwen3-4B-Instruct-2507", notes="Intra-layer"), "8.00 100.00 100.00 98.96 67.71 99.74 99.74 72.92 60.42 98.96 84.03 88.25"),
    (dict(method="SnapKV", model="Qwen3-4B-Instruct-2507", notes="Intra-layer"), "8.00 100.00 100.00 98.96 87.50 99.74 99.48 69.79 60.42 99.17 87.15 90.22"),
    (dict(method="Single SVD", model="Qwen3-4B-Instruct-2507", notes="Intra-layer"), "8.40 67.71 53.13 40.63 47.92 19.79 8.85 35.42 34.38 61.88 72.22 44.19"),
    (dict(method="MiniCache", model="Qwen3-4B-Instruct-2507", notes="Inter-layer"), "1.30 8.33 0.00 0.00 0.00 0.00 0.26 10.42 13.54 14.58 26.04 7.32"),
    (dict(method="xKV (Ours)", model="Qwen3-4B-Instruct-2507", notes="Inter-layer"), "8.03 100.00 98.96 88.54 97.92 95.57 96.62 62.50 45.83 95.00 89.58 87.05"),
    (dict(method="Full Attn", model="Qwen2.5-14B-Instruct-1M"), "1.00 100.00 100.00 100.00 98.96 100.00 98.96 80.21 64.58 99.58 91.32 93.36"),
    (dict(method="KIVI-2", model="Qwen2.5-14B-Instruct-1M", notes="Intra-layer"), "6.40 100.00 98.96 95.83 88.54 98.18 92.97 78.13 64.58 97.71 89.58 90.45"),
    (dict(method="PyramidKV", model="Qwen2.5-14B-Instruct-1M", notes="Intra-layer"), "6.00 100.00 100.00 100.00 81.25 99.74 97.14 83.33 64.58 99.58 86.11 91.17"),
    (dict(method="SnapKV", model="Qwen2.5-14B-Instruct-1M", notes="Intra-layer"), "6.00 100.00 100.00 100.00 84.38 99.74 95.57 81.25 65.63 99.79 90.28 91.66"),
    (dict(method="Single SVD", model="Qwen2.5-14B-Instruct-1M", notes="Intra-layer"), "6.35 94.79 66.67 83.33 98.96 82.81 66.15 48.96 50.00 46.04 80.21 71.79"),
    (dict(method="MiniCache", model="Qwen2.5-14B-Instruct-1M", notes="Inter-layer"), "1.30 35.42 12.50 13.54 2.08 1.82 1.56 20.83 30.21 1.46 18.40 13.78"),
    (dict(method="xKV (Ours)", model="Qwen2.5-14B-Instruct-1M", notes="Inter-layer"), "6.21 100.00 97.92 100.00 98.96 100.00 91.93 71.88 60.42 95.00 85.76 90.19"),
], protocol="64K context", direction="higher")
table(7, "Table 2", [comp, dict(benchmark="GPU memory", metric="effective reduction")] + tasks, [
    (dict(method="Full Attn"), "1.00 - 100.00 100.00 98.96 97.92 98.96 97.66 83.33 59.38 97.29 85.42 91.89"),
    (dict(method="Quest"), "1.00 8.00 93.75 90.63 96.88 87.50 94.27 85.42 83.33 57.29 77.71 81.94 84.87"),
    (dict(method="ShadowKV"), "1.64 9.08 100.00 100.00 98.96 97.92 96.88 94.53 82.29 60.42 66.04 74.65 87.17"),
    (dict(method="xK-SR (Ours)"), "1.63 8.90 100.00 100.00 98.96 97.92 98.44 95.31 83.33 60.42 87.92 74.65 89.70"),
    (dict(method="ShadowKV‡", notes="Also compresses the value cache"), "5.51 - 100.00 76.04 75.00 97.92 54.43 45.83 81.25 57.29 47.29 74.31 70.94"),
    (dict(method="xKV-SR (Ours)", notes="Compression printed as 5.352 here and 5.35× in the prose."), "5.352 - 100.00 100.00 98.96 97.92 98.44 95.57 82.29 60.42 87.29 76.04 89.69"),
], model="Llama-3.1-8B-Instruct", protocol="64K context, selective reconstruction comparison", direction="higher")
coverage("Main-body Tables 1–2. Parentheses in Table 2 denote effective GPU memory reduction including offloading. The 5.352 compression entry is preserved as printed. No figure or appendix data.")
