# DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation
def run(method, bit):
    rate = {"2.5": "2.75", "3": "3.25"}[bit] if method == "AMQ" else bit
    return dict(method=method, effective_bits=rate, protocol="Average bit panel " + bit)


models = "Qwen3-4B Qwen3-8B Qwen3-32B Qwen2.5-7B Qwen2.5-14B Llama3.1-8B Llama2-13B Gemma2-9B".split()
datasets = ["ARC-C", "ARC-E", "Hella.", "PIQA", "Wino.", "BoolQ", "Avg."]
acc = dict(shots="0", metric="accuracy", unit="%", direction="higher")
table(7, "Table 1", [dict(benchmark=b) for b in datasets], [
    (run("FP reference", "16"), "60.84 82.91 82.65 81.77 73.01 86.39 77.93"),
    (run("RTN", "2"), "26.54 30.51 30.35 53.32 50.67 39.63 38.50"),
    (run("GPTQ", "2"), "27.05 32.58 40.44 55.44 51.07 52.72 43.22"),
    (run("SliM", "2"), "35.41 49.54 61.76 67.08 60.77 72.81 57.90"),
    (run("DepthQuant", "2"), "48.89 71.63 70.04 74.10 66.30 85.96 69.49"),
    (run("SignRoundV2", "2.5"), "54.78 78.54 72.98 77.53 71.67 87.06 73.76"),
    (run("AMQ", "2.5"), "54.44 78.62 74.06 77.64 65.27 74.65 70.78"),
    (run("DepthQuant", "2.5"), "57.42 78.28 78.42 78.56 71.27 86.42 75.06"),
], model="Qwen3-32B", notes="Low-bit per-task panel. AMQ uses the native rate described in Table 2.", **acc)
ppl = dict(metric="perplexity", direction="lower")
corpora = ["WikiText-2", "C4"]
table(8, "Table 2", [dict(model=m, benchmark=b) for m in models[:4] for b in corpora], [
    (run("FP reference", "16"), "13.64 19.83 9.72 15.42 7.61 12.45 6.85 11.88"),
    (run("SignRoundV2", "2.5"), "33.30 35.27 21.07 24.04 13.19 21.12 11.10 17.18"),
    (run("AMQ", "2.5"), "27.10 34.93 16.18 23.27 10.56 16.02 10.10 16.02"),
    (run("DepthQuant", "2.5"), "16.10 25.27 12.13 20.20 8.94 15.40 8.31 15.53"),
    (run("RTN", "3"), "22.51 33.23 13.50 20.82 24.30 34.81 12.09 18.40"),
    (run("GPTQ", "3"), "15.42 22.72 11.03 17.72 8.93 14.94 7.83 13.66"),
    (run("SliM", "3"), "15.52 22.42 11.50 18.38 8.43 13.90 7.67 13.44"),
    (run("SignRoundV2", "3"), "19.43 26.82 13.11 19.68 10.42 15.93 9.30 15.36"),
    (run("AMQ", "3"), "17.40 24.18 11.98 18.05 8.79 13.87 7.95 13.22"),
    (run("DepthQuant", "3"), "14.50 21.54 10.64 17.09 8.19 13.68 7.45 13.10"),
], **ppl)
table(8, "Table 2", [dict(model=m, benchmark=b) for m in models[4:] for b in corpora], [
    (run("FP reference", "16"), "5.29 10.35 6.24 9.54 4.88 6.73 6.80 11.32"),
    (run("SignRoundV2", "2.5"), "9.72 14.88 12.18 18.02 6.70 9.17 9.36 14.41"),
    (run("AMQ", "2.5"), "8.46 13.87 11.69 17.79 6.17 8.48 9.60 15.22"),
    (run("DepthQuant", "2.5"), "7.07 12.97 8.98 16.30 5.78 8.73 8.06 14.21"),
    (run("RTN", "3"), "7.63 12.97 10.87 17.05 5.52 7.58 8.68 13.74"),
    (run("GPTQ", "3"), "6.69 12.03 14.56 15.67 5.33 7.58 7.49 12.73"),
    (run("SliM", "3"), "6.45 11.80 7.58 13.27 5.26 7.51 7.39 12.58"),
    (run("SignRoundV2", "3"), "8.57 13.65 10.23 15.70 5.51 7.55 7.93 12.66"),
    (run("AMQ", "3"), "6.60 11.50 7.98 12.57 5.34 7.30 7.88 12.74"),
    (run("DepthQuant", "3"), "6.22 11.35 7.33 13.01 5.23 7.43 7.24 12.28"),
], **ppl)
avg = dict(benchmark="Six-task average", **acc)
table(8, "Table 3", [dict(model=m) for m in models], [
    (run("FP reference", "16"), "71.22 74.06 77.93 74.10 77.25 75.91 73.30 79.21"),
    (run("SignRoundV2", "2.5"), "60.43 66.07 73.76 67.20 70.86 66.85 69.12 72.51"),
    (run("AMQ", "2.5"), "58.03 64.70 70.78 67.50 71.31 66.80 69.71 70.64"),
    (run("DepthQuant", "2.5"), "64.86 66.88 75.06 69.52 74.27 66.73 68.83 73.22"),
    (run("RTN", "3"), "58.86 66.57 68.97 67.00 73.50 67.11 71.03 75.40"),
    (run("GPTQ", "3"), "63.13 69.51 73.98 70.34 75.28 66.59 71.62 76.90"),
    (run("SliM", "3"), "64.95 67.52 75.71 71.62 75.86 67.07 70.55 76.71"),
    (run("SignRoundV2", "3"), "65.52 71.64 75.78 71.65 72.65 70.82 71.75 76.65"),
    (run("AMQ", "3"), "64.59 70.51 75.17 70.92 76.39 71.96 72.12 76.08"),
    (run("DepthQuant", "3"), "67.37 71.95 76.80 72.98 76.48 72.54 72.10 77.04"),
], **avg)
table(9, "Table 4", [dict(model=m, benchmark=b) for m in models for b in corpora], [
    (run("RTN", "2"), "2.51e5 2.65e5 1.05e6 1.08e6 1.13e5 8.35e4 5.04e5 5.21e5 8.12e4 8.98e4 7.52e5 2.96e5 122.35 131.75 1.69e4 6.19e3"),
    (run("GPTQ", "2"), "150.03 471.25 59.03 120.75 29.36 69.99 28.63 122.57 26.46 77.49 275.50 8.35e3 14.04 26.23 20.65 60.39"),
    (run("SliM", "2"), "29.37 55.89 26.28 56.07 13.81 26.97 14.84 48.81 13.63 25.87 30.12 171.87 9.26 18.60 13.62 31.20"),
    (run("DepthQuant", "2"), "21.72 37.60 18.67 40.39 12.04 23.48 12.69 31.83 11.32 22.69 26.18 124.92 8.17 13.84 12.48 26.51"),
], **ppl)
table(9, "Table 5", [dict(model=m) for m in models], [
    (run("RTN", "2"), "37.11 37.51 38.50 38.33 37.70 35.80 39.36 40.33"),
    (run("GPTQ", "2"), "37.40 37.47 43.22 41.29 42.57 36.58 39.50 48.33"),
    (run("SliM", "2"), "44.10 46.05 57.90 48.65 55.11 36.16 48.97 55.93"),
    (run("DepthQuant", "2"), "51.18 57.12 69.49 57.75 63.82 41.15 54.49 60.58"),
], **avg)

ablation = [dict(benchmark=b, **ppl) for b in corpora] + [avg]
ablation += [dict(benchmark=b, metric="change in perplexity", direction="lower") for b in corpora]
ablation += [dict(benchmark="Six-task average", metric="change in accuracy", shots="0", direction="higher")]
table(9, "Table 6", ablation, [
    (dict(method="Short-Depth Response Scoring", model="Qwen3-8B"), "10.80 17.55 69.79 - - -"),
    (dict(method="+ Full-Depth Allocation", model="Qwen3-8B"), "10.79 17.23 69.99 −0.01 −0.32 +0.20"),
    (dict(method="+ per-row range refinement (DepthQuant)", model="Qwen3-8B"), "10.64 17.09 71.95 −0.16 −0.46 +2.16"),
    (dict(method="Short-Depth Response Scoring", model="Qwen3-32B"), "8.65 14.66 73.26 - - -"),
    (dict(method="+ Full-Depth Allocation", model="Qwen3-32B"), "8.56 14.31 74.55 −0.09 −0.35 +1.29"),
    (dict(method="+ per-row range refinement (DepthQuant)", model="Qwen3-32B"), "8.19 13.68 76.80 −0.46 −0.98 +3.54"),
    (dict(method="Short-Depth Response Scoring", model="Llama-2-13B"), "5.27 7.50 71.26 - - -"),
    (dict(method="+ Full-Depth Allocation", model="Llama-2-13B"), "5.27 7.48 71.32 0.00 −0.02 +0.06"),
    (dict(method="+ per-row range refinement (DepthQuant)", model="Llama-2-13B"), "5.23 7.43 72.10 −0.04 −0.07 +0.84"),
], protocol="Cumulative additions at a requested average of 3 bit")
coverage("Main-body Tables 1–6. Uses native AMQ rates given in Table 2 while preserving the comparison budget. Table 6 records the printed changes from the first setting. Excludes figures and appendix results.")
