# SqueezeLLM: Dense-and-Sparse Quantization
def config(method, avg, bits=None, panel=None, vicuna=False):
    row = dict(method=method, effective_bits=avg)
    if bits:
        row["weight_bits"] = bits
    if panel:
        row["protocol"] = panel+" comparison"
    if "g128" in method:
        row["group_size"] = "128"
    if method.startswith("GPTQ"):
        row["notes"] = "No activation ordering" if "no reorder" in method else "Activation ordering"
    if method.startswith("SqueezeLLM"):
        row["calibration"] = "100 random samples from "+("Vicuna" if vicuna else "C4")+" training set for sensitivity"
        row["mixed_precision"] = "0.05% sensitive and 0.4% outliers" if "0.45%" in method else "Dense only"
    if method == "SpQR":
        row["notes"] = "Speedup marked with a dagger"
    return row

ppl = dict(metric="perplexity", direction="lower")
c4 = dict(benchmark="C4", **ppl)
mem = dict(metric="peak memory", direction="lower", unit="GB")
cols = [
    dict(benchmark="Model compression", metric="compression rate", direction="higher", unit="×"),
    c4, dict(benchmark="WikiText-2", **ppl),
    dict(benchmark="Generation", metric="speedup", direction="higher", unit="×"),
    dict(benchmark="Generation", **mem),
]
table(7, "Table 1", cols, [
    (config("Baseline", "16", "16", panel="3-bit"), "- 7.08 5.68 1 12.7"),
    (config("Baseline", "16", "16", panel="4-bit"), "- 7.08 5.68 1 12.7"),
    (config("RTN", "3", "3", panel="3-bit"), "5.33 28.26 25.61 2.3 2.9"),
    (config("RTN", "4", "4", panel="4-bit"), "4.00 7.73 6.29 2.0 3.7"),
    (config("GPTQ", "3", "3", panel="3-bit"), "5.33 9.55 7.55 2.3 2.9"),
    (config("GPTQ", "4", "4", panel="4-bit"), "4.00 7.43 5.94 2.0 3.7"),
    (config("SpQR", "3.94", "4", panel="4-bit"), "4.06 7.28 5.87 1.2 N/A"),
    (config("SqueezeLLM", "3.02", "3", panel="3-bit"), "5.29 7.75 6.32 2.1 2.9"),
    (config("SqueezeLLM", "4.05", "4", panel="4-bit"), "3.95 7.21 5.79 1.8 3.8"),
    (config("GPTQ (g128, no reorder)", "3.24", "3", panel="3-bit"), "4.93 10.09 8.85 2.0 3.0"),
    (config("GPTQ (g128, no reorder)", "4.24", "4", panel="4-bit"), "3.77 7.80 6.07 1.6 3.8"),
    (config("GPTQ (g128)", "3.24", "3", panel="3-bit"), "4.93 7.89 6.27 0.2 3.0"),
    (config("GPTQ (g128)", "4.24", "4", panel="4-bit"), "3.77 7.21 5.78 0.4 3.8"),
    (config("AWQ (g128)", "3.24", "3", panel="3-bit"), "4.93 7.90 6.44 2.0 3.0"),
    (config("AWQ (g128)", "4.24", "4", panel="4-bit"), "3.77 7.22 5.82 1.6 3.8"),
    (config("SqueezeLLM (0.45%)", "3.24", "3", panel="3-bit"), "4.93 7.56 6.13 1.9 3.1"),
    (config("SqueezeLLM (0.45%)", "4.27", "4", panel="4-bit"), "3.75 7.18 5.77 1.7 4.0"),
], model="LLaMA-7B")
table(7, "Table 1", cols, [
    (config("Baseline", "16", "16", panel="3-bit"), "- 6.61 5.09 1 24.6"),
    (config("Baseline", "16", "16", panel="4-bit"), "- 6.61 5.09 1 24.6"),
    (config("RTN", "3", "3", panel="3-bit"), "5.33 13.24 11.78 2.7 5.3"),
    (config("RTN", "4", "4", panel="4-bit"), "4.00 6.99 5.53 2.3 6.8"),
    (config("GPTQ", "3", "3", panel="3-bit"), "5.33 8.22 6.22 2.7 5.3"),
    (config("GPTQ", "4", "4", panel="4-bit"), "4.00 6.84 5.29 2.3 6.8"),
    (config("SpQR", "3.96", "4", panel="4-bit"), "4.04 6.72 5.22 1.2 N/A"),
    (config("SqueezeLLM", "3.02", "3", panel="3-bit"), "5.30 7.08 5.60 2.4 5.4"),
    (config("SqueezeLLM", "4.04", "4", panel="4-bit"), "3.96 6.71 5.18 2.0 6.9"),
    (config("GPTQ (g128, no reorder)", "3.25", "3", panel="3-bit"), "4.92 7.16 5.53 2.2 5.7"),
    (config("GPTQ (g128, no reorder)", "4.25", "4", panel="4-bit"), "3.77 6.71 5.18 1.9 7.2"),
    (config("GPTQ (g128)", "3.25", "3", panel="3-bit"), "4.92 7.12 5.47 0.2 5.6"),
    (config("GPTQ (g128)", "4.25", "4", panel="4-bit"), "3.77 6.70 5.17 0.4 7.0"),
    (config("AWQ (g128)", "3.25", "3", panel="3-bit"), "4.92 7.08 5.52 2.2 5.7"),
    (config("AWQ (g128)", "4.25", "4", panel="4-bit"), "3.77 6.70 5.21 1.9 7.2"),
    (config("SqueezeLLM (0.45%)", "3.24", "3", panel="3-bit"), "4.94 6.92 5.45 2.2 5.8"),
    (config("SqueezeLLM (0.45%)", "4.26", "4", panel="4-bit"), "3.76 6.68 5.17 1.9 7.3"),
], model="LLaMA-13B")

models = [("7B","v1.1"),("13B","v1.1"),("7B","v1.3"),("13B","v1.3"),("33B","v1.3")]
vicuna = [dict(model="Vicuna-"+m, checkpoint=version, **metric)
          for m,version in models for metric in [
              dict(metric="weighted accuracy", direction="higher", unit="%", shots="0"), mem]]
table(8, "Table 2", vicuna, [
    (config("Baseline", "16", vicuna=True), "39.1 12.7 41.2 24.6 40.2 12.7 43.3 24.6 49.5 OOM"),
    (config("AWQ (g128)", "4.25", vicuna=True), "38.0 3.8 40.4 7.2 39.6 3.8 42.2 7.2 49.5 17.2"),
    (config("SqueezeLLM", "4.05", vicuna=True), "38.8 3.8 39.2 6.9 39.3 3.8 44.1 6.9 48.0 17.5"),
    (config("SqueezeLLM (0.45%)", "4.26", vicuna=True), "39.4 4.0 41.0 7.3 39.5 4.0 43.8 7.3 49.9 18.7"),
    (config("AWQ (g128)", "3.25", vicuna=True), "36.5 3.0 37.6 5.7 37.4 3.0 40.7 5.7 46.4 13.2"),
    (config("SqueezeLLM", "3.02", vicuna=True), "36.0 2.9 37.2 5.4 35.1 2.9 40.5 5.4 46.2 12.5"),
    (config("SqueezeLLM (0.45%)", "3.24", vicuna=True), "37.7 3.1 39.4 5.8 37.6 3.1 40.8 5.8 47.7 14.7"),
], benchmark="MMLU")

generation = dict(benchmark="128-token generation", hardware="A6000 GPU", evaluator="Torch CUDA profiler")
llama = [dict(model="LLaMA-"+m, **metric) for m in ["7B","13B","30B","65B"]
         for metric in [c4, dict(metric="latency", direction="lower", unit="s", **generation), {**generation, **mem}]]
table(9, "Table 3", llama, [
    (config("Baseline", "16", "16"), "7.08 3.2 12.7 6.61 5.6 24.6 5.98 OOM OOM 5.62 OOM OOM"),
    (config("GPTQ", "3", "3"), "9.55 1.4 2.9 8.22 2.1 5.3 7.31 4.0 12.3 6.70 6.7 24.0"),
    (config("SqueezeLLM", "3.02", "3"), "7.75 1.5 2.9 7.08 2.4 5.4 6.37 4.0 12.5 5.99 7.6 24.5"),
    (config("GPTQ (g128)", "3.25", "3"), "7.89 13.7 3.0 7.12 24.2 5.6 6.47 61.9 12.9 6.01 117.8 25.1"),
    (config("SqueezeLLM (0.45%)", "3.24", "3"), "7.56 1.7 3.1 6.92 2.5 5.8 6.23 4.4 14.7 5.84 8.8 28.0"),
])
coverage("All three main-body tables, including both bit panels and their repeated FP16 baselines. Missing 3-bit SpQR rows omitted. Peak memory retains N/A and OOM as printed. Vicuna uses weighted zero-shot accuracy. Figures and appendix tables excluded.")
