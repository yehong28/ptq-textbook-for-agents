# ROKI: RoPE-Aware KV Cache Quantization via Isofrequency Grouping
models = ["Llama-3.1-8B-Instruct", "Qwen3-8B", "Qwen3-14B"]
settings = dict(weight_bits="16", activation_bits="16", kv_bits="3", group_size="32", direction="higher")
table(8, "Table 2", [dict(split=s) for s in ["Single-doc QA", "Multi-doc QA", "Summarization", "Few-shot", "Synthetic", "Code", "Avg."]], [
    (dict(model=models[0], method="FP16", kv_bits="16", group_size=None), "49.78 54.72 30.13 68.24 58.92 53.50 53.75"),
    (dict(model=models[0], method="QuaRot"), "47.66 46.51 29.39 67.07 52.68 52.58 50.68"),
    (dict(model=models[0], method="QServe"), "47.86 47.68 29.91 65.69 51.64 52.63 50.50"),
    (dict(model=models[0], method="FPTQuant"), "48.10 42.19 29.52 65.48 52.30 50.94 48.09"),
    (dict(model=models[0], method="KIVI", mixed_precision="Last 128 tokens FP16"), "49.80 52.75 30.19 68.57 55.89 52.74 52.96"),
    (dict(model=models[0], method="Block-GTQ", group_size=None), "48.46 51.88 29.94 68.31 58.58 53.08 52.98"),
    (dict(model=models[0], method="ROKI", mixed_precision="K 2/4-bit per token, V 3-bit, last 128 tokens FP16"), "50.74 54.25 29.97 68.39 58.68 53.05 53.73"),
    (dict(model=models[1], method="FP16", kv_bits="16", group_size=None), "47.82 54.20 28.40 67.03 55.70 59.77 53.30"),
    (dict(model=models[1], method="QuaRot"), "44.94 47.87 28.26 67.29 54.17 56.58 51.19"),
    (dict(model=models[1], method="QServe"), "42.89 50.68 28.13 66.78 52.28 58.23 51.13"),
    (dict(model=models[1], method="FPTQuant"), "45.09 48.94 28.24 67.05 53.58 54.58 50.92"),
    (dict(model=models[1], method="KIVI", mixed_precision="Last 128 tokens FP16"), "46.48 54.08 28.41 67.50 54.92 59.09 52.96"),
    (dict(model=models[1], method="Block-GTQ", group_size=None), "45.96 54.12 28.73 67.90 55.06 57.08 52.74"),
    (dict(model=models[1], method="ROKI", mixed_precision="K 2/4-bit per token, V 3-bit, last 128 tokens FP16"), "47.18 54.19 28.46 67.73 55.44 59.44 53.28"),
    (dict(model=models[2], method="FP16", kv_bits="16", group_size=None), "47.68 61.30 28.19 68.41 61.52 57.91 55.26"),
    (dict(model=models[2], method="QuaRot"), "44.29 51.51 28.19 65.37 53.33 47.25 49.63"),
    (dict(model=models[2], method="QServe"), "45.39 56.57 28.02 68.27 54.40 55.15 52.61"),
    (dict(model=models[2], method="FPTQuant"), "46.10 57.18 28.33 67.77 54.00 54.76 52.62"),
    (dict(model=models[2], method="KIVI", mixed_precision="Last 128 tokens FP16"), "48.13 58.71 28.06 68.31 59.11 56.71 54.34"),
    (dict(model=models[2], method="Block-GTQ", group_size=None), "47.39 59.39 28.06 68.00 60.68 56.34 54.44"),
    (dict(model=models[2], method="ROKI", mixed_precision="K 2/4-bit per token, V 3-bit, last 128 tokens FP16"), "47.94 60.44 28.16 68.61 60.17 55.64 54.66"),
], metric="score", benchmark="LongBench-E", **settings)
table(8, "Table 4", [dict(model=m, benchmark=b) for b in ["GSM8K", "MATH", "HumanEval", "GPQA", "Average"] for m in models], [
    (dict(method="FP16", kv_bits="16", group_size=None), "77.79 91.59 92.49 47.01 93.68 94.95 68.90 85.98 89.63 33.67 45.41 48.47 56.84 79.16 81.39"),
    (dict(method="KIVI", mixed_precision="Last 128 tokens FP16"), "77.18 90.60 91.36 46.67 92.59 94.69 60.98 84.76 86.59 26.53 38.27 45.92 52.84 76.55 79.64"),
    (dict(method="Block-GTQ", group_size=None), "72.86 89.16 91.81 42.97 91.58 95.11 60.37 87.81 87.81 25.00 36.74 46.43 50.30 76.32 80.29"),
    (dict(method="ROKI", mixed_precision="K 2/4-bit per token, V 3-bit, last 128 tokens FP16"), "77.03 90.83 92.19 47.85 94.95 96.13 67.07 87.81 89.02 32.14 39.29 47.96 56.02 78.22 81.33"),
], metric="score", **settings)
coverage("Main Tables 2 and 4. The cache budget is an average, and KIVI and ROKI retain the most recent 128 tokens in FP16. Tables 1, 3 and 5 diagnostics and ablations, plots and appendix excluded.")
