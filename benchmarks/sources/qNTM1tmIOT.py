# CSQuant: Cross-Block Smoothing for Accurate and Efficient Low-Bit LLM Quantization
table(6, "Table 1", [
    dict(benchmark=None, metric="perplexity"),
    dict(benchmark="Post-smoothing quantization", metric="time", unit="s"),
    dict(benchmark="Post-smoothing quantization", metric="peak memory", unit="GB")
], [
    (dict(method="GPTQ"), "5.93 815.43 12.38"),
    (dict(method="BoA-Q"), "5.93 3284.76 23.21"),
    (dict(method="BoA-K"), "5.93 3303.48 23.21"),
    (dict(method="Full BoA"), "5.89 6260.26 23.21"),
    (dict(method="LiteBoA"), "5.89 1494.93 12.62"),
], model=None, direction="lower", notes="Model and perplexity corpus unspecified in Table 1.")
models = ["LLaMA-3 8B", "LLaMA-3 70B", "LLaMA-2 7B", "LLaMA-2 13B", "LLaMA-2 70B", "LLaMA 7B", "LLaMA 13B", "LLaMA 30B"]
acc = dict(benchmark="BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA, SIQA, WinoGrande, ARC-Easy, ARC-Challenge", metric="mean accuracy", unit="%", shots="0", direction="higher", evaluator="lm-evaluation-harness 0.4.4")
ppl = dict(benchmark="WikiText2", metric="perplexity", direction="lower")
table(7, "Table 2", [dict(c, model=m) for m in models for c in (acc, ppl)], [
    (dict(method="FP16", weight_bits="16", activation_bits="16", kv_bits="16"), "68.15 6.14 73.85 2.85 65.25 5.47 67.63 4.88 71.56 3.32 64.65 5.68 66.66 5.09 69.86 4.10"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="4"), "62.47 8.06 67.00 6.12 61.58 6.07 64.74 5.39 69.75 3.78 61.89 6.22 64.83 5.53 68.24 4.61"),
    (dict(method="DuQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "62.82 7.94 67.83 5.84 61.73 6.11 65.67 5.30 70.41 3.74 61.96 6.24 64.97 5.59 67.47 4.59"),
    (dict(method="RUQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "63.28 7.90 63.57 7.36 62.35 6.09 65.73 5.30 70.50 3.74 61.87 6.22 65.13 5.51 68.37 4.59"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "63.83 7.36 64.44 6.38 62.01 5.94 65.69 5.24 70.10 3.70 - - - - - -"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "64.92 7.40 OOM OOM 62.53 5.94 66.09 5.27 OOM OOM 62.21 6.09 64.58 5.44 68.38 4.52"),
    (dict(method="CSQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "63.82 7.35 70.87 4.30 62.88 5.89 66.17 5.19 70.60 3.66 62.27 6.08 65.18 5.40 68.54 4.45"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="16", kv_bits="16"), "67.15 6.53 73.26 3.53 64.23 5.59 66.79 5.00 70.95 3.45 63.67 5.82 65.91 5.23 69.95 4.26"),
    (dict(method="DuQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "65.63 6.82 65.62 5.89 63.81 5.70 67.19 5.03 71.19 3.47 63.35 5.92 65.82 5.24 69.41 4.25"),
    (dict(method="RUQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "66.75 6.80 64.42 6.49 64.00 5.68 66.77 5.03 71.30 3.46 63.85 5.89 66.28 5.25 69.43 4.28"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "66.85 6.50 73.02 3.49 63.52 5.59 67.17 4.96 71.25 3.42 - - - - - -"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "67.71 6.54 OOM OOM 64.32 5.61 67.80 4.99 OOM OOM 63.91 5.82 66.36 5.18 69.66 4.22"),
    (dict(method="CSQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "67.24 6.47 73.26 3.29 64.37 5.57 67.27 4.96 70.96 3.42 63.67 5.78 66.58 5.17 69.57 4.20"),
    (dict(method="QuaRot", weight_bits="3", activation_bits="16", kv_bits="16"), "65.05 7.61 70.95 5.25 62.27 6.16 65.15 5.36 70.64 3.71 61.86 6.22 64.65 5.44 68.62 4.58"),
    (dict(method="DuQuant", weight_bits="3", activation_bits="16", kv_bits="16"), "55.23 11.22 56.97 15.92 60.16 6.86 63.86 5.75 69.31 4.16 59.43 7.02 63.42 5.92 66.96 4.96"),
    (dict(method="RUQuant", weight_bits="3", activation_bits="16", kv_bits="16"), "55.37 11.09 60.49 12.71 59.87 6.78 64.69 5.79 69.03 4.17 59.39 6.97 62.68 5.95 66.88 5.02"),
    (dict(method="SpinQuant", weight_bits="3", activation_bits="16", kv_bits="16"), "64.10 7.52 71.26 5.18 61.85 6.07 66.20 5.36 70.49 3.73 - - - - - -"),
    (dict(method="OSTQuant", weight_bits="3", activation_bits="16", kv_bits="16"), "63.65 7.52 OOM OOM 61.94 6.11 66.47 5.35 OOM OOM 62.20 6.18 64.71 5.47 68.43 4.55"),
    (dict(method="CSQuant", weight_bits="3", activation_bits="16", kv_bits="16"), "64.26 7.25 72.21 4.42 62.27 5.89 65.77 5.21 70.86 3.71 62.03 6.06 65.00 5.39 68.10 4.50"),
    (dict(method="QuaRot", weight_bits="2", activation_bits="16", kv_bits="16"), "37.27 27.52 37.85 28.90 38.57 24.75 44.45 12.66 62.72 5.99 45.15 12.70 51.34 9.53 55.47 7.87"),
    (dict(method="DuQuant", weight_bits="2", activation_bits="16", kv_bits="16"), "32.01 9.19e5 31.03 3.02e4 30.76 2.18e4 31.01 9.24e3 31.06 NaN 30.99 8.24e3 31.09 7.44e3 31.32 6.62e3"),
    (dict(method="RUQuant", weight_bits="2", activation_bits="16", kv_bits="16"), "32.80 4.00e5 31.06 1.99e4 31.28 7.18e3 30.91 7.95e3 30.89 4.90e2 31.14 7.18e3 31.00 2.43e3 32.02 1.90e3"),
    (dict(method="SpinQuant", weight_bits="2", activation_bits="16", kv_bits="16"), "38.01 36.73 35.66 1.61e2 36.82 38.82 45.01 12.27 59.93 8.51 - - - - - -"),
    (dict(method="OSTQuant", weight_bits="2", activation_bits="16", kv_bits="16"), "35.34 30.62 OOM OOM 37.28 35.59 39.20 15.78 OOM OOM 38.97 17.91 35.62 31.06 48.68 9.64"),
    (dict(method="CSQuant", weight_bits="2", activation_bits="16", kv_bits="16"), "44.55 15.43 62.03 8.57 50.13 9.99 54.60 8.07 64.21 5.59 50.65 9.75 55.34 8.04 59.91 6.62"),
])
table(8, "Table 3", [dict(model=m, weight_bits=b, activation_bits=a, kv_bits=k) for m in models[2:4] for b,a,k in (("4","4","4"),("2","16",None))], [
    (dict(method="Local Rotation"), "7.75 14.07 5.77 9.92"),
    (dict(method="Local Rotation + LiteBoA"), "7.68 13.77 5.73 8.83"),
    (dict(method="RPR"), "5.99 12.04 5.25 8.78"),
    (dict(method="RPR + LiteBoA"), "5.94 10.13 5.22 8.11"),
    (dict(method="CBS"), "5.93 10.96 5.22 8.51"),
    (dict(method="CBS + LiteBoA"), "5.89 9.99 5.19 8.07"),
], **ppl)
gpu = dict(weight_bits="4", activation_bits="4", kv_bits="4", hardware="RTX 3090", direction="higher", unit="×")
table(8, "Table 4", [dict(model=m) for m in models[2:4]], [
    (dict(method="Local Rotation"), "2.25 2.35"),
    (dict(method="RPR"), "1.87 1.96"),
    (dict(method="CBS"), "2.25 2.35"),
], benchmark="Transformer block prefill", protocol="Batch 4, length 2048", metric="speedup vs FP16", **gpu)
table(8, "Table 5", [dict(protocol="4096 context, batch " + b) for b in ("8","16","32","64")], [
    (dict(method="QuaRot"), "0.64 1.08 1.69 2.36"),
    (dict(method="DuQuant"), "0.84 1.08 1.68 2.29"),
    (dict(method="OSTQuant"), "0.68 1.14 1.78 2.38"),
    (dict(method="CSQuant"), "0.76 1.28 1.98 2.43"),
], benchmark="Transformer block decode", model=models[2], metric="speedup vs FP16", **gpu)
table(9, "Table 6", [dict(metric=metric, protocol="Batch 4, " + x) for metric, xs in (("speedup vs FP16", ["256","512","1024","2048","4096","8192"]), ("memory saving vs FP16", ["Static","256","512","1024","2048"])) for x in xs], [
    (dict(method="QuaRot"), "2.11 2.20 2.09 2.04 1.98 1.95 3.40 2.26 1.79 1.43 1.19"),
    (dict(method="DuQuant"), "1.98 2.04 1.92 1.87 1.81 1.73 3.40 2.25 1.78 1.42 1.19"),
    (dict(method="OSTQuant"), "2.23 2.30 2.18 2.13 2.07 2.02 3.40 2.26 1.79 1.43 1.19"),
    (dict(method="CSQuant"), "2.35 2.43 2.32 2.25 2.18 2.12 3.40 2.26 1.79 1.43 1.19"),
], benchmark="Transformer block prefill", model=models[2], **gpu)
coverage("Main Tables 1–6, including OOM and NaN. Figure-only measurements and appendix omitted.")
