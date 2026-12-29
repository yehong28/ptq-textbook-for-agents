# Cache Me If You Must: Adaptive Key-Value Quantization for Large Language Models
models = ["Llama 3.2 3B", "Llama 3.1 8B", "Llama 3.1 70B", "Qwen 2.5 3B", "Qwen 2.5 7B"]
ppl = dict(benchmark="WikiText-2", metric="perplexity", direction="lower", protocol="Autoregressive evaluation with sequence length 8192")
long = dict(benchmark="LongBench", benchmark_version="v1", metric="average score", direction="higher", evaluator="Official benchmark code")
long131 = dict(**long, protocol="14 English-language tasks, 131K tokens")
table(7, "Table 1", [dict(model=models[0], **ppl), dict(model=models[0] + " Instruct", **long)], [
    (dict(method="Uncompressed", effective_bits="16", kv_bits="16"), "6.98 44.47"),
    (dict(method="Quanto-2b-gs64", effective_bits="2.50", group_size="64", kv_bits="2"), "21.56 33.59"),
    (dict(method="KIVI-2b-gs128-r128", effective_bits="2.25", group_size="128", kv_bits="2"), "9.33 39.63"),
    (dict(method="KVQuant-2b-s1%", effective_bits="2.33", kv_bits="2"), "9.43 20.56"),
    (dict(method="QuaRot-2b-gs1024", effective_bits="2.03", group_size="1024", kv_bits="2"), "44.68 32.80"),
    (dict(method="HIGGS-2b-gs1024", effective_bits="2.02", group_size="1024", kv_bits="2"), "7.47 43.25"),
    (dict(method="KVSharer (1 pair)", effective_bits="15.43"), "7.45 36.81"),
    (dict(method="KVSharer (4 pairs)", effective_bits="13.71"), "9.60 29.82"),
    (dict(method="AQUA-KV (Quanto)", effective_bits="2.64"), "10.33 43.64"),
    (dict(method="AQUA-KV (QuaRot)", effective_bits="2.17"), "8.44 44.54"),
    (dict(method="AQUA-KV (HIGGS)", effective_bits="2.16"), "7.03 44.26"),
    (dict(method="AQUA-KV predictor / Linear (162 MiB)", effective_bits="2.16"), "7.03 44.26"),
    (dict(method="AQUA-KV predictor / MLP (540 MiB)", effective_bits="2.16"), "7.03 44.61"),
    (dict(method="AQUA-KV predictor / RRR (68 MiB)", effective_bits="2.16"), "7.22 44.30"),
    (dict(method="AQUA-KV predictor / GPTQ (41 MiB)", effective_bits="2.05"), "7.03 44.19"),
    (dict(method="AQUA-KV first layer / Keep in BF16", effective_bits="2.59"), "7.03 44.26"),
    (dict(method="AQUA-KV first layer / HIGGS 4 bit", effective_bits="2.16"), "7.03 44.26"),
    (dict(method="AQUA-KV first layer / HIGGS 3 bit", effective_bits="2.13"), "7.03 44.28"),
    (dict(method="AQUA-KV first layer / HIGGS 2 bit", effective_bits="2.09"), "7.05 44.41"),
    (dict(method="AQUA-KV first layer / HIGGS slow-grid 2 bit", effective_bits="2.09"), "7.01 44.43"),
    (dict(method="AQUA-KV (default)", effective_bits="2.16"), "7.03 44.26"),
    (dict(method="AQUA-KV ablation / w/o 16-bit Attn. Sink", effective_bits="2.16"), "7.15 44.13"),
    (dict(method="AQUA-KV ablation / w/o V predictor", effective_bits="2.09"), "7.06 43.91"),
    (dict(method="AQUA-KV ablation / w/o K predictor", effective_bits="2.09"), "7.50 42.92"),
    (dict(method="AQUA-KV ablation / w/o pre-RoPE", effective_bits="2.16"), "7.05 44.13"),
    (dict(method="AQUA-KV ablation / Quantizer-agnostic training", effective_bits="2.16"), "7.13 44.26"),
])
size = dict(model=models[2], benchmark="KV cache footprint", metric="cache size including predictors", unit="GiB", direction="lower", protocol="131K tokens, batch size 1")
instruct = [dict(model=m + " Instruct") for m in models]
table(8, "Table 2", [size] + [dict(model=m, **ppl) for m in models] + [dict(**m, **long131) for m in instruct], [
    (dict(method="Uncompressed", kv_bits="16", effective_bits="16"), "40 6.98 5.61 2.54 7.14 6.13 44.61 48.13 52.92 38.80 46.82"),
    (dict(method="AQUA-KV", kv_bits="2", effective_bits="2.09"), "5.7 7.03 5.72 2.62 7.20 6.17 44.30 47.77 52.79 38.31 46.43"),
    (dict(method="HIGGS", kv_bits="2", effective_bits="2.02"), "5.1 7.47 5.89 2.77 7.93 8.08 42.80 47.37 52.18 30.92 25.97"),
    (dict(method="KIVI", kv_bits="2", effective_bits="2.25"), "5.6 9.34 7.37 3.06 9.05 7.02 39.64 46.28 52.45 28.66 32.78"),
    (dict(method="KVQuant", kv_bits="2", effective_bits="2.33"), "5.6 9.43 6.64 3.28 — — 20.56 37.17 46.14 — —"),
    (dict(method="AQUA-KV", kv_bits="3", effective_bits="3.06"), "8.1 6.98 5.64 2.55 7.15 6.14 44.37 48.10 52.81 38.77 46.81"),
    (dict(method="HIGGS", kv_bits="3", effective_bits="3.02"), "7.6 7.05 5.66 2.57 7.26 7.20 44.41 47.86 52.56 31.85 14.61"),
    (dict(method="KIVI", kv_bits="3", effective_bits="3.05"), "7.7 7.87 6.04 2.87 7.63 6.37 41.40 46.98 52.87 30.37 32.63"),
    (dict(method="KVQuant", kv_bits="3", effective_bits="3.33"), "8.3 7.26 5.84 2.75 — — 41.40 46.42 50.74 — —"),
    (dict(method="AQUA-KV", kv_bits="4", effective_bits="4.02"), "10.9 6.98 5.61 2.54 7.15 6.14 44.48 48.10 52.95 38.92 46.77"),
    (dict(method="HIGGS", kv_bits="4", effective_bits="4.02"), "10.6 7.01 5.62 2.55 7.16 6.88 44.41 48.07 52.97 32.11 11.54"),
    (dict(method="KIVI", kv_bits="4", effective_bits="4.25"), "10.6 7.03 5.64 2.61 7.17 6.14 43.11 47.57 52.88 31.50 33.40"),
    (dict(method="KVQuant", kv_bits="4", effective_bits="4.33"), "10.8 7.04 5.65 2.58 — — 43.62 47.77 52.89 — —"),
])
accuracy = dict(metric="accuracy", unit="%", direction="higher", evaluator="LM Evaluation Harness")
table(8, "Table 3", instruct, [
    (dict(method="Uncompressed", effective_bits="16"), "76.5 85.1 94.7 61.2 76.6"),
    (dict(method="AQUA-KV", effective_bits="2.09"), "77.7 84.3 94.2 59.9 72.2"),
    (dict(method="HIGGS", effective_bits="2.02"), "70.3 79.2 94.2 35.8 59.7"),
], benchmark="GSM8K", shots="8", prompt="CoT", **accuracy)
table(8, "Table 4", instruct, [
    (dict(method="Uncompressed", effective_bits="16"), "77.0 78.9 88.0 66.5 76.9"),
    (dict(method="AQUA-KV", effective_bits="2.09"), "75.1 79.9 88.1 66.2 66.9"),
    (dict(method="HIGGS", effective_bits="2.02"), "72.4 75.7 87.0 59.3 68.6"),
], benchmark="IFEval", shots="0", **accuracy)
table(8, "Table 6", instruct[:4], [
    (dict(method="Uncompressed", effective_bits="16"), "34.47 44.34 63.29 43.7"),
    (dict(method="AQUA-KV", effective_bits="2.09"), "32.79 43.25 62.21 42.11"),
    (dict(method="HIGGS", effective_bits="2.02"), "29.25 38.40 60.43 23.97"),
], benchmark="MMLU-Pro", shots="5", prompt="CoT", **accuracy)
table(8, "Table 5", [dict(model=models[0], **ppl), dict(model=models[0] + " Instruct", **long131)], [
    (dict(method="Uncompressed", effective_bits="16"), "6.98 44.61"),
    (dict(method="AQUA-KV (d=8, n=256)", effective_bits="1.11"), "7.57 40.38"),
    (dict(method="HIGGS (d=8, n=256)", effective_bits="1.02"), "16.34 20.99"),
    (dict(method="AQUA-KV (d=4, n=64)", effective_bits="1.60"), "7.17 43.48"),
    (dict(method="HIGGS (d=4, n=64)", effective_bits="1.52"), "8.57 38.92"),
])
table(9, "Table 7", [
    dict(model=None, benchmark="KV cache footprint", metric="memory saved", unit="×", notes="One shared ratio for the two Llama models."),
    *instruct[:2],
], [
    (dict(method="H2O only", effective_bits="16"), "5.0 38.82 41.42"),
    (dict(method="H2O + HIGGS", effective_bits="2.02"), "39.6 37.02 40.72"),
    (dict(method="H2O + AQUA-KV", effective_bits="2.09"), "38.3 38.43 41.11"),
    (dict(method="H2O + HIGGS", effective_bits="3.02"), "26.5 38.27 41.37"),
    (dict(method="H2O + AQUA-KV", effective_bits="3.06"), "26.1 38.76 41.31"),
    (dict(method="H2O + HIGGS", effective_bits="4.02"), "19.9 38.74 41.32"),
    (dict(method="H2O + AQUA-KV", effective_bits="4.02"), "19.9 38.85 41.47"),
], benchmark="LongBench", metric="average score", direction="higher", protocol="H2O keeps 20% of tokens, Table 2 setup")
coverage("Main-body Tables 1–7. Base and Instruct variants follow §4.2. Table 1 and Table 2 have different 3B LongBench values as printed. Table 7 reports one memory ratio for both models. Figures and appendices excluded.")
