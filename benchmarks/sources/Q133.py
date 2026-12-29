# NestQuant: nested lattice quantization for matrix products and LLMs
ppl = dict(benchmark="WikiText2", metric="perplexity", split="validation", protocol="Context length 2048", direction="lower")
tasks = ["ARC-C", "ARC-E", "Hellaswag", "PIQA", "Winogrande", "Zero-shot Avg"]
table(2, "Table 1", [dict(benchmark=b, metric="score", shots="0", direction="higher") for b in tasks] + [ppl], [
    (dict(method="Baseline (FP16)", weight_bits="16", effective_bits="16", notes="Bits (no zstd) = 16"), "0.54 0.78 0.79 0.81 0.74 0.73 6.1"),
    (dict(method="LLM-QAT", weight_bits="4", effective_bits="4.00"), "0.51 0.77 0.48 0.79 0.72 0.65 7.7"),
    (dict(method="GPTQ", weight_bits="4", effective_bits="4.00"), "0.47 0.72 0.74 0.77 0.71 0.68 7.2"),
    (dict(method="SpinQuant", weight_bits="4", effective_bits="4.00"), "0.54 0.77 0.78 0.80 0.72 0.72 6.5"),
    (dict(method="NestQuant q = 14, k = 4 (ours)", weight_bits="4", effective_bits="3.99", notes="Bits (no zstd) = 4.06"), "0.53 0.78 0.79 0.80 0.73 0.72 6.3"),
    (dict(method="SpinQuant", weight_bits="4", kv_bits="4", effective_bits="4.00"), "0.51 0.77 0.77 0.78 0.69 0.70 6.6"),
    (dict(method="NestQuant q = 14, k = 4 (ours)", weight_bits="4", kv_bits="4", effective_bits="3.99", notes="Bits (no zstd) = 4.06"), "0.53 0.78 0.79 0.79 0.74 0.72 6.4"),
    (dict(method="LLM-QAT", weight_bits="4", kv_bits="4", activation_bits="4", effective_bits="4.00"), "0.27 0.41 0.38 0.60 0.53 0.44 52.5"),
    (dict(method="Quarot", weight_bits="4", kv_bits="4", activation_bits="4", effective_bits="4.00"), "0.44 0.67 0.75 0.75 0.66 0.67 8.4"),
    (dict(method="SpinQuant", weight_bits="4", kv_bits="4", activation_bits="4", effective_bits="4.00"), "0.51 0.75 0.75 0.77 0.66 0.68 7.3"),
    (dict(method="NestQuant q = 14, k = 4 (ours)", weight_bits="4", kv_bits="4", activation_bits="4", effective_bits="3.99", notes="Bits (no zstd) = 4.06"), "0.51 0.75 0.78 0.79 0.72 0.71 6.6"),
], model="Llama-3-8B")
models = ["Llama-2-7B", "Llama-2-13B", "Llama-2-70B", "Llama-3-8B", "Llama-3-70B"]
table(9, "Table 2", [dict(model=m) for m in models], [
    (dict(method="Floating point", weight_bits="16", activation_bits="16", kv_bits="16"), "5.47 4.88 3.32 6.14 2.86"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="16", kv_bits="16"), "5.60 5.00 3.41 - -"),
    (dict(method="QuIP#", weight_bits="4", activation_bits="16", kv_bits="16"), "5.56 4.95 3.38 - -"),
    (dict(method="OstQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "5.64 4.94 3.41 6.53 3.19"),
    (dict(method="NestQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "5.53 4.93 3.38 6.31 3.14"),
    (dict(method="NestQuantM", weight_bits="4", activation_bits="16", kv_bits="16"), "5.55 4.95 - 6.35 -"),
    (dict(method="NestQuant", weight_bits="4", activation_bits="16", kv_bits="4"), "5.57 4.96 3.39 6.37 3.19"),
    (dict(method="NestQuantM", weight_bits="4", activation_bits="16", kv_bits="4"), "5.59 4.99 - 6.49 -"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "5.9 5.2 3.8 7.1 -"),
    (dict(method="OstQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "5.60 5.14 3.57 7.24 3.97"),
    (dict(method="DuQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "6.08 5.33 3.76 8.06 -"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="4"), "6.10 5.40 3.79 8.16 6.66"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "5.9 5.3 3.8 7.3 -"),
    (dict(method="OstQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "5.91 5.25 3.59 7.29 4.01"),
    (dict(method="NestQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "5.67 5.03 3.49 6.63 3.61"),
    (dict(method="NestQuantM", weight_bits="4", activation_bits="4", kv_bits="4"), "5.73 5.07 - 6.82 -"),
], **ppl)
table(9, "Table 3", [dict(format=f) for f in ["W", "W + KV", "W + KV + A"]], [
    (dict(method="NestQuant q = 14, k = 4", effective_bits="3.99", notes="Bits (no zstd) = 4.06"), "6.308 6.379 6.633"),
    (dict(method="NestQuant q = 12, k = 4", effective_bits="3.76", notes="Bits (no zstd) = 3.83"), "6.376 6.475 6.841"),
    (dict(method="NestQuant q = 10, k = 4", effective_bits="3.50", notes="Bits (no zstd) = 3.57"), "6.486 6.640 7.251"),
    (dict(method="NestQuant q = 8, k = 4", effective_bits="3.18", notes="Bits (no zstd) = 3.25"), "6.700 6.968 7.989"),
], model="Llama-3-8B", **ppl)
table(9, "Table 3", [dict(model="Llama-3-8B")], [
    (dict(method="Non-quantized model", notes="Value printed in Table 3 caption."), "6.139"),
], **ppl)
coverage("Main-body Tables 1–3. The effective rate uses compressed scaling indices. The uncompressed rate stays in notes. Table 3 reports rates rather than integer bit widths. Excludes figures and appendices.")
