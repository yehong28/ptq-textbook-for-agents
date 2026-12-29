# GlowQ: Group-Shared LOw-Rank Approximation for Quantized LLMs
models = ["LLaMA 2-7B", "LLaMA 2-13B", "LLaMA 3.2-3B", "LLaMA 3.1-8B", "Qwen 2.5-7B", "Qwen 2.5-14B", "Qwen 3-8B", "Qwen 3-14B", "Mistral-7B", "OPT-1.3B", "OPT-6.7B"]
fp = dict(method="FP16", format="FP16", weight_bits="16", activation_bits="16", group_size=None, calibration=None)
w4 = dict(weight_bits="4", activation_bits="16", group_size="128", calibration="64 sequences of 2048 tokens")
wiki = dict(benchmark="WikiText-2", metric="perplexity", direction="lower")
table(8, "Table 1", [dict(model=m) for m in models], [
    (fp, "5.48 4.90 7.81 6.24 6.86 5.29 9.73 8.64 5.32 14.62 10.85"),
    (dict(method="BnB", format="NF4", group_size=None), "5.64 4.97 8.29 6.66 7.10 5.64 9.97 8.88 5.51 15.16 10.94"),
    (dict(method="AWQ", format="INT4"), "5.61 4.97 8.24 6.64 7.11 6.17 10.19 9.00 5.51 15.22 11.23"),
    (dict(method="GPTQ", format="INT4"), "5.65 5.35 9.46 6.63 7.11 5.75 9.98 8.90 5.51 15.00 11.07"),
    (dict(method="ZeroQuant-V2", format="INT4"), "5.72 4.99 8.44 6.79 8.41 5.75 10.19 9.04 5.53 15.10 11.14"),
    (dict(method="QERA", format="INT4"), "5.61 4.98 8.22 6.64 8.09 5.64 10.07 8.85 5.48 14.85 11.00"),
    (dict(method="L2QER", format="INT4"), "5.68 4.94 8.30 6.75 8.14 5.66 10.07 8.85 5.46 15.30 11.16"),
    (dict(method="GlowQ", format="INT4"), "5.58 4.96 8.16 6.59 7.07 5.64 9.90 8.80 5.42 14.84 11.00"),
    (dict(method="GlowQ-S", format="INT4"), "5.60 4.96 8.22 6.62 7.09 5.68 9.97 8.89 5.45 15.00 11.00"),
    (dict(method="L2QER", activation_bits="4"), "5.90 5.18 9.42 7.65 9.11 6.52 10.76 9.36 5.73 27.40 11.32"),
    (dict(method="L2QER", activation_bits="8"), "5.69 4.95 8.31 6.76 8.15 5.67 10.11 8.86 5.47 14.90 11.00"),
    (dict(method="GlowQ", activation_bits="4"), "5.90 5.20 9.21 7.42 8.03 6.55 10.66 9.33 5.74 26.35 11.31"),
    (dict(method="GlowQ-S", activation_bits="4"), "5.92 5.20 9.25 7.45 8.05 6.61 10.72 9.37 5.79 27.42 11.33"),
    (dict(method="GlowQ", activation_bits="8"), "5.59 4.97 8.20 6.63 7.12 5.71 10.08 8.85 5.43 14.85 10.97"),
    (dict(method="GlowQ-S", activation_bits="8"), "5.60 4.97 8.24 6.64 7.13 5.77 10.10 8.92 5.48 14.99 10.99"),
], split="test", **wiki, **w4)
acc = dict(benchmark="ARC-E, ARC-C, PIQA, HellaSwag, WinoGrande, BoolQ, LAMBADA", metric="average accuracy", direction="higher", unit="%", shots="0", evaluator="lm-eval-harness")
c4 = dict(benchmark="C4", metric="perplexity", direction="lower")
table(8, "Table 2", [dict(col, model=models[i]) for i in (2, 3, 6, 7) for col in (acc, c4)], [
    (fp, "67.14 10.30 73.29 9.00 71.48 14.52 74.10 13.08"),
    (dict(method="ZeroQuant-V2", protocol="Rank 64"), "65.38 11.45 73.48 9.87 70.19 15.00 72.62 13.79"),
    (dict(method="QERA", protocol="Rank 64"), "65.48 11.04 72.86 9.68 69.86 14.78 73.14 13.29"),
    (dict(method="L2QER", protocol="Rank 64"), "66.19 11.04 72.43 9.63 69.52 14.82 73.24 13.80"),
    (dict(method="GlowQ", protocol="Rank 64"), "66.90 10.98 73.33 9.59 70.71 14.60 73.84 13.26"),
    (dict(method="GlowQ-S", protocol="Rank 64"), "66.33 11.07 72.62 9.78 70.29 14.77 73.24 13.48"),
], **w4)

table(9, "Table 3", [
    dict(metric="TTFB", unit="ms", direction="lower"),
    dict(metric="throughput", unit="tokens/s", direction="higher"),
    dict(metric="prefill", unit="ms", direction="lower"),
    dict(metric="decode", unit="ms/token", direction="lower"),
], [
    (dict(model=models[0], method="Layerwise"), "88.45 15.66 95.13 63.17"),
    (dict(model=models[0], method="GlowQ"), "82.66 17.12 92.23 58.32"),
    (dict(model=models[0], method="GlowQ-S"), "66.68 21.16 72.35 45.90"),
    (dict(model=models[1], method="Layerwise"), "128.70 11.22 141.76 85.91"),
    (dict(model=models[1], method="GlowQ"), "122.78 12.33 136.53 81.15"),
    (dict(model=models[1], method="GlowQ-S"), "100.17 15.68 112.09 62.98"),
], benchmark="Generation", hardware="RTX 4090", protocol="3 prompts, batch 1, 128 max new tokens, one beam, single repeat", **w4)
table(9, "Table 4", [dict(model=models[i]) for i in (0, 2)], [
    (dict(method="GPTQ"), "5.64 9.32"),
    (dict(method="GPTQ + GlowQ"), "5.60 8.19"),
    (dict(method="BnB"), "5.64 8.29"),
    (dict(method="BnB + GlowQ"), "5.57 8.10"),
], weight_bits="4", activation_bits="16", **wiki)
table(9, "Table 4", [dict(model="Qwen1.5-MoE-A2.7B")], [
    (fp, "7.22"),
    (dict(method="Quant only"), "7.70"),
    (dict(method="GlowQ"), "7.41"),
    (dict(method="Layerwise"), "7.39"),
], **wiki, **w4)
coverage("Tables 1–4 including weight and joint activation settings, rank-64 comparisons, per-model timings and MoE ablation. Table 1 restores 51% for GlowQ-S on LLaMA 3.2-3B and 50% elsewhere. Aggregate timing deltas, subsequent analyses and appendix excluded.")
