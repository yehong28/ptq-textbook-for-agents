# KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
def cache(name, model):
    if name == "16bit":
        return dict(method=name, model=model, kv_bits="16")
    if name.startswith("KIVI"):
        return dict(method=name, model=model, kv_bits=name[-1], group_size="32",
                    mixed_precision="Full-precision residual, R=128")
    return dict(method=name, model=model, kv_bits=name[0], group_size="32",
                format="Simulated KV quantization of all tokens, T per-token and C per-channel")

tasks = [
    dict(benchmark="CoQA", metric="exact match accuracy"),
    dict(benchmark="TruthfulQA", metric="BLEU"),
    dict(benchmark="GSM8K", metric="exact match accuracy"),
]
table(3, "Table 1", tasks[:2], [
    (cache("16bit", "Llama-2-13B"), "66.37 29.53"),
    (cache("4bit (K - T, V - T)", "Llama-2-13B"), "66.48 29.51"),
    (cache("2bit (K - T, V - T)", "Llama-2-13B"), "52.93 24.98"),
    (cache("2bit (K - C, V - C)", "Llama-2-13B"), "2.88 0.74"),
    (cache("2bit (K - T, V - C)", "Llama-2-13B"), "2.80 0.26"),
    (cache("2bit (K - C, V - T)", "Llama-2-13B"), "63.53 28.60"),
], direction="higher")

analysis = dict(model="Llama-2-13B", benchmark="KV reconstruction analysis",
                protocol="Averaged over layers and heads")
table(4, "Table 2", [dict(metric="relative key reconstruction error"), dict(metric="relative attention score error")], [
    (dict(method="K Per-Token"), "13.67 47.0"),
    (dict(method="K Per-Channel"), "4.55 9.6"),
], direction="lower", **analysis)
table(4, "Table 2", [dict(metric="attention sparsity", unit="%")],
      [(dict(method="Attention sparsity measurement"), "84.3")], **analysis)
table(4, "Table 2", [dict(metric="relative value reconstruction error"), dict(metric="relative attention output error Δ")], [
    (dict(method="V Per-Token"), "4.57 3.55"),
    (dict(method="V Per-Channel"), "3.73 49.89"),
], direction="lower", **analysis)

table(7, "Table 3", tasks, [
    (cache("16bit", "Llama-2-7B"), "63.88 30.76 13.50"),
    (cache("4bit (K - T, V - T)", "Llama-2-7B"), "64.82 29.85 12.28"),
    (cache("2bit (K - C, V - T)", "Llama-2-7B"), "59.08 33.10 5.76"),
    (cache("2bit (K - T, V - T)", "Llama-2-7B"), "39.88 18.29 0.83"),
    (cache("2bit (K - C, V - C)", "Llama-2-7B"), "3.60 0.27 0.00"),
    (cache("2bit (K - T, V - C)", "Llama-2-7B"), "1.30 0.49 0.08"),
    (cache("KIVI-4", "Llama-2-7B"), "63.78 30.80 13.80"),
    (cache("KIVI-2", "Llama-2-7B"), "63.05 33.95 12.74"),
    (cache("16bit", "Llama-2-13B"), "66.37 29.53 22.67"),
    (cache("4bit (K - T, V - T)", "Llama-2-13B"), "66.73 29.14 20.92"),
    (cache("2bit (K - C, V - T)", "Llama-2-13B"), "63.53 28.60 12.21"),
    (cache("2bit (K - T, V - T)", "Llama-2-13B"), "52.93 24.98 4.55"),
    (cache("2bit (K - C, V - C)", "Llama-2-13B"), "2.88 0.74 0.00"),
    (cache("2bit (K - T, V - C)", "Llama-2-13B"), "2.80 0.26 0.08"),
    (cache("KIVI-4", "Llama-2-13B"), "66.38 29.49 23.65"),
    (cache("KIVI-2", "Llama-2-13B"), "66.23 29.84 20.77"),
    (cache("16bit", "Falcon-7B"), "59.83 23.20 4.55"),
    (cache("4bit (K - T, V - T)", "Falcon-7B"), "58.53 22.94 3.26"),
    (cache("2bit (K - C, V - T)", "Falcon-7B"), "43.93 20.82 1.29"),
    (cache("2bit (K - T, V - T)", "Falcon-7B"), "25.72 0.91 0.53"),
    (cache("2bit (K - C, V - C)", "Falcon-7B"), "41.95 17.11 1.52"),
    (cache("2bit (K - T, V - C)", "Falcon-7B"), "19.53 0.94 0.15"),
    (cache("KIVI-4", "Falcon-7B"), "59.67 22.58 4.47"),
    (cache("KIVI-2", "Falcon-7B"), "57.48 24.98 3.41"),
    (cache("16bit", "Mistral-7B"), "67.40 30.45 38.36"),
    (cache("4bit (K - T, V - T)", "Mistral-7B"), "67.80 29.83 36.85"),
    (cache("2bit (K - C, V - T)", "Mistral-7B"), "61.65 29.64 26.46"),
    (cache("2bit (K - T, V - T)", "Mistral-7B"), "54.55 25.86 5.00"),
    (cache("2bit (K - C, V - C)", "Mistral-7B"), "24.40 24.86 2.27"),
    (cache("2bit (K - T, V - C)", "Mistral-7B"), "10.73 19.12 0.99"),
    (cache("KIVI-4", "Mistral-7B"), "66.95 30.49 37.30"),
    (cache("KIVI-2", "Mistral-7B"), "66.35 32.17 36.01"),
], evaluator="LM-Eval", protocol="Default dataset parameters", direction="higher")

longbench = [dict(benchmark="LongBench "+b, metric=m) for b,m in [
    ("Qasper","F1"), ("QMSum","ROUGE"), ("MultiNews","ROUGE"),
    ("TREC","classification score"), ("TriviaQA","F1"), ("SAMSum","ROUGE"),
    ("LCC","similarity score"), ("RepoBench-P","similarity score"),
    ("eight tasks","average score"),
]]
table(8, "Table 4", longbench, [
    (cache("16bit", "Llama2-7B"), "9.52 21.28 3.51 66 87.72 41.69 66.66 59.82 44.52"),
    (cache("KIVI-4", "Llama2-7B"), "9.28 21.42 3.88 66 87.72 41.82 66.8 59.83 44.59"),
    (cache("KIVI-2", "Llama2-7B"), "9.31 20.5 1.14 66 87.42 42.71 66.88 60.23 44.27"),
    (cache("16bit", "Llama2-13B"), "9.32 21.38 3.71 70 87.87 43.55 66.61 56.42 44.85"),
    (cache("KIVI-4", "Llama2-13B"), "9.16 20.86 3.21 69 86.97 44.26 65.3 57.08 44.48"),
    (cache("KIVI-2", "Llama2-13B"), "8.58 20.69 6.19 69.5 87.78 44.3 65.08 55.46 44.69"),
    (cache("16bit", "Llama2-7B-Chat"), "19.65 20.54 26.36 63 84.28 41.12 59.75 52.93 45.95"),
    (cache("KIVI-4", "Llama2-7B-Chat"), "19.62 20.7 25.49 63 84.13 40.87 59.27 53.56 45.83"),
    (cache("KIVI-2", "Llama2-7B-Chat"), "19.32 20.46 25.48 63 84.84 40.6 58.71 52.97 45.67"),
    (cache("16bit", "Llama2-13B-Chat"), "24.18 20.37 25.69 67.5 86.9 42.18 50.23 50.64 45.96"),
    (cache("KIVI-4", "Llama2-13B-Chat"), "23 20.36 26.06 67.5 87.2 42.04 52.55 52.77 46.44"),
    (cache("KIVI-2", "Llama2-13B-Chat"), "23.59 20.76 25.25 67.5 87.17 41.56 49.93 48.45 45.52"),
    (cache("16bit", "Falcon-7B"), "1.48 2.35 11.09 13 5.84 2.44 23.86 9.69 8.71"),
    (cache("KIVI-4", "Falcon-7B"), "1.04 2.41 11.98 13 5.84 2.36 23.72 9.92 8.78"),
    (cache("KIVI-2", "Falcon-7B"), "1.98 3.61 6.78 10 6.24 2.73 22.18 10.12 7.95"),
], protocol="Maximum sequence length 4096", direction="higher")
table(8, "Table 4", longbench, [
    (cache("16bit", "Mistral-7B"), "8.12 19.98 19.99 67.5 89.8 41.69 66.59 58.99 46.58"),
    (cache("KIVI-4", "Mistral-7B"), "7.89 20.06 20.58 67.5 89.8 41.56 66.45 58.62 46.56"),
    (cache("KIVI-2", "Mistral-7B"), "6.92 19.71 17.92 66.5 89.63 41.66 65.52 58.99 45.85"),
], protocol="Maximum sequence length 8192", direction="higher")

table(8, "Table 5", tasks[2:], [
    (dict(group_size="32", protocol="Group sweep, R=128"), "20.77"),
    (dict(group_size="64", protocol="Group sweep, R=128"), "21.00"),
    (dict(group_size="128", protocol="Group sweep, R=128"), "17.29"),
    (dict(group_size="32", protocol="Residual sweep, R=32"), "20.62"),
    (dict(group_size="32", protocol="Residual sweep, R=64"), "19.86"),
    (dict(group_size="32", protocol="Residual sweep, R=96"), "20.55"),
    (dict(group_size="32", protocol="Residual sweep, R=128"), "20.77"),
], model="Llama2-13B", method="KIVI", evaluator="LM-Eval", direction="higher")
coverage("All main-body Tables 1–5. Separate simulated rows retained where Table 1 and Table 3 differ. Table 2 is a diagnostic with no dataset named. Table 5 specifies the two sweeps without a printed bit width. Figure-only timings and appendices excluded.")
