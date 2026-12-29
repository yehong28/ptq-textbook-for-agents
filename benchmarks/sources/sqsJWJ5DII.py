# Global FP4 Quantization via Low-Dimensional Convex Optimization
models = ["Llama-3.1-8B","Llama-3.1-70B","Qwen3-4B","Qwen3-8B","Qwen3-14B","Qwen3-32B"]
fp = dict(method="BF16", weight_bits="16", activation_bits="16", format="BF16")
settings = dict(weight_bits="4", activation_bits="4", format="Native FP4")
table(7, "Table 1", [dict(model=m) for m in models], [
    (fp, "7.08 3.63 13.18 9.42 8.39 7.36"),
    (dict(method="GPTAQ"), "7.74 3.87 13.80 9.84 8.75 7.66"),
    (dict(method="GPTAQ + H-Scale"), "7.69 3.84 13.71 9.79 8.70 7.62"),
    (dict(method="PiSO + compensation"), "7.70 3.85 13.73 9.75 8.71 7.59"),
    (dict(method="K-CoreQ"), "7.66 3.83 13.69 9.77 8.68 7.61"),
    (dict(method="ADMM-Q"), "7.65 3.82 13.66 9.78 8.67 7.61"),
    (dict(method="FAAR"), "7.64 3.82 13.64 9.76 8.66 7.60"),
    (dict(method="LDC-FP4"), "7.53 3.77 13.55 9.66 8.55 7.52"),
], metric="perplexity", benchmark="WikiText-2", protocol="2048 token windows, stride 1024", direction="lower", **settings)
table(7, "Table 2", [
    dict(benchmark="HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, BoolQ", metric="mean accuracy", shots="0"),
    dict(benchmark="MMLU", shots="5"), dict(benchmark="GSM8K", shots="8"), dict(benchmark="GPQA Diamond", shots="0"),
    dict(benchmark=None, metric="teacher–student token KL", direction="lower", unit=None, notes="KL corpus unspecified in Table 2")
], [
    (fp, "76.4 74.8 88.3 39.4 0"),
    (dict(method="RTN"), "74.0 71.2 84.7 36.9 0.0831"),
    (dict(method="GPTQ"), "74.2 71.5 85.2 37.3 0.0716"),
    (dict(method="GPTAQ + H-Scale"), "74.7 72.5 86.4 38.0 0.0625"),
    (dict(method="PiSO + compensation"), "74.6 72.4 86.3 37.9 0.0621"),
    (dict(method="K-CoreQ"), "74.8 72.7 86.6 38.2 0.0614"),
    (dict(method="ADMM-Q"), "74.8 72.9 86.5 38.1 0.0602"),
    (dict(method="FAAR"), "74.9 73.0 86.8 38.6 0.0596"),
    (dict(method="LDC-FP4"), "75.6 73.4 87.1 38.8 0.0529"),
], model="Six-model macro average (Table 1)", metric="accuracy", unit="%", direction="higher", **settings)
coverage("Main Tables 1–2. Table 1 uses its abbreviated GPTAQ, HS, PI, KC, AD, FAAR, LDC columns. Table 2 follows its method list. Plots, interval analysis and appendix excluded.")
