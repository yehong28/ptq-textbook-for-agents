# InfoQuant: Shaping Activation Distributions for Low-Bit LLM Quantization
def tasks(models):
    return [dict(model=m,**c) for m in models for c in [
        dict(benchmark="Nine tasks",metric="average accuracy",direction="higher",shots="0"),
        dict(benchmark="WikiText2",metric="perplexity",direction="lower")]]
table(7,"Table 1",tasks(["LLaMA-3 8B","LLaMA-3 70B","LLaMA-2 7B","LLaMA-2 13B","LLaMA-2 70B"]),[
    (dict(method="FloatingPoint",weight_bits="16",activation_bits="16",kv_bits="16"),"68.09 6.14 73.81 2.86 65.21 5.47 67.61 4.88 71.59 3.32"),
    (dict(method="GPTQ",weight_bits="4",activation_bits="16",kv_bits="16"), "61.03 7.43 31.45 9e3 60.86 9.84 64.71 5.79 70.96 3.94"),
    (dict(method="AWQ",weight_bits="4",activation_bits="16",kv_bits="16"), "67.03 7.36 68.92 5.92 63.89 5.83 66.25 5.07 70.88 4.03"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="16",kv_bits="16"), "67.27 6.53 72.93 3.53 64.30 5.62 66.95 5.00 71.21 3.41"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="16",kv_bits="16"), "66.54 6.49 72.90 3.49 63.59 5.58 67.14 5.00 71.12 3.43"),
    (dict(method="OSTQuant",weight_bits="4",activation_bits="16",kv_bits="16"), "67.80 6.53 73.69 3.19 64.37 5.64 67.31 4.94 71.48 3.41"),
    (dict(method="INFOQUANT",weight_bits="4",activation_bits="16",kv_bits="16"), "67.36 6.48 73.25 3.50 64.34 5.60 67.27 4.99 71.25 3.40"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="4",kv_bits="16"), "61.69 8.02 65.56 6.35 61.87 6.05 65.13 5.35 69.96 3.78"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="16"), "64.11 7.28 66.99 6.10 57.37 6.78 63.23 5.24 70.58 3.68"),
    (dict(method="OSTQuant",weight_bits="4",activation_bits="4",kv_bits="16"), "65.14 7.24 72.21 3.97 63.90 5.60 66.24 5.14 70.92 3.57"),
    (dict(method="INFOQUANT",weight_bits="4",activation_bits="4",kv_bits="16"), "65.74 7.07 70.71 5.24 62.84 5.86 66.71 5.15 70.82 3.62"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="4",kv_bits="4"), "61.38 8.18 65.33 6.60 61.48 6.11 65.16 5.39 70.30 3.80"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="4"), "64.10 7.35 66.31 6.24 62.01 5.96 64.13 5.74 70.57 3.61"),
    (dict(method="Kurtail",weight_bits="4",activation_bits="4",kv_bits="4"), "- 7.20 - 7.20 - 5.90 - 5.20 - -"),
    (dict(method="OSTQuant",weight_bits="4",activation_bits="4",kv_bits="4"), "65.37 7.29 71.69 4.01 63.18 5.91 65.41 5.25 70.84 3.59"),
    (dict(method="OSTQuant†",weight_bits="4",activation_bits="4",kv_bits="4"), "65.13 6.80 - - 62.45 5.38 - - - -"),
    (dict(method="BASE-Q",weight_bits="4",activation_bits="4",kv_bits="4"), "65.39 7.17 OOM OOM 62.50 5.85 65.48 5.21 OOM OOM"),
    (dict(method="INFOQUANT*",weight_bits="4",activation_bits="4",kv_bits="4"), "64.79 7.21 70.01 5.57 62.62 5.93 66.12 5.22 70.10 3.84"),
    (dict(method="INFOQUANT",weight_bits="4",activation_bits="4",kv_bits="4"), "65.57 7.16 70.21 5.39 63.16 5.89 66.33 5.18 70.35 3.64"),
],notes="OSTQuant† omits distillation. INFOQUANT* uses full global orthogonal rotation. Several baselines are from the OSTQuant paper.")
table(7,"Table 2",tasks(["Qwen2.5 14B","Qwen2.5 32B"]),[
    (dict(method="FloatingPoint"), "70.95 5.29 71.11 5.02"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="4",kv_bits="4"), "67.23 6.77 68.14 6.04"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="4"), "67.29 6.55 68.51 5.88"),
    (dict(method="OSTQuant",weight_bits="4",activation_bits="4",kv_bits="4"), "67.81 6.37 OOM OOM"),
    (dict(method="INFOQUANT",weight_bits="4",activation_bits="4",kv_bits="4"), "67.65 6.30 69.90 5.69"),
])
table(8,"Table 3",[dict(metric=m,protocol=f"Sequence length {n}") for m in ["Prefill speedup","Memory saving factor"]
    for n in [2048,4096,8192]],[
    (dict(method="INFOQUANT",model="LLaMA-2-70B"), "2.46 2.11 1.97 2.91 2.59 2.22"),
    (dict(method="INFOQUANT*",model="LLaMA-2-70B"), "2.61 2.26 2.10 3.25 2.84 2.36"),
    (dict(method="INFOQUANT",model="LLaMA-3-8B"), "1.57 1.43 1.28 2.46 2.12 1.86"),
    (dict(method="INFOQUANT*",model="LLaMA-3-8B"), "1.74 1.55 1.42 2.78 2.37 2.00"),
],benchmark="Inference vs FP16",unit="×",direction="higher",weight_bits="4",activation_bits="4")
coverage("Tables 1–3 across LLaMA and Qwen2.5, preserving OOM. Excludes component ablation and plots.")
