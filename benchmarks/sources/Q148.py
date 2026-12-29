# GANQ: GPU-Adaptive Non-Uniform Quantization for Large Language Models
table(5, "Table 1", [dict(method="FULL (FP16)", weight_bits="16"), dict(method="BASIC UNIFORM", weight_bits="4"), dict(method="LUT-BASED", weight_bits="4")], [
    (dict(model="OPT-1.3B", protocol="2048 × 2048"), "100.00 25.10 25.78"),
    (dict(model="LLaMA-2-7B", protocol="4096 × 4096"), "100.00 25.05 25.39"),
    (dict(model="LLaMA-2-70B", protocol="8192 × 8192"), "100.00 25.02 25.20"),
], benchmark="Wq matrix storage", metric="storage relative to FP16", direction="lower", unit="%", notes="Theoretical examples.")
models = [dict(model=m) for m in "OPT-125M OPT-350M OPT-1.3B OPT-2.7B OPT-6.7B LLaMA-7B LLaMA-2-7B LLaMA-3-8B".split()]
wiki = dict(benchmark="WikiText-2", metric="perplexity", direction="lower")
table(8, "Table 2", models, [
    (dict(method="Full", weight_bits="16"), "27.66 22.00 14.63 12.47 10.86 5.68 5.47 6.13"),
    (dict(method="RTN", weight_bits="4"), "37.11 25.94 48.18 16.73 12.14 6.29 6.12 8.53"),
    (dict(method="GPTQ", weight_bits="4"), "31.08 23.99 15.60 12.88 11.45 6.95 6.08 2.4e2"),
    (dict(method="OmniQuant", weight_bits="4"), "30.98 23.34 15.25 12.84 11.25 5.92 5.88 –"),
    (dict(method="GANQ", weight_bits="4"), "28.58 23.04 14.94 12.33 10.70 5.83 5.65 6.61"),
    (dict(method="RTN", weight_bits="3"), "1.3e3 64.56 1.3e4 1.3e4 5.8e3 25.54 5.4e2 2.2e3"),
    (dict(method="GPTQ", weight_bits="3"), "52.48 34.47 21.60 16.95 15.11 16.65 9.46 1.4e2"),
    (dict(method="OmniQuant", weight_bits="3"), "42.43 29.64 18.22 19.47 13.47 6.79 7.08 –"),
    (dict(method="GANQ", weight_bits="3"), "35.98 29.42 17.05 14.10 11.39 6.33 6.25 8.83"),
], **wiki)
table(8, "Table 3", [dict(benchmark=b) for b in "HellaSwag BoolQ RTE WinoGrande Arc-e Arc-c Mean".split()], [
    (dict(method="Full", weight_bits="16"), "57.12 77.68 63.18 69.06 76.35 43.43 64.47"),
    (dict(method="RTN", weight_bits="4"), "55.59 73.61 59.57 68.43 74.03 41.30 62.09"),
    (dict(method="GPTQ", weight_bits="4"), "55.66 74.43 57.76 57.72 75.25 42.32 60.52"),
    (dict(method="OmniQuant", weight_bits="4"), "55.66 75.69 63.90 68.19 74.33 39.85 62.94"),
    (dict(method="GANQ", weight_bits="4"), "56.10 77.31 65.70 68.75 74.96 42.58 64.23"),
    (dict(method="RTN", weight_bits="3"), "30.93 42.54 52.71 52.17 34.76 21.33 39.07"),
    (dict(method="GPTQ", weight_bits="3"), "47.55 67.03 55.60 59.75 64.60 33.11 54.61"),
    (dict(method="OmniQuant", weight_bits="3"), "52.58 72.11 57.40 64.72 68.73 36.43 58.66"),
    (dict(method="GANQ", weight_bits="3"), "53.85 75.02 62.82 67.48 73.36 40.78 62.22"),
], model="LLaMA-2-7B", metric="accuracy", unit="%", direction="higher", shots="0")
table(8, "Table 4", [dict(model=m, **c) for m in ("LLaMA-3.2 1B-Instruct", "LLaMA-3.2 3B-Instruct")
                     for c in [dict(benchmark="LongBench", metric="score"), dict(benchmark="GSM8K", metric="score", unit="%")]], [
    (dict(method="FP16", weight_bits="16"), "11.5 32.90 12.7 64.97"),
    (dict(method="RTN", weight_bits="4"), "0.2 4.17 12.1 37.68"),
    (dict(method="GPTQ", weight_bits="4"), "– 11.14 – –"),
    (dict(method="OmniQuant", weight_bits="4"), "8.9 16.53 11.5 54.74"),
    (dict(method="GANQ", weight_bits="4"), "11.7 27.75 12.5 60.50"),
], direction="higher")
table(9, "Table 5", models, [
    (dict(method="Full", weight_bits="16"), "27.66 22.00 14.63 12.47 10.86 5.68 5.47 6.13"),
    (dict(method="RTN (g128)", weight_bits="4", group_size="128"), "30.49 24.51 15.29 12.80 11.15 5.96 5.72 6.73"),
    (dict(method="GPTQ (g128)", weight_bits="4", group_size="128"), "29.78 23.40 14.91 12.50 10.99 6.40 5.65 8.97"),
    (dict(method="AWQ (g128)", weight_bits="4", group_size="128"), "29.09 1.3e4 14.93 12.70 10.96 5.78 5.60 6.53"),
    (dict(method="OmniQuant (g128)", weight_bits="4", group_size="128"), "29.57 22.85 14.88 12.66 11.04 5.79 5.62 –"),
    (dict(method="SqueezeLLM", weight_bits="4"), "28.51 – 14.83 12.60 10.92 5.77 5.57 –"),
    (dict(method="GANQ⋆", weight_bits="4", mixed_precision="Outlier handling per §4.2"), "28.16 22.84 14.53 12.19 10.69 5.76 5.57 6.50"),
    (dict(method="RTN (g128)", weight_bits="3", group_size="128"), "50.61 36.33 1.2e2 2.6e2 22.87 7.01 6.66 12.07"),
    (dict(method="GPTQ (g128)", weight_bits="3", group_size="128"), "37.93 28.21 16.33 13.57 11.30 8.68 6.43 19.87"),
    (dict(method="AWQ (g128)", weight_bits="3", group_size="128"), "35.75 1.7e4 16.31 13.56 11.39 6.35 6.24 8.22"),
    (dict(method="OmniQuant (g128)", weight_bits="3", group_size="128"), "35.61 27.65 16.16 13.28 11.23 6.30 6.23 –"),
    (dict(method="SqueezeLLM", weight_bits="3"), "32.59 – 15.76 13.43 11.31 6.13 5.96 –"),
    (dict(method="GANQ⋆", weight_bits="3", mixed_precision="Outlier handling per §4.2"), "32.35 26.84 15.52 13.11 11.13 6.08 5.93 7.46"),
], **wiki)
bench = [dict(metric="CUDA time", direction="lower", unit="s"), dict(metric="speedup", direction="higher", unit="×"),
         dict(metric="peak memory", direction="lower", unit="GB")]
table(9, "Table 6", [dict(model=m, **c) for m in ["OPT-6.7B", "LLaMA-7B"] for c in bench], [
    (dict(method="Full", weight_bits="16"), "16.76 1.0 12.91 17.86 1.00 13.06"),
    (dict(method="GANQ", weight_bits="4"), "7.47 2.24 4.88 8.46 2.11 4.14"),
    (dict(method="GANQ⋆", weight_bits="4"), "10.39 1.61 5.13 9.82 1.82 4.12"),
    (dict(method="GANQ", weight_bits="3"), "6.51 2.57 4.10 7.48 2.39 3.30"),
    (dict(method="GANQ⋆", weight_bits="3"), "10.73 1.56 4.39 8.85 2.02 3.32"),
], benchmark="Generation", protocol="1024 tokens at batch size 1", hardware="NVIDIA RTX 4090")
coverage("Main-body Tables 1–6. Table 1 includes calculated storage percentages. Keeps GANQ and GANQ⋆ with outlier handling separate. Excludes figures, prose-only variants and appendices.")
