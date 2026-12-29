# MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization
tasks = ["WinoGrande", "SocialIQA", "PIQA", "OpenBookQA", "LAMBADA", "HellaSwag", "ARC-Easy", "ARC-Challenge", "MMLU"]
ppl = dict(metric="mean perplexity", benchmark="WikiText-2, Penn Treebank, C4", direction="lower")
acc = dict(metric="mean accuracy", benchmark=", ".join(tasks), shots="0", direction="higher", unit="%")
fp = dict(method="Full precision", weight_bits="16", activation_bits="16", kv_bits="16")

def scores(names):
    return [dict(metric, model=m) for m in names for metric in (ppl, acc)]

table(8, "Table 1", scores(["Llama-2-7B", "Llama-2-13B", "Llama-2-70B", "Llama-3-8B", "Llama-3-70B"]), [
    (fp, "16.88 61.16 20.85 64.28 11.09 69.53 8.92 66.04 6.19 72.70"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="4"), "3070.58 29.47 1989.04 28.96 2073.27 29.25 397.61 30.80 405.67 30.66"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "9978.11 29.39 1957.88 28.62 1823.00 29.64 745.14 29.87 398.43 30.14"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="4"), "11615.20 29.95 2151.95 29.47 1925.89 28.90 740.99 29.74 382.05 30.27"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="4"), "30.06 56.31 25.77 60.01 11.81 67.18 12.91 56.35 12.55 58.94"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "23.60 56.50 24.05 61.02 11.94 67.44 11.64 60.09 10.18 64.76"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "20.44 57.25 23.56 61.91 11.67 68.11 11.04 61.06 8.09 67.84"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "19.82 58.04 23.51 61.82 11.59 68.33 10.88 61.60 8.37 68.35"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "19.43 58.58 22.81 62.79 11.54 68.71 10.79 62.60 8.04 69.21"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="16"), "2735.48 29.63 2140.10 29.58 2041.80 29.06 344.30 30.13 388.92 30.23"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "11447.59 29.83 2422.87 29.30 1616.87 29.36 604.37 29.50 420.92 30.91"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="16"), "11302.87 29.80 2732.73 29.54 1779.99 29.00 625.94 29.69 388.89 30.61"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="16"), "20.76 56.99 24.82 61.12 11.68 67.25 12.11 58.20 12.09 59.78"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "21.29 54.67 24.21 60.12 11.55 67.71 11.47 60.83 9.63 66.06"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "19.86 57.97 23.34 61.97 11.98 68.29 10.72 62.37 7.98 68.03"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "19.16 58.16 23.35 62.01 11.55 68.18 10.68 61.90 8.25 68.92"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "18.81 58.92 22.57 62.86 11.49 68.70 10.57 62.78 7.94 70.15"),
    (dict(method="RTN", weight_bits="4", activation_bits="8", kv_bits="16"), "20.40 58.43 24.77 62.00 11.65 68.13 10.96 62.65 7.53 69.27"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "3177.09 59.00 23.97 62.53 11.83 67.69 11.79 61.65 7.33 70.40"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="8", kv_bits="16"), "3946.93 58.82 23.15 62.50 11.90 67.41 11.47 62.35 7.31 70.50"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="8", kv_bits="16"), "17.97 59.72 21.87 63.10 11.20 69.20 9.59 64.79 6.92 70.85"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "17.39 60.63 21.80 63.77 11.30 69.39 9.51 64.89 6.69 71.76"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "17.85 60.38 21.92 63.67 11.29 69.49 9.52 64.66 6.68 71.78"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "17.84 59.85 21.85 63.68 11.19 69.54 9.50 65.12 6.67 71.99"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "17.29 60.58 21.24 63.79 11.14 69.57 9.49 65.22 6.64 72.21"),
])

table(8, "Table 2", scores(["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B"]), [
    (fp, "14.09 59.55 12.18 62.67 10.51 67.26 8.84 69.97"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="16"), "17.48 51.87 14.45 56.86 12.20 62.12 10.12 67.10"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "17.32 52.23 14.53 56.58 12.20 62.48 9.90 67.32"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "16.69 53.75 14.10 58.39 11.85 63.50 9.83 68.25"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="8", kv_bits="16"), "14.82 57.88 12.63 62.13 10.75 66.27 9.10 69.42"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "14.79 58.10 12.63 61.97 10.76 66.53 9.09 68.90"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "14.75 58.21 12.60 62.14 10.75 66.67 9.10 69.94"),
])

table(9, "Table 4", [ppl, acc,
    dict(metric="prefill latency", unit="ms"),
    dict(metric="decode latency", unit="ms/token"),
    dict(metric="peak memory", unit="GiB"),
], [
    (dict(method="Dense rotation"), "– – 835.23 192.60 18.311"),
    (dict(method="Fixed FHT", protocol="K4=0"), "10.83 62.34 563.64 179.45 17.928"),
    (dict(method="MirrorQuant", protocol="K4=2"), "10.81 62.41 575.79 180.38 17.930"),
    (dict(method="MirrorQuant", protocol="K4=4"), "10.79 62.60 587.85 181.23 17.933"),
    (dict(method="MirrorQuant", protocol="K4=8"), "10.79 62.53 616.03 182.46 17.939"),
], model="Llama-3-8B", benchmark="Online rotation", direction="lower")

table(9, "Table 5", [dict(benchmark=b) for b in tasks] + [acc], [
    (fp, "80.82 50.61 84.44 48.40 79.31 84.99 85.98 64.25 75.47 72.70"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="4"), "51.78 33.37 54.73 28.80 3.16 29.23 28.83 22.70 23.32 30.66"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "50.51 34.85 51.14 27.80 3.07 29.04 29.00 22.35 23.52 30.14"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="4"), "49.41 34.24 51.63 25.40 3.63 29.68 29.92 24.66 23.89 30.27"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="4"), "66.85 43.35 77.04 41.00 66.50 70.47 72.01 46.76 46.45 58.94"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "73.80 43.81 79.38 43.40 72.56 81.20 76.81 54.10 57.81 64.76"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "73.48 45.55 81.99 45.40 75.78 83.06 80.05 56.31 68.97 67.84"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "77.35 47.75 81.94 46.20 76.31 82.22 80.35 55.80 67.23 68.35"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "76.95 48.11 82.70 46.80 75.96 82.44 83.25 59.64 67.02 69.21"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="16"), "49.88 33.06 53.37 26.60 3.43 29.26 29.84 23.04 23.63 30.23"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "52.57 33.78 52.18 27.00 4.31 29.16 32.07 23.46 23.65 30.91"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="16"), "51.54 33.98 52.83 27.00 3.96 29.43 29.63 23.55 23.54 30.61"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="16"), "68.51 45.04 77.75 41.00 67.49 71.79 72.53 46.93 46.97 59.78"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "73.56 44.52 79.54 46.00 74.13 81.00 79.42 56.23 60.13 66.06"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "73.64 46.32 81.56 45.40 75.61 83.19 80.13 57.17 69.29 68.03"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "75.77 47.75 82.97 45.80 76.50 82.41 81.44 58.45 69.19 68.92"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "77.82 48.11 82.21 48.60 77.43 82.92 85.02 60.84 68.38 70.15"),
    (dict(method="RTN", weight_bits="4", activation_bits="8", kv_bits="16"), "76.09 47.49 81.94 46.60 79.00 81.13 81.44 58.45 71.31 69.27"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "78.45 49.08 82.10 46.80 79.25 82.64 83.16 60.67 71.46 70.40"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="8", kv_bits="16"), "78.69 49.18 82.92 46.80 78.83 82.36 82.91 61.52 71.31 70.50"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="8", kv_bits="16"), "79.32 48.52 83.62 47.60 78.46 84.11 83.16 60.07 72.82 70.85"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "80.27 49.90 84.22 49.20 78.58 84.42 83.54 61.77 73.97 71.76"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "79.51 50.16 84.31 48.76 78.63 84.48 83.97 62.20 74.04 71.78"),
    (dict(method="DartQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "79.64 50.41 84.39 49.20 78.69 84.55 84.43 62.63 73.96 71.99"),
    (dict(method="MirrorQuant", weight_bits="4", activation_bits="8", kv_bits="16"), "80.51 50.77 84.33 48.40 78.91 84.38 85.23 63.74 73.66 72.21"),
], model="Llama-3-70B", metric="accuracy", unit="%", direction="higher", shots="0")
coverage("Main Tables 1, 2, 4 and 5. Cross-checked the nine-task means against Table 1. Table 3 throughput and memory columns are interleaved in the source text. Later ablations and appendix excluded.")
