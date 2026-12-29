# TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
table(9, "Table 1", [dict(split=t) for t in ("SingleQA","MultiQA","Summarization","Few shot","Synthetic","Code","Average")], [
    (dict(method="Full Cache", kv_bits="16"), "45.29 45.16 26.55 68.38 59.54 46.28 50.06"),
    (dict(method="KIVI", kv_bits="3"), "43.38 37.99 27.16 68.38 59.50 44.68 48.50"),
    (dict(method="KIVI", kv_bits="5"), "45.04 45.70 26.47 68.57 59.55 46.41 50.16"),
    (dict(method="PolarQuant", kv_bits="3.9"), "45.18 44.48 26.23 68.25 60.07 45.24 49.78"),
    (dict(method="TurboQuant", kv_bits="2.5"), "44.88 44.01 26.75 68.39 59.07 46.03 49.74"),
    (dict(method="TurboQuant", kv_bits="3.5"), "45.01 45.31 26.00 68.63 59.95 46.17 50.06"),
    (dict(model="Ministral-7B-Instruct", method="Full Cache", kv_bits="16"), "47.53 49.06 26.09 66.83 53.50 47.90 49.89"),
    (dict(model="Ministral-7B-Instruct", method="TurboQuant", kv_bits="2.5"), "48.38 49.22 24.91 66.69 53.17 46.83 49.62"),
], model="Llama-3.1-8B-Instruct", benchmark="LongBench-E", benchmark_version="LongBench-V1", metric="score", direction="higher", notes="KIVI and PolarQuant skip generated-token quantization. TurboQuant applies it throughout streaming.")
coverage("Main Table 1 including both model blocks. Benchmark version from caption and subset from §2.3. Nearest-neighbor plots and appendix excluded.")
