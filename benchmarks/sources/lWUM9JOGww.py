# Tailoring the Quantization Space for 1-Bit KV Cache Compression
cal = "64 windows of 2048 tokens, 48 gpqa main and 16 codeparrot-clean"
fp = dict(method="BF16", kv_bits="16.000/16.000", mixed_precision=None)
table(7, "Table 1", [dict(benchmark=b, metric=m) for b, m in [
    ("GSM8K", "accuracy"), ("MATH500", "score"), ("MBPP", "pass@1"), ("HumanEval", "score"), ("BBH", "score"), ("MMLU", "score"), ("General tasks", "average score")
]], [
    (dict(fp, model="Llama-3.1-8B-Instruct"), "83.62 42.20 59.60 62.20 73.38 62.64 63.94"),
    (dict(model="Llama-3.1-8B-Instruct", method="CQ", kv_bits="1.250/1.250", calibration=cal), "68.01 19.60 52.00 54.27 40.08 54.21 48.03"),
    (dict(model="Llama-3.1-8B-Instruct", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "76.95 29.40 55.00 53.66 48.46 56.43 53.32"),
    (dict(model="Llama-3.1-8B-Instruct", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "73.39 31.40 50.20 57.93 48.57 58.33 53.30"),
    (dict(model="Llama-3.1-8B-Instruct", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "81.73 34.00 58.40 58.54 64.28 58.33 59.21"),
    (dict(fp, model="Qwen3-4B"), "86.28 72.60 64.00 81.71 78.03 74.72 76.22"),
    (dict(model="Qwen3-4B", method="CQ", kv_bits="1.250/1.250", calibration=cal), "70.36 60.80 45.40 65.85 52.08 64.14 59.77"),
    (dict(model="Qwen3-4B", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "84.53 66.80 62.60 76.22 68.80 67.21 71.03"),
    (dict(model="Qwen3-4B", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "65.58 52.40 46.20 67.68 49.57 63.29 57.45"),
    (dict(model="Qwen3-4B", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "85.44 69.80 62.60 77.44 68.28 71.26 72.47"),
], direction="higher", unit="%", protocol="Greedy decoding", mixed_precision="Last 64 tokens kept in full precision")

table(7, "Table 2", [dict(benchmark=b) for b in ("AIME 2024", "AIME 2025", "LiveCodeBench v6", "SciBench", "Reasoning average")], [
    (dict(fp, model="Qwen3-4B-Thinking-2507"), "74.44±1.92 74.44±5.09 45.85±0.62 73.99±0.43 67.18±1.37"),
    (dict(model="Qwen3-4B-Thinking-2507", method="CQ", kv_bits="1.250/1.250", calibration=cal), "26.67±3.33 14.44±5.09 18.99±0.44 54.00±0.94 28.52±1.54"),
    (dict(model="Qwen3-4B-Thinking-2507", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "7.78±1.92 6.67±3.33 9.16±0.38 27.94±2.08 12.89±1.10"),
    (dict(model="Qwen3-4B-Thinking-2507", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "44.44±6.94 38.89±1.92 34.66±0.33 68.69±0.55 46.67±1.81"),
    (dict(model="Qwen3-4B-Thinking-2507", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "68.89±1.92 56.67±3.33 43.00±0.47 73.65±0.60 60.55±0.98"),
    (dict(fp, model="DeepSeek-R1-Distill-Llama-8B"), "53.33±3.33 31.11±1.92 39.68±0.56 38.49±0.30 40.65±0.98"),
    (dict(model="DeepSeek-R1-Distill-Llama-8B", method="CQ", kv_bits="1.250/1.250", calibration=cal), "26.67±3.33 26.67±5.77 23.29±0.45 35.45±1.61 28.02±1.72"),
    (dict(model="DeepSeek-R1-Distill-Llama-8B", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "35.56±5.09 18.89±3.85 20.98±0.65 33.62±0.44 27.26±1.61"),
    (dict(model="DeepSeek-R1-Distill-Llama-8B", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "44.44±5.09 24.44±5.09 32.67±1.15 34.83±1.64 34.10±1.87"),
    (dict(model="DeepSeek-R1-Distill-Llama-8B", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "48.89±6.94 31.11±1.92 32.95±0.61 39.11±1.50 38.02±1.85"),
    (dict(fp, model="Phi4-14B-Reasoning-Plus"), "71.11±1.92 66.67±3.33 46.60±0.71 48.22±1.03 58.15±1.01"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="CQ", kv_bits="1.250/1.250", calibration=cal), "52.22±3.85 31.11±5.09 13.33±0.55 33.14±1.34 32.45±1.64"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "41.11±10.18 35.56±1.92 21.93±0.29 41.57±1.86 35.04±2.63"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "63.33±6.67 55.56±5.09 37.12±1.04 44.99±0.65 50.25±2.12"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="TaSQ", kv_bits="1.263/1.250", calibration=cal), "71.11±5.09 60.00±0.00 41.20±0.52 50.58±1.90 55.72±1.36"),
], metric="score", unit="%", direction="higher", protocol="Thinking, temperature 0.6, top-p 0.95, up to 32,768 generated tokens", mixed_precision="First 64 and most recent 256 tokens in full precision", notes="Mean ± standard deviation over three seeds.")

table(8, "Table 3", [dict(protocol="Context length " + x) for x in ("4k", "8k", "16k", "32k", "64k")], [
    (dict(fp, model="Llama-3.1-8B-Instruct"), "98.50±1.73 98.83±0.76 98.67±0.29 98.67±0.76 98.17±1.04"),
    (dict(model="Llama-3.1-8B-Instruct", method="CQ", kv_bits="1.250/1.250", calibration=cal), "19.33±1.61 15.50±3.61 12.67±1.26 12.83±3.18 6.33±1.26"),
    (dict(model="Llama-3.1-8B-Instruct", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "84.83±0.29 81.67±3.18 64.00±2.18 21.33±2.25 1.83±0.29"),
    (dict(model="Llama-3.1-8B-Instruct", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "89.17±1.61 86.00±1.32 86.83±4.25 88.17±1.15 82.17±0.58"),
    (dict(model="Llama-3.1-8B-Instruct", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "93.33±2.08 93.17±0.76 92.00±1.32 93.67±1.04 93.17±0.76"),
    (dict(fp, model="Qwen3-4B-Thinking-2507"), "100.00±0.00 100.00±0.00 99.83±0.29 99.67±0.29 95.33±2.36"),
    (dict(model="Qwen3-4B-Thinking-2507", method="CQ", kv_bits="1.250/1.250", calibration=cal), "71.50±1.73 63.33±4.01 48.17±0.29 21.83±1.04 10.50±2.78"),
    (dict(model="Qwen3-4B-Thinking-2507", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "99.83±0.29 27.67±2.25 0.00±0.00 0.00±0.00 0.00±0.00"),
    (dict(model="Qwen3-4B-Thinking-2507", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "97.83±2.47 97.00±0.50 93.67±0.76 91.17±0.29 73.00±2.18"),
    (dict(model="Qwen3-4B-Thinking-2507", method="TaSQ", kv_bits="1.266/1.250", calibration=cal), "99.83±0.29 98.67±0.76 98.83±0.58 98.50±0.00 81.50±1.50"),
    (dict(fp, model="Phi4-14B-Reasoning-Plus"), "99.83±0.29 99.83±0.29 99.67±0.29 99.50±0.00 –"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="CQ", kv_bits="1.250/1.250", calibration=cal), "62.00±1.32 54.83±3.33 47.67±3.51 34.33±4.25 –"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="NovaKV", kv_bits="1.375/1.250", calibration=cal), "97.33±1.26 91.83±1.61 62.50±3.28 0.00±0.00 –"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="NSNQuant", kv_bits="1.238/1.238", calibration="Calibration-free"), "98.67±0.76 98.17±1.44 98.00±0.50 92.67±1.26 –"),
    (dict(model="Phi4-14B-Reasoning-Plus", method="TaSQ", kv_bits="1.263/1.250", calibration=cal), "99.83±0.29 99.33±0.76 98.67±0.58 97.33±0.76 –"),
], benchmark="RULER needle-in-a-haystack", metric="retrieval score", unit="%", direction="higher", notes="Mean ± standard deviation over three seeds, 200 examples per setting.")

table(9, "Table 4", [dict(model="Llama-3.1-8B")], [
    (dict(method="FP16"), "6.2374"),
    (dict(method="TaSQ"), "8.4559"),
    (dict(method="TaSQ w/o query-guided weighting"), "8.5172"),
    (dict(method="TaSQ w/o cross-head normalization"), "8.5103"),
    (dict(method="TaSQ w/o covariance-aware grouping"), "10.1731"),
], benchmark="WikiText-2", metric="perplexity", direction="lower", protocol="Sequence length 2,048")

table(8, "Section 6.1, Serving efficiency", [
    dict(metric="KV cache pool", unit="tokens"), dict(metric="maximum batch size"), dict(metric="peak throughput", unit="tokens/s"),
], [
    (dict(method="BF16"), "235,257 6 220.8"),
    (dict(method="TaSQ"), "2,935,184 84 412.6"),
], benchmark="End-to-end serving", evaluator="SGLang", hardware="RTX 6000 Ada", protocol="2048 input, 32768 output", model="Qwen3-4B-Thinking-2507", direction="higher")
coverage("Main Tables 1–4 and explicit throughput and capacity numbers in §6.1. KV bit widths preserve the reported K/V pairs. Intervals in Tables 2–3 are standard deviations. Other figures and appendix excluded.")
