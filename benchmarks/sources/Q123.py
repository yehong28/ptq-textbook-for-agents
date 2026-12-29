# CommVQ: Commutative Vector Quantization for KV Cache Compression
model = "LLaMA-3.1-8B-Instruct"
longbench = ["Qasper", "QMSum", "MultiNews", "TREC", "TriviaQA", "SAMSum", "LCC", "RepoBench-P", "Average"]
infinitebench = ["R.PK", "R.Num", "R.KV", "En.Sum", "En.QA", "En.MC", "En.Dia", "Code.D", "Math.F", "Average"]
table(7, "Table 1", [dict(benchmark="LongBench / " + task) for task in longbench], [
    (dict(method="FP16 Baseline", kv_bits="16", effective_bits="16"), "25.19 23.31 26.82 72.50 91.65 43.49 52.47 49.01 48.05"),
    (dict(method="KIVI-2", kv_bits="2", effective_bits="3.00"), "22.71 24.33 27.29 72.50 92.06 43.26 51.32 47.53 47.62"),
    (dict(method="KVQuant-2", kv_bits="2", effective_bits="2.33"), "41.86 22.37 25.76 69.00 89.00 42.09 36.22 36.51 45.35"),
    (dict(method="VQLLM-2", kv_bits="2", effective_bits="2.00"), "32.39 25.20 26.22 69.95 92.01 41.03 40.58 36.19 45.45"),
    (dict(method="CommVQ-2", kv_bits="2", effective_bits="2.00"), "24.67 24.36 26.48 72.50 91.92 43.98 53.02 46.92 47.98"),
    (dict(method="KIVI-1", kv_bits="1", effective_bits="2.00"), "4.99 9.57 9.20 38.75 25.07 11.93 17.67 16.40 16.70"),
    (dict(method="KVQuant-1", kv_bits="1", effective_bits="1.33"), "1.01 8.71 6.06 1.00 1.50 6.64 11.01 11.09 5.88"),
    (dict(method="VQLLM-1", kv_bits="1", effective_bits="1.00"), "11.92 17.91 13.12 47.98 63.34 23.72 18.92 22.44 27.42"),
    (dict(method="CommVQ-1", kv_bits="1", effective_bits="1.03"), "18.86 23.02 24.34 69.00 91.61 41.83 48.78 42.08 44.94"),
], model=model, metric="score", direction="higher", protocol="Maximum sequence length 128K")
table(7, "Table 2", [dict(benchmark="InfiniteBench / " + task) for task in infinitebench], [
    (dict(method="FP16 Baseline", kv_bits="16", effective_bits="16"), "100.00 99.49 55.20 26.74 14.28 66.81 20.00 22.08 33.43 48.67"),
    (dict(method="KIVI-2", kv_bits="2", effective_bits="3.00"), "100.00 97.80 0.60 25.41 13.90 66.81 22.50 23.35 33.71 42.68"),
    (dict(method="KVQuant-2", kv_bits="2", effective_bits="2.33"), "98.81 88.81 0.00 25.02 7.77 35.81 8.00 25.63 10.29 33.34"),
    (dict(method="VQLLM-2", kv_bits="2", effective_bits="2.00"), "100.00 97.96 0.00 18.27 8.09 44.54 9.50 21.83 29.71 36.66"),
    (dict(method="CommVQ-2", kv_bits="2", effective_bits="2.00"), "100.00 93.39 12.20 24.14 14.57 67.25 18.00 22.08 33.14 42.75"),
    (dict(method="KIVI-1", kv_bits="1", effective_bits="2.00"), "1.86 0.00 0.00 12.44 3.24 55.46 4.50 23.86 34.00 15.04"),
    (dict(method="KVQuant-1", kv_bits="1", effective_bits="1.33"), "0.00 0.00 0.00 17.83 1.36 0.44 2.00 0.25 1.14 2.56"),
    (dict(method="VQLLM-1", kv_bits="1", effective_bits="1.00"), "82.37 14.75 0.00 10.46 2.69 25.33 1.50 21.83 7.43 18.48"),
    (dict(method="CommVQ-1", kv_bits="1", effective_bits="1.03"), "99.15 62.37 0.00 19.34 11.30 65.50 18.00 22.08 33.14 36.76"),
], model=model, metric="score", direction="higher")
table(8, "Table 3", [dict(benchmark="GSM8K")], [
    (dict(method="FP16 Baseline", kv_bits="16", effective_bits="16"), "76.27"),
    (dict(method="KIVI-2", kv_bits="2", effective_bits="3.00"), "73.69"),
    (dict(method="VQLLM-2", kv_bits="2", effective_bits="2.00"), "52.69"),
    (dict(method="CommVQ-2", kv_bits="2", effective_bits="2.00"), "76.04"),
    (dict(method="KIVI-1", kv_bits="1", effective_bits="2.00"), "2.20"),
    (dict(method="VQLLM-1", kv_bits="1", effective_bits="1.00"), "1.67"),
    (dict(method="CommVQ-1", kv_bits="1", effective_bits="1.03"), "66.57"),
], model=model, metric="exact match accuracy", direction="higher", unit="%")
table(8, "Table 4", [dict(benchmark="LongBench / Average")], [
    (dict(model="Llama-2-7B", checkpoint="Together.ai 32K", method="FP16", effective_bits="16"), "48.43"),
    (dict(model="Llama-2-7B", checkpoint="Together.ai 32K", method="KIVI", effective_bits="3.00"), "47.14"),
    (dict(model="Llama-2-7B", checkpoint="Together.ai 32K", method="CommVQ", effective_bits="2.00"), "47.27"),
    (dict(model="Mistral-7B", checkpoint="Mistral-7B-v0.3", method="FP16", effective_bits="16"), "53.40"),
    (dict(model="Mistral-7B", checkpoint="Mistral-7B-v0.3", method="KIVI", effective_bits="3.00"), "52.78"),
    (dict(model="Mistral-7B", checkpoint="Mistral-7B-v0.3", method="CommVQ", effective_bits="2.00"), "53.04"),
], metric="score", direction="higher")
table(9, "Table 5", [dict(protocol="Context length " + n) for n in ("8K", "32K", "128K")], [
    (dict(method="CommVQ / Naive Impl."), "2.4 9.2 36.6"),
    (dict(method="CommVQ / Optimized Impl."), "0.4 1.1 3.8"),
    (dict(method="CommVQ / Optimized vs naive", metric="speedup", unit="×", direction="higher"), "6.0 8.4 9.6"),
], model=None, notes="Table 5 does not specify the model or device.", benchmark="CommVQ implementation comparison", metric="latency per layer per token", unit="ms", direction="lower")
table(9, "Table 6", [dict(benchmark=b) for b in ["FineWeb-Edu", "GSM-8K", "Repobench-p", "KV Retrieval"]], [
    (dict(method="FP16", kv_bits="16"), "10.17 5.67 2.20 31.93"),
    (dict(method="CommVQ-2", kv_bits="2", training="Codebook and encoder trained on FineWeb-Edu"), "11.54 6.14 2.78 32.72"),
    (dict(method="CommVQ-2 vs FP16", metric="PPL Diff"), "+1.37 +0.47 +0.58 +0.79"),
], model="LLaMA-3.1 8B", metric="PPL", direction="lower")
coverage("Main-body Tables 1–6. Avg. bit is stored as effective_bits separately from the method suffix defined in §5.1. Table 4 uses the 7B model labels confirmed in §5.4. Figures and appendix tables excluded.")
