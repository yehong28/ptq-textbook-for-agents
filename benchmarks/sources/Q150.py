# STAR-KV: Low-Rank KV Cache Compression via Soft Thresholding for Adaptive Rank Control
ppl = [dict(benchmark=b, metric="perplexity", direction="lower") for b in ["WikiText-2", "C4", "lm-avg."]]
qa = [dict(benchmark=b, metric="accuracy", shots="0", evaluator="LM-Eval-Harness", unit="%", direction="higher") for b in "OBQA PIQA ARC-e ARC-c Hella Wino Avg.".split()]
table(7, "Table 1", ppl + qa, [
    (dict(method="Uncompressed", model="LongChat-7B-v1.5", protocol="KV compression 0%"), "6.86 9.93 8.40 41.00 76.28 71.84 41.38 71.20 67.48 61.53"),
    (dict(method="Palu", model="LongChat-7B-v1.5", protocol="KV compression 50%"), "7.37 11.67 9.52 38.20 73.78 67.63 37.63 68.43 65.27 58.49"),
    (dict(method="ReCalKV", model="LongChat-7B-v1.5", protocol="KV compression 70%"), "9.01 13.63 11.32 35.20 68.55 58.84 33.53 63.18 59.12 53.07"),
    (dict(method="STAR-KV", model="LongChat-7B-v1.5", protocol="KV compression 60%"), "6.83 9.98 8.41 41.80 75.90 72.69 41.47 70.49 66.85 61.53"),
    (dict(method="STAR-KV", model="LongChat-7B-v1.5", protocol="KV compression 75%"), "7.34 10.44 8.89 42.60 74.86 71.63 41.55 68.52 63.77 60.49"),
    (dict(method="Uncompressed", model="LLaMA-2-7B", protocol="KV compression 0%"), "5.12 7.04 6.08 44.20 78.07 76.30 46.42 76.00 69.30 65.05"),
    (dict(method="Palu", model="LLaMA-2-7B", protocol="KV compression 50%"), "5.63 8.38 7.01 43.60 76.33 73.02 42.57 73.39 66.67 62.60"),
    (dict(method="ReCalKV", model="LLaMA-2-7B", protocol="KV compression 70%"), "6.75 13.63 11.32 39.80 74.48 70.37 39.42 69.59 65.75 59.90"),
    (dict(method="STAR-KV", model="LLaMA-2-7B", protocol="KV compression 60%"), "5.49 7.45 6.47 43.40 79.22 75.55 44.71 74.63 68.51 64.34"),
    (dict(method="STAR-KV", model="LLaMA-2-7B", protocol="KV compression 75%"), "5.86 8.02 6.94 43.00 78.18 73.78 41.64 73.14 66.61 62.73"),
    (dict(method="Uncompressed", model="LLaMA-3-8B-Inst", protocol="KV compression 0%"), "7.74 12.61 10.18 43.00 78.51 81.61 56.57 75.95 71.59 67.87"),
    (dict(method="Palu", model="LLaMA-3-8B-Inst", protocol="KV compression 50%"), "9.43 17.37 13.40 42.40 76.12 76.14 49.06 70.33 71.82 64.31"),
    (dict(method="STAR-KV", model="LLaMA-3-8B-Inst", protocol="KV compression 60%"), "8.52 13.51 11.01 42.20 78.13 79.29 49.83 73.37 69.69 65.42"),
    (dict(method="STAR-KV", model="LLaMA-3-8B-Inst", protocol="KV compression 75%"), "10.20 15.46 12.83 42.20 78.02 77.57 49.32 71.59 66.22 64.15"),
])
table(7, "Table 2", [dict(benchmark="LongBench / " + t) for t in "Qasper QMSum TriviaQA MultiQA TREC MultiNews VCSum Avg.".split()], [
    (dict(method="Uncompressed", model="LongChat-7B-v1.5", protocol="KV compression 0%"), "27.7 22.7 82.3 43.0 68.5 26.1 15.4 40.81"),
    (dict(method="Palu", model="LongChat-7B-v1.5", protocol="KV compression 30%"), "23.81 22.64 80.61 44.15 64.5 25.4 14.08 39.31"),
    (dict(method="Palu", model="LongChat-7B-v1.5", protocol="KV compression 50%"), "21.1 22.4 75.81 40.78 62.5 22.6 12.58 36.8"),
    (dict(method="STAR-KV", model="LongChat-7B-v1.5", protocol="KV compression 60%"), "22.58 22.4 81.3 41.04 65.0 25.7 15.6 39.09"),
    (dict(method="Uncompressed", model="LLaMA-3.1-8B-Inst", protocol="KV compression 0%"), "25.19 23.2 92.00 39.90 72.5 26.9 15.91 42.23"),
    (dict(method="Palu", model="LLaMA-3.1-8B-Inst", protocol="KV compression 30%"), "14.47 23.3 86.71 26.57 73.0 26.19 8.33 36.93"),
    (dict(method="Palu", model="LLaMA-3.1-8B-Inst", protocol="KV compression 50%"), "15.38 22.10 73.36 27.58 63.5 21.66 1.95 32.21"),
    (dict(method="STAR-KV", model="LLaMA-3.1-8B-Inst", protocol="KV compression 60%"), "23.2 22.4 89.06 36.34 67.0 25.89 13.2 39.58"),
], metric="score", direction="higher")
table(8, "Table 3", [dict(benchmark="RULER / " + t) for t in "MK1 MK2 MQ MV S1 S2 S3 FWE SQ Avg.".split()], [
    (dict(method="Uncompressed", model="LongChat-7B-v1.5", protocol="KV compression 0%"), "99.80 99.60 98.40 96.55 100.0 100.0 100.0 48.20 56.72 88.80"),
    (dict(method="Palu", model="LongChat-7B-v1.5", protocol="KV compression 50%"), "99.80 98.80 75.30 97.40 100.0 100.0 98.60 42.40 53.25 85.06"),
    (dict(method="STAR-KV", model="LongChat-7B-v1.5", protocol="KV compression 60%"), "99.40 99.60 98.50 96.55 100.0 100.0 99.80 46.00 54.45 88.26"),
    (dict(method="STAR-KV, diff. seed", model="LongChat-7B-v1.5", protocol="KV compression 60%"), "99.20 99.80 98.35 97.60 100.0 100.0 100.0 49.93 53.48 88.71"),
    (dict(method="Uncompressed", model="LLaMA-3.1-8B-Inst", protocol="KV compression 0%"), "100.0 99.8 99.9 98.95 100.0 100.0 99.6 96.07 78.12 96.94"),
    (dict(method="Palu", model="LLaMA-3.1-8B-Inst", protocol="KV compression 50%"), "98.60 99.80 75.35 69.65 99.80 96.60 88.40 85.13 58.58 85.06"),
    (dict(method="STAR-KV", model="LLaMA-3.1-8B-Inst", protocol="KV compression 60%"), "98.4 86.0 85.1 84.0 100.0 100.0 92.0 87.73 68.05 89.03"),
], metric="score", unit="%", direction="higher", notes="4K sequence length")
table(8, "Table 4", [
    dict(benchmark="KV cache", metric="compression", unit="×"),
    dict(benchmark="ARC-e, ARC-c, OBQA, PIQA, Hella", metric="average accuracy", shots="0", unit="%"),
], [
    (dict(method="Uncompressed", effective_bits="16"), "1 60.34"),
    (dict(method="KIVI-2-gs32-r32", effective_bits="3.16"), "5.1 60.3"),
    (dict(method="KVQuant-2bit-1%", effective_bits="2.33"), "6.9 58.00"),
    (dict(method="Palu (50%)", effective_bits="3"), "10.4 56.42"),
    (dict(method="Palu (50%)", effective_bits="4"), "8.0 56.71"),
    (dict(method="STAR-KV (60%)", effective_bits="3.2", mixed_precision="First 20% channels at 4 bits, remaining at 3 bits"), "12.5 60.12"),
    (dict(method="STAR-KV (75%)", effective_bits="3.2", mixed_precision="First 20% channels at 4 bits, remaining at 3 bits"), "20.0 59.18"),
], model="LongChat-7B-v1.5", direction="higher")
table(9, "Table 5", [dict(method="Pytorch SDPA"), dict(method="STAR-KV"), dict(method="STAR-KV vs Pytorch SDPA", metric="gain", unit="×")], [
    (dict(protocol="1K, SDPA batch 16, STAR-KV batch 128"), "249.8 751.0 3.01"),
    (dict(protocol="2K, SDPA batch 8, STAR-KV batch 64"), "130.4 400.7 3.07"),
    (dict(protocol="4K, SDPA batch 4, STAR-KV batch 32"), "69.0 212.2 3.07"),
    (dict(protocol="8K, SDPA batch 2, STAR-KV batch 16"), "35.6 110.6 3.11"),
    (dict(protocol="16K, SDPA batch 1, STAR-KV batch 8"), "18.0 56.6 3.14"),
], model="LLaMA-2-7B", benchmark="End-to-end generation", metric="throughput", direction="higher", unit="tokens/s", hardware="NVIDIA RTX 4090")
coverage("Main-body Tables 1–5. The accuracy aggregate in Table 4 excludes Wino. Compression percentages, compression multiples and effective KV precision are separate. Excludes figures and appendices.")
