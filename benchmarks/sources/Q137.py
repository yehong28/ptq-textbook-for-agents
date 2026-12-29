# ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference
llama = "Llama-3-8B-1M"
ruler = "S1 S2 MK1 MK2 MQ MV QA-1 QA-2 VT FWE Avg.".split()
long = "NQA MQA HQA MQue DRead GRep SAM PRetr LCC Avg.".split()
scores = [dict(benchmark="RULER / " + t, protocol="128K context") for t in ruler]
scores += [dict(benchmark="LongBench / " + t, protocol="Samples longer than 4K") for t in long]
table(6, "Table 1", scores, [
    (dict(model="Llama-3-8B-1M", method="Full attention"), "100.00 100.00 98.96 98.96 98.96 95.57 75.00 48.96 78.54 71.85 86.68 18.98 41.84 36.79 21.47 31.93 34.18 35.96 81.50 56.07 39.86"),
    (dict(model="Llama-3-8B-1M", method="Loki"), "18.75 1.04 2.08 0.00 1.56 0.78 4.17 13.54 26.04 25.35 9.33 2.26 10.19 5.48 3.16 12.17 28.97 7.84 40.52 31.44 15.78"),
    (dict(model="Llama-3-8B-1M", method="Loki (V)"), "41.67 6.25 37.50 1.04 8.07 30.73 10.42 19.79 51.67 37.50 24.46 3.20 21.01 12.41 3.86 17.07 31.24 16.23 52.57 38.10 21.74"),
    (dict(model="Llama-3-8B-1M", method="InfiniGen"), "100.00 98.96 84.38 53.13 63.28 54.95 65.63 48.96 81.67 50.35 70.13 14.39 31.46 33.63 17.94 26.65 27.38 21.97 74.30 38.58 31.81"),
    (dict(model="Llama-3-8B-1M", method="InfiniGen (V)"), "100.00 98.96 96.88 76.04 81.25 77.08 67.71 50.00 81.67 53.47 78.31 17.83 36.08 35.28 19.64 28.39 29.28 28.12 74.85 45.53 35.00"),
    (dict(model="Llama-3-8B-1M", method="Quest"), "100.00 100.00 98.96 77.08 97.65 93.49 60.42 50.00 77.08 65.63 82.03 20.13 36.63 35.00 18.14 24.55 27.11 35.63 79.00 53.64 36.65"),
    (dict(model="Llama-3-8B-1M", method="Quest (V)"), "100.00 100.00 98.96 85.42 97.92 95.49 70.83 46.88 78.75 65.63 83.99 17.26 39.51 36.78 18.71 26.41 29.49 35.80 79.50 60.05 38.17"),
    (dict(model="Llama-3-8B-1M", method="SHADOWKV"), "100.00 100.00 97.92 98.96 96.88 95.83 72.92 52.08 81.67 72.57 86.88 17.17 39.73 38.29 21.08 31.77 31.62 35.87 80.00 63.93 39.94"),
    (dict(model="GLM-4-9B-1M", method="Full attention"), "100.00 100.00 94.79 87.50 99.74 93.75 67.71 55.21 97.29 72.22 86.82 25.44 51.09 58.67 39.61 32.04 29.97 40.31 99.00 58.02 48.24"),
    (dict(model="GLM-4-9B-1M", method="Loki"), "71.88 27.08 22.92 2.08 9.90 11.46 28.13 27.08 31.04 54.17 28.57 5.82 30.60 22.73 9.20 30.09 30.35 22.70 98.92 40.77 32.35"),
    (dict(model="GLM-4-9B-1M", method="Loki (V)"), "96.88 55.21 56.25 18.75 51.04 50.52 45.83 39.58 72.71 59.72 54.65 10.89 44.97 45.44 23.51 32.07 30.56 35.34 99.50 50.27 41.39"),
    (dict(model="GLM-4-9B-1M", method="InfiniGen"), "100.00 93.75 82.29 0.00 79.43 60.16 57.29 53.13 92.71 57.29 67.60 23.67 46.31 55.69 33.91 27.49 25.44 33.48 91.83 36.96 41.64"),
    (dict(model="GLM-4-9B-1M", method="InfiniGen (V)"), "100.00 96.88 87.50 7.29 95.31 75.26 56.25 54.17 95.63 60.76 72.91 25.63 48.44 57.23 36.94 29.77 26.67 36.64 93.58 46.69 44.62"),
    (dict(model="GLM-4-9B-1M", method="Quest"), "100.00 95.83 90.62 54.17 94.01 76.30 55.21 52.08 95.83 64.58 77.86 23.81 44.53 56.41 35.49 23.54 21.73 37.39 87.00 43.80 41.52"),
    (dict(model="GLM-4-9B-1M", method="Quest (V)"), "100.00 96.88 93.75 72.92 95.83 83.07 56.25 53.13 96.88 65.97 81.47 26.00 46.32 57.54 36.42 24.58 24.52 37.71 93.50 46.52 43.68"),
    (dict(model="GLM-4-9B-1M", method="SHADOWKV"), "100.00 100.00 95.83 83.33 98.70 87.76 69.79 55.21 97.50 68.06 85.62 26.50 51.31 59.09 38.87 32.92 28.54 38.70 96.50 58.55 47.89"),
    (dict(model="Llama-3.1-8B", method="Full attention"), "100.00 100.00 98.96 91.67 98.96 95.31 82.29 47.92 68.96 71.18 85.53 31.56 55.10 57.65 29.46 35.26 34.45 29.84 100.00 67.31 48.96"),
    (dict(model="Llama-3.1-8B", method="Loki"), "68.75 32.29 32.29 20.83 42.71 28.65 41.67 33.33 24.79 29.86 35.52 2.31 18.89 10.64 5.47 19.30 31.16 15.91 94.88 44.60 27.02"),
    (dict(model="Llama-3.1-8B", method="Loki (V)"), "95.83 36.46 57.29 62.50 77.86 70.83 69.79 39.58 35.21 37.50 58.29 3.93 38.59 22.85 12.96 27.43 32.22 26.43 98.25 56.11 35.42"),
    (dict(model="Llama-3.1-8B", method="InfiniGen"), "100.00 77.08 78.13 13.54 58.07 47.40 65.63 41.67 60.83 50.35 59.27 27.23 52.72 53.89 26.81 27.72 29.61 24.42 98.93 56.89 44.25"),
    (dict(model="Llama-3.1-8B", method="InfiniGen (V)"), "100.00 88.54 87.50 26.04 79.43 77.08 72.92 43.75 57.08 55.21 68.76 29.73 53.47 55.11 28.72 28.55 31.42 26.76 99.17 62.66 46.18"),
    (dict(model="Llama-3.1-8B", method="Quest"), "100.00 98.96 97.92 34.38 93.49 88.54 70.83 44.79 65.63 68.40 76.29 29.70 49.04 53.96 27.18 27.16 30.43 29.85 98.50 57.35 44.80"),
    (dict(model="Llama-3.1-8B", method="Quest (V)"), "100.00 98.96 98.96 56.25 95.83 90.63 76.04 46.88 66.25 67.36 79.72 30.02 53.97 56.39 27.06 29.06 31.65 30.23 99.00 63.89 46.81"),
    (dict(model="Llama-3.1-8B", method="SHADOWKV"), "100.00 100.00 100.00 83.33 97.92 92.19 81.25 48.96 67.08 64.93 83.57 30.93 55.20 57.32 29.13 31.85 32.79 30.40 99.50 66.03 48.13"),
], metric="score", direction="higher", notes="(V) denotes offloading only values.")
table(7, "Table 2", [dict(protocol="MInference prefill, " + c) for c in ["8K", "16K", "32K", "64K", "128K", "256K", "Avg."]], [
    (dict(method="Llama-3-8B-1M"), "89.92 88.02 82.81 78.45 78.12 74.57 81.98"),
    (dict(method="SHADOWKV"), "90.47 88.12 83.28 77.71 78.32 74.31 82.04"),
], model=llama, benchmark="RULER", metric="score", direction="higher")
throughput = dict(benchmark="Generation", metric="throughput", unit="tokens/s", direction="higher", hardware="A100")
table(8, "Table 3", [
    dict(method="Full Attn"),
    dict(method="SHADOWKV"),
    dict(method="SHADOWKV vs Full Attn", metric="gain", unit="×"),
    dict(method="Full Attn (projected)", notes="Projected from one FlashAttention block at SHADOWKV batch size."),
    dict(method="Full Attn (Inf)", notes="Theoretical infinite batch using 2 TB/s bandwidth."),
], [
    (dict(model="Llama-3-8B-1M", protocol="60K, Full Attn batch 8, SHADOWKV batch 48"), "160.62 455.14 2.83 168.72 273.07"),
    (dict(model="Llama-3-8B-1M", protocol="122K, Full Attn batch 4, SHADOWKV batch 24"), "80.77 239.51 2.97 83.05 134.30"),
    (dict(model="Llama-3-8B-1M", protocol="244K, Full Attn batch 2, SHADOWKV batch 12"), "40.37 119.01 2.95 52.00 67.15"),
    (dict(model="Llama-3.1-8B", protocol="60K, Full Attn batch 8, SHADOWKV batch 48"), "160.93 472.77 2.94 168.72 273.07"),
    (dict(model="Llama-3.1-8B", protocol="122K, Full Attn batch 4, SHADOWKV batch 24"), "80.78 245.90 3.04 83.05 134.30"),
    (dict(model="GLM-4-9B-1M", protocol="60K, Full Attn batch 12, SHADOWKV batch 50"), "241.05 615.89 2.56 266.24 436.91"),
    (dict(model="GLM-4-9B-1M", protocol="122K, Full Attn batch 6, SHADOWKV batch 25"), "122.67 293.40 2.39 158.83 214.87"),
    (dict(model="GLM-4-9B-1M", protocol="244K, Full Attn batch 3, SHADOWKV batch 12"), "61.13 136.51 2.23 78.84 107.44"),
    (dict(model="Yi-9B-200K", protocol="60K, Full Attn batch 10, SHADOWKV batch 42"), "204.81 544.36 2.66 271.21 364.09"),
    (dict(model="Yi-9B-200K", protocol="122K, Full Attn batch 5, SHADOWKV batch 21"), "101.44 260.03 2.56 133.53 179.06"),
    (dict(model="Yi-9B-200K", protocol="244K, Full Attn batch 2, SHADOWKV batch 10"), "46.74 118.55 2.54 65.79 89.53"),
], **throughput)
table(8, "Table 4", [dict(notes="Batch size " + b) for b in "2 3 4 5 6 8 12 16 24 32 48".split()], [
    (dict(method="Full KV", protocol="Context 60K"), "89.19 111.44 126.73 142.62 147.40 160.62 OOM OOM OOM OOM OOM"),
    (dict(method="Full KV", protocol="Context 122K"), "65.12 75.16 80.77 OOM OOM OOM OOM OOM OOM OOM OOM"),
    (dict(method="Full KV", protocol="Context 244K"), "40.37 OOM OOM OOM OOM OOM OOM OOM OOM OOM OOM"),
    (dict(method="Full KV", protocol="Context 488K"), "OOM OOM OOM OOM OOM OOM OOM OOM OOM OOM OOM"),
    (dict(method="SHADOWKV", protocol="Context 60K"), "89.69 126.61 159.41 184.92 205.41 244.20 306.09 346.34 399.65 428.63 455.14"),
    (dict(method="SHADOWKV", protocol="Context 122K"), "65.61 94.28 115.01 132.23 143.77 166.72 196.73 217.24 239.51 OOM OOM"),
    (dict(method="SHADOWKV", protocol="Context 244K"), "48.39 65.95 78.92 87.83 94.07 104.73 119.01 OOM OOM OOM OOM"),
    (dict(method="SHADOWKV", protocol="Context 488K"), "29.82 41.01 47.13 50.85 53.46 OOM OOM OOM OOM OOM OOM"),
], model=llama, **throughput)
block = dict(model=llama, method="SHADOWKV", direction="lower", unit="ms")
table(9, "Table 5", [dict(metric=m) for m in ["Attention", "FFN", "SVD", "Reduce", "CosineSimilarity", "TopK", "Gather"]] + [dict(metric="Cost", unit="%")], [
    (dict(protocol="Context 64K"), "186.23 96.47 17.19 0.10 1.41 0.08 0.01 6.65"),
    (dict(protocol="Context 128K"), "721.13 193.32 26.62 0.20 2.77 0.14 0.02 3.25"),
    (dict(protocol="Context 256K"), "2880.21 392.77 50.56 0.42 6.11 0.11 0.03 1.75"),
    (dict(protocol="Context 512K"), "11720.30 789.23 108.38 0.84 12.19 0.15 0.06 0.97"),
], benchmark="Transformer block prefill latency", **block)
table(9, "Table 6", [dict(metric=m) for m in ["GEMM+Softmax", "Max", "TopK", "Recompute K (Overlapped)", "Fetch V", "Attention", "FFN", "QKV"]], [
    (dict(protocol="48×64K"), "0.56 0.07 0.14 1.25 1.84 0.23 0.33 0.05"),
    (dict(protocol="24×128K"), "0.58 0.07 0.15 1.36 1.66 0.21 0.29 0.05"),
    (dict(protocol="12×256K"), "0.65 0.07 0.16 1.49 1.75 0.19 0.25 0.05"),
    (dict(protocol="6×512K"), "0.71 0.07 0.17 1.51 1.69 0.18 0.23 0.05"),
], benchmark="Transformer block decoding latency", **block)
table(9, "Table 7", [dict(benchmark="RULER / " + t) for t in "N-S1 N-S2 N-MK1 N-MK2 N-MQ N-MV QA-1 QA-2 VT FWE Avg.".split()], [
    (dict(method="SHADOWKV", notes="0 (0.000 %) outlier chunks"), "100.00 100.00 96.88 85.42 73.18 70.83 43.75 39.58 73.54 57.29 74.05"),
    (dict(method="SHADOWKV", notes="1 (0.006 %) outlier chunks"), "100.00 100.00 97.92 98.96 95.83 94.79 70.83 51.04 70.63 70.14 85.01"),
    (dict(method="SHADOWKV", notes="2 (0.012 %) outlier chunks"), "100.00 100.00 97.92 98.96 95.57 95.57 70.83 51.04 72.08 70.49 85.25"),
    (dict(method="SHADOWKV", notes="4 (0.024 %) outlier chunks"), "100.00 100.00 97.92 98.96 95.83 95.57 71.88 51.04 74.38 71.18 85.68"),
    (dict(method="SHADOWKV", notes="8 (0.049 %) outlier chunks"), "100.00 100.00 97.92 98.96 95.57 95.05 72.92 51.04 78.13 72.57 86.22"),
    (dict(method="SHADOWKV", notes="16 (0.098 %) outlier chunks"), "100.00 100.00 97.92 98.96 96.09 95.31 72.92 51.04 80.42 71.53 86.42"),
    (dict(method="SHADOWKV", notes="32 (0.195 %) outlier chunks"), "100.00 100.00 97.92 98.96 96.35 95.57 72.92 52.08 81.25 72.22 86.73"),
    (dict(method="SHADOWKV", notes="48 (0.293 %) outlier chunks"), "100.00 100.00 97.92 98.96 96.88 95.83 72.92 52.08 81.67 72.57 86.88"),
    (dict(method="Quest (Ref.)"), "100.00 100.00 98.96 77.08 97.65 93.49 60.42 50.00 77.08 65.63 82.03"),
    (dict(method="Full Attn (Ref.)"), "100.00 100.00 98.96 98.96 98.96 95.57 75.00 48.96 78.54 71.85 86.68"),
], model=llama, metric="score", direction="higher", protocol="128K context")
coverage("Main-body Tables 1–7. RULER and LongBench task columns include their respective published averages. Projected and theoretical throughput remain separate from measurements. Figures and appendices excluded.")
