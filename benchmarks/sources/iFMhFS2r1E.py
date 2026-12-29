# NibbleMLA: Dual-Axis FP4 Attention over a Single Latent Cache
cols = [dict(benchmark="KV cache", metric="bytes per token", direction="lower"),
        dict(benchmark="GSM8K", metric="accuracy", protocol="500 problems"),
        dict(benchmark="AIME", metric="accuracy", protocol="60 problems"),
        dict(benchmark="RULER", metric="mean recall", protocol="13 tasks, 128K, 100 samples per task"),
        dict(benchmark="LongBench-v2", metric="accuracy", protocol="503 questions, 128K")]
table(7, "Table 1", cols, [
    (dict(method="fp8", format="FP8 cache, BF16 attention"), "584 0.958 0.483 0.920 0.475"),
    (dict(method="sage3", format="Per-16 channels, centered, BF16 attention"), "288 0.944 0.417 0.910 0.453"),
    (dict(method="group16 fp4", format="Per-16 channels, BF16 attention"), "288 0.930 0.450 0.914 0.467"),
    (dict(method="scalesearch fp4", format="Per-16 channels searched, BF16 attention"), "288 0.918 0.383 0.918 0.467"),
    (dict(method="naive fp4", format="Per-token, BF16 attention"), "257 0.912 0.417 0.914 0.451"),
    (dict(method="NibbleMLA", format="Per-token + H512, FP4 attention"), "257 0.960 0.467 0.913 0.485"),
], model="DeepSeek-V4-Flash", direction="higher")
shapes = [dict(protocol="Batch " + b + ", top-k " + k) for b in ("8", "64", "128") for k in ("128", "512", "2048")]
table(7, "Table 2", shapes + [dict(protocol="Mean over nine shapes")], [
    (dict(method="FP8 cache, 584 B"), "11.23 11.90 14.35 12.20 21.33 41.30 13.37 24.75 68.09 24.28"),
    (dict(method="DeepSeek-V4.1 FP4, 288 B"), "9.80 18.40 13.60 10.81 19.45 34.29 11.99 20.70 55.79 21.65"),
    (dict(method="NibbleMLA, 257 B"), "9.92 10.74 12.58 10.86 19.38 32.54 12.07 20.45 54.99 20.39"),
    (dict(method="NibbleMLA vs FP8", metric="speedup", direction="higher", unit="×"), "1.13 1.11 1.14 1.12 1.10 1.27 1.11 1.21 1.24 1.19"),
    (dict(method="NibbleMLA vs FP4 288 B", metric="speedup", direction="higher", unit="×"), "0.99 1.71 1.08 1.00 1.00 1.05 0.99 1.01 1.01 1.06"),
], benchmark="Decode-attention kernel", metric="latency", unit="µs", model="DeepSeek-V4-Flash", hardware="Blackwell GPU", direction="lower",
   notes="8192 KV positions, d=512, 64 query heads, minimum over three interleaved rounds of 100 runs. Mean speedup uses the ratio of means.")
coverage("Main-body Tables 1 and 2. Table 1 marks the GSM8K results of group16 fp4, scalesearch fp4 and naive fp4 as significantly below FP8. Table 2 flags the official kernel’s slow shape (8, 512). Excludes figures, prose and appendices.")
