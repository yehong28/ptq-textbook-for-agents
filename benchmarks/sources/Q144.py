# RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization
table(2, "Table 1", [dict(protocol=n + " clusters") for n in ("8", "16")], [
    (dict(model="RWKV 6-7B"), "2.01 0.78"),
    (dict(model="RWKV 6-14B"), "1.98 0.78"),
    (dict(model="LLaMA 2-7B"), "0.96 0.65"),
    (dict(model="LLaMA 2-14B", notes="Size as printed."), "0.89 0.64"),
], method="KMeans", benchmark="Weight clustering", metric="average relative cluster loss", direction="lower")
models = ["RWKV7-0.1B", "RWKV7-0.5B", "RWKV7-1.47B", "RWKV6-1B", "RWKV6-3B", "RWKV6-7B", "RWKV6-14B"]
language = [dict(benchmark="0-shot9", shots="0", evaluator="LM-evaluation-harness 0.4.4", metric="average accuracy", direction="higher"),
            dict(benchmark="LAMBADA", metric="perplexity", direction="lower")]
table(6, "Table 2", [dict(model=m, **c) for m in models for c in language], [
    (dict(method="FloatingPoint", effective_bits="16"), "43.02 14.21 48.67 7.21 55.08 4.80 54.39 4.60 58.32 3.83 61.69 3.21 63.65 3.02"),
    (dict(method="RTN", effective_bits="3.25"), "36.22 152.82 39.99 57.11 45.46 11.43 49.84 6.39 54.17 4.71 58.34 3.87 61.16 3.34"),
    (dict(method="GPTQ", effective_bits="3.25"), "37.92 63.54 41.16 23.29 51.15 7.93 50.55 6.43 53.94 4.88 59.28 3.72 60.18 3.43"),
    (dict(method="AWQ", effective_bits="3.25"), "36.20 132.06 68.92 5.92 43.62 15.27 44.41 17.97 47.24 11.97 49.48 8.33 49.35 8.18"),
    (dict(method="QuaRot", effective_bits="3.25"), "34.53 243.99 40.17 76.89 50.81 9.39 45.02 29.38 48.24 22.67 54.29 8.81 54.76 14.05"),
    (dict(method="kMeans", effective_bits="3.25"), "38.21 87.06 44.59 20.19 52.77 6.57 47.02 15.93 53.06 8.27 55.72 4.69 61.40 4.61"),
    (dict(method="GPTVQ", effective_bits="3.25"), "40.25 23.75 43.64 14.15 52.06 5.54 49.86 6.11 54.23 4.31 58.57 3.49 59.63 3.15"),
    (dict(method="VPTQ", effective_bits="3.25"), "35.78 128.59 40.14 30.63 45.83 11.13 43.89 14.67 48.22 7.77 53.06 4.75 57.87 3.62"),
    (dict(method="RTN", effective_bits="3.5"), "38.08 81.14 43.02 25.09 51.74 7.89 51.76 5.83 54.42 4.50 59.20 3.59 60.84 3.31"),
    (dict(method="GPTQ", effective_bits="3.5"), "39.33 40.16 45.73 13.07 52.28 6.55 51.23 5.86 54.89 4.54 60.07 3.68 61.14 3.29"),
    (dict(method="AWQ", effective_bits="3.5"), "38.31 55.72 42.40 16.98 44.61 10.71 51.20 10.07 48.40 8.77 50.50 7.07 50.86 6.06"),
    (dict(method="QuaRot", effective_bits="3.5"), "37.26 126.19 40.84 40.38 51.98 7.94 47.00 16.29 51.01 16.99 56.95 6.44 56.33 10.63"),
    (dict(method="kMeans", effective_bits="3.5"), "39.55 36.26 43.07 17.05 52.77 6.57 50.03 8.24 54.99 6.28 59.51 3.96 61.15 3.84"),
    (dict(method="GPTVQ", effective_bits="3.5"), "40.10 25.82 44.13 10.88 52.13 5.51 50.29 5.74 55.12 4.12 59.70 3.30 59.76 3.34"),
    (dict(method="VPTQ", effective_bits="3.5"), "37.07 74.70 41.06 25.03 47.38 9.52 43.82 14.74 48.86 8.62 52.95 4.47 57.93 3.75"),
    (dict(method="Ours", effective_bits="3.275"), "41.10 18.41 46.01 9.39 52.40 5.24 51.69 5.29 55.79 3.88 60.19 3.23 62.69 2.89"),
])
vision = [dict(benchmark="ImageNet", metric="Top-1 accuracy"), dict(benchmark="COCO", metric="Box AP"), dict(benchmark="ADE20K", metric="MIoU")]
table(7, "Table 3", [dict(model=m, **c) for m in ("RWKV-T", "RWKV-S") for c in vision], [
    (dict(method="FloatingPoint", effective_bits="16"), "75.10 41.70 43.3 80.10 44.8 47.2"),
    (dict(method="GPTQ", effective_bits="3.5"), "69.74 39.85 41.20 78.30 43.37 45.50"),
    (dict(method="AWQ", effective_bits="3.5"), "68.50 39.03 38.88 78.00 42.90 42.88"),
    (dict(method="GPTVQ", effective_bits="3.5"), "70.31 40.14 41.65 78.65 44.03 45.00"),
    (dict(method="VPTQ", effective_bits="3.5"), "67.21 39.02 40.14 76.40 42.01 43.54"),
    (dict(method="Ours", effective_bits="3.275"), "70.41 40.22 41.70 78.74 43.95 46.09"),
], direction="higher")
table(7, "Table 4", [
    dict(method="FP", metric="speed", unit="tokens/sec"),
    dict(method="Quantized", effective_bits="3.275", metric="speed", unit="tokens/sec"),
    dict(method="Quantized vs FP", effective_bits="3.275", metric="speedup", unit="×"),
    dict(method="FP", metric="memory", unit="GB", direction="lower"),
    dict(method="Quantized", effective_bits="3.275", metric="memory", unit="GB", direction="lower"),
    dict(method="Quantized vs FP", effective_bits="3.275", metric="memory saving", unit="×"),
], [
    (dict(model="RWKV6-3B"), "32.95 51.29 1.55 5.88 1.65 3.56"),
    (dict(model="RWKV6-7B"), "30.75 62.42 2.03 13.91 4.25 3.27"),
    (dict(model="RWKV6-14B"), "16.02 34.32 2.14 26.07 9.21 2.83"),
], benchmark="Generation", hardware="NVIDIA A6000", direction="higher")
table(7, "Table 5", [dict(method=m, effective_bits=b, **c) for m, b in [("GPTQ", "3.5"), ("GPTVQ", "3.5"), ("Ours", "3.275")] for c in language], [
    (dict(model="(↓) RWKV7-0.1B"), "39.33 40.16 38.49 55.30 40.69 24.71"),
    (dict(model="RWKV7-0.5B"), "45.36 13.07 43.85 20.16 45.03 13.49"),
    (dict(model="RWKV7-1.47B"), "52.28 6.55 51.31 6.85 52.23 6.54"),
    (dict(model="RWKV6-1B"), "51.20 5.86 49.70 5.52 51.44 5.32"),
    (dict(model="RWKV6-3B"), "55.24 4.54 54.86 4.41 55.40 3.97"),
    (dict(model="RWKV6-7B"), "59.20 3.59 48.29 3.41 60.18 3.21"),
    (dict(model="RWKV6-14B"), "61.14 3.29 59.86 3.31 62.03 2.89"),
], protocol="Hybrid quantization ablation")
table(7, "Table 6", [dict(model=m, **c) for m in models[:3] for c in language], [
    (dict(method="(↓) Variance"), "40.67 20.80 42.51 9.74 51.29 5.90"),
    (dict(method="CV"), "39.09 22.36 40.92 10.10 51.58 5.79"),
    (dict(method="Range"), "39.92 23.78 40.24 10.41 51.37 5.82"),
    (dict(method="MAD"), "38.97 22.65 42.33 10.02 51.95 6.04"),
    (dict(method="MSE"), "37.99 28.56 42.60 10.22 51.05 6.87"),
    (dict(method="IE"), "41.01 20.03 45.12 9.67 52.12 5.31"),
    (dict(method="Ours"), "41.04 19.70 45.54 9.55 52.32 5.24"),
], protocol="Hybrid quantization proxy ablation")
table(8, "Table 7", [dict(method=m, **c) for m in ["Without codebook optimization", "With codebook optimization"] for c in language], [
    (dict(model="RWKV7-0.1B"), "40.69 24.71 41.09 18.41"),
    (dict(model="RWKV7-0.5B"), "45.03 13.49 46.01 9.39"),
    (dict(model="RWKV7-1.47B"), "52.24 6.54 52.41 5.24"),
    (dict(model="RWKV6-1B"), "51.45 5.32 51.69 5.29"),
    (dict(model="RWKV6-3B"), "55.48 3.97 55.79 3.88"),
    (dict(model="RWKV6-7B"), "60.18 3.21 60.19 3.23"),
    (dict(model="RWKV6-14B"), "62.03 2.89 62.69 2.89"),
])
coverage("Main-body Tables 1–7. Bpw is stored as effective bits. Table 6 uses the RWKV7 model names from §4.1 for abbreviated RWK7 labels. Table 7 and Table 2 retain their distinct values. Figures and appendices excluded.")
