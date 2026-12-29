# Q397 | SALS: Sparse Attention in Latent Space for KV Cache Compression

table(
    7, "Table 2",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","protocol": "strict"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","protocol": "flexible"},
        {"benchmark": "CoQA","metric": "Score","direction": "higher"},
    ],
    [
        ({"method": "baseline"}, "0.2335 0.2335 0.5997"),
        ({"method": "KIVI-4"}, "0.2297 0.2305 0.5992"),
        ({"method": "KIVI-2"}, "0.2047 0.2047 0.6010"),
        ({"method": "Palu-30%(3bit)"}, "0.1713 0.1759 0.5938"),
        ({"method": "Palu-50%(3bit)"}, "0.0614 0.0879 0.5560"),
        ({"method": "SALS-25%"}, "0.2312 0.2343 0.5975"),
        ({"method": "SALS-12.5%"}, "0.2176 0.2229 0.6070"),
    ],
    model="LLaMA2–7B–chat",
)

table(
    8, "Table 3",
    [
        {"split": "Single-QA"},
        {"split": "Multi-QA"},
        {"split": "Summarization"},
        {"split": "Few-shot"},
        {"split": "Synthetic"},
        {"split": "Code"},
        {"split": "Avg"},
    ],
    [
        ({"model": "LLaMA2-7B-chat","method": "baseline"}, "24.50 22.18 23.64 62.80 6.50 56.29 32.65"),
        ({"model": "LLaMA2-7B-chat","method": "KIVI-4bit"}, "24.76 22.22 23.40 62.67 6.75 56.42 32.70"),
        ({"model": "LLaMA2-7B-chat","method": "Palu-30% (3bit)"}, "22.36 22.01 22.66 60.39 7.50 50.53 30.91"),
        ({"model": "LLaMA2-7B-chat","method": "SALS-25%"}, "24.37 22.50 23.40 63.01 6.50 53.80 32.26"),
        ({"model": "LLaMA2-7B-chat","method": "KIVI-2bit"}, "23.11 21.40 22.67 62.81 5.75 55.84 31.93"),
        ({"model": "LLaMA2-7B-chat","method": "Palu-50% (3bit)"}, "20.48 22.18 21.44 54.62 5.75 37.07 26.92"),
        ({"model": "LLaMA2-7B-chat","method": "SALS-12.5%"}, "24.81 22.52 23.08 62.84 5.00 53.58 31.97"),
        ({"model": "Mistral-7B-v0.2","method": "baseline"}, "36.43 29.65 28.06 66.72 44.87 52.96 43.12"),
        ({"model": "Mistral-7B-v0.2","method": "KIVI-4bit"}, "36.34 29.85 28.09 66.81 44.67 52.90 43.11"),
        ({"model": "Mistral-7B-v0.2","method": "Palu-30% (3bit)"}, "29.48 36.40 27.20 65.73 53.19 40.77 34.74"),
        ({"model": "Mistral-7B-v0.2","method": "SALS-25%"}, "36.61 29.92 27.57 66.63 43.54 52.49 42.79"),
        ({"model": "Mistral-7B-v0.2","method": "KIVI-2bit"}, "35.34 28.63 27.72 66.77 39.68 52.63 41.80"),
        ({"model": "Mistral-7B-v0.2","method": "Palu-50% (3bit)"}, "26.73 32.72 25.73 63.25 18.57 44.43 35.71"),
        ({"model": "Mistral-7B-v0.2","method": "SALS-12.5%"}, "35.18 29.88 27.18 66.98 35.32 51.39 40.99"),
    ],
    benchmark="LongBench",
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Accuracy and task scores only. Compression and memory access ratios are omitted. Other tables, figures and appendix results remain outside this extraction.")
