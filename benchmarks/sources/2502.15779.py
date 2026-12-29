# arXiv | 2502.15779

table(
    7, "Table 2",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-1 7B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-1 7B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-1 7B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-2 7B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-2 7B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-2 7B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-2 13B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-2 13B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-2 13B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-3 8B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-3 8B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-3 8B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-3.2 1B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-3.2 1B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-3.2 1B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "LLAMA-3.2 3B","shots": "5"},
        {"benchmark": "Four common-sense tasks, average","metric": "Accuracy","direction": "higher","model": "LLAMA-3.2 3B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLAMA-3.2 3B"},
    ],
    [
        ({"method": "BF16","format": "16-16-16","weight_bits": "16","activation_bits": "16","kv_bits": "16"}, "35.10 68.40 5.68 46.45 61.67 5.47 55.54 63.02 4.88 68.40 72.93 6.10 32.20 58.90 13.40 58.00 65.30 10.70"),
        ({"method": "BitDistiller","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16"}, "25.88 42.56 23.19 26.24 43.36 16.47 26.05 39.66 23.16 23.11 39.46 Inf 25.00 36.82 Inf 24.41 37.89 Inf"),
        ({"method": "BitDistiller","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16","protocol": "Rotation"}, "26.75 52.28 8.79 26.04 51.49 8.93 29.97 48.48 7.55 29.80 50.59 13.68 25.00 41.08 31.32 29.60 45.29 18.79"),
        ({"method": "RCP","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16","protocol": "Rotation and LDP"}, "27.34 52.29 8.28 28.04 51.10 8.18 37.27 51.71 7.27 31.87 50.86 12.48 26.30 41.35 27.46 31.40 45.71 16.96"),
        ({"method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "24.45 43.08 19.98 26.59 44.93 17.40 24.72 36.73 32.43 23.29 39.75 Inf 24.66 37.55 Inf 24.26 37.26 Inf"),
        ({"method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4","protocol": "Rotation"}, "26.98 52.21 8.92 26.41 51.10 8.93 24.18 43.55 11.45 29.66 49.80 14.05 24.74 40.77 33.86 31.44 44.26 19.58"),
        ({"method": "RCP","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4","protocol": "Rotation and LDP"}, "27.34 52.29 8.28 26.92 51.22 8.31 35.49 48.18 7.95 31.01 50.41 12.69 25.62 41.80 29.30 30.33 45.56 17.52"),
        ({"method": "BitDistiller","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16"}, "26.88 55.68 7.47 31.72 56.15 7.04 42.68 54.59 6.99 42.24 55.39 10.19 26.06 37.53 Inf 25.22 37.32 Inf"),
        ({"method": "BitDistiller","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16","protocol": "Rotation"}, "28.70 58.52 6.44 34.30 59.28 6.25 46.91 58.99 5.62 54.16 61.06 7.92 26.45 47.88 13.75 47.34 55.66 9.82"),
        ({"method": "RCP","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16","protocol": "Rotation and LDP"}, "29.46 59.39 6.39 37.33 59.74 6.23 50.84 60.52 5.49 55.33 61.53 7.80 27.77 48.18 13.68 47.31 55.87 9.74"),
        ({"method": "BitDistiller","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4"}, "27.04 56.05 7.54 30.19 55.51 7.15 40.58 54.57 9.02 40.70 56.35 10.46 25.48 38.75 Inf 25.91 37.27 Inf"),
        ({"method": "BitDistiller","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4","protocol": "Rotation"}, "28.80 58.48 6.45 33.46 58.53 6.36 47.86 58.78 6.06 51.74 59.69 8.04 26.11 47.14 14.58 46.08 55.08 10.05"),
        ({"method": "RCP","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4","protocol": "Rotation and LDP"}, "30.00 58.55 6.39 36.07 59.27 6.33 48.47 58.83 5.57 52.55 61.11 7.95 26.54 47.71 14.44 46.40 55.12 9.99"),
    ],
    notes="Inf means >100 for the reported WikiText2 perplexity.",
)

table(
    7, "Table 3",
    [
        {"model": "WizardCoder 7B","benchmark": "HumanEval"},
        {"model": "MetaMath 7B","benchmark": "GSM8K"},
    ],
    [
        ({"method": "BF16","format": "16-16-16","weight_bits": "16","activation_bits": "16","kv_bits": "16"}, "54.88 66.41"),
        ({"method": "BitDistiller","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16"}, "2.43 0.0"),
        ({"method": "BitDistiller","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16","protocol": "Rotation"}, "14.63 1.25"),
        ({"method": "RCP","format": "2-4-16","weight_bits": "2","activation_bits": "4","kv_bits": "16","protocol": "Rotation and LDP"}, "27.44 41.64"),
        ({"method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "3.50 5.39"),
        ({"method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4","protocol": "Rotation"}, "6.09 0.16"),
        ({"method": "RCP","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4","protocol": "Rotation and LDP"}, "23.20 40.16"),
        ({"method": "BitDistiller","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16"}, "0.0 0.0"),
        ({"method": "BitDistiller","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16","protocol": "Rotation"}, "39.02 0.0"),
        ({"method": "RCP","format": "3-4-16","weight_bits": "3","activation_bits": "4","kv_bits": "16","protocol": "Rotation and LDP"}, "40.85 54.69"),
        ({"method": "BitDistiller","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4"}, "0.0 0.0"),
        ({"method": "BitDistiller","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4","protocol": "Rotation"}, "41.46 0.0"),
        ({"method": "RCP","format": "3-4-4","weight_bits": "3","activation_bits": "4","kv_bits": "4","protocol": "Rotation and LDP"}, "43.29 52.73"),
    ],
    metric="pass@1",
    direction="higher",
)

table(
    8, "Table 4",
    [
        {"benchmark": "LongBench","metric": "Eight-task average","direction": "higher"},
    ],
    [
        ({"model": "LLaMA-2 7B Chat-4k","method": "BF16","format": "BF16"}, "32.53"),
        ({"model": "LLaMA-2 7B Chat-4k","method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "4.37"),
        ({"model": "LLaMA-2 7B Chat-4k","method": "RCP","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "19.32"),
        ({"model": "LLaMA-2 7B Instruct-32k","method": "BF16","format": "BF16"}, "27.13"),
        ({"model": "LLaMA-2 7B Instruct-32k","method": "BitDistiller","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "5.16"),
        ({"model": "LLaMA-2 7B Instruct-32k","method": "RCP","format": "2-4-4","weight_bits": "2","activation_bits": "4","kv_bits": "4"}, "12.29"),
    ],

)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 7), Table 4 (p. 8). The rotation-only BitDistiller rows are kept separately. LongBench covers a subset of eight tasks. Resource measurements and component ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
