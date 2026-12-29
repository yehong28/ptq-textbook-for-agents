# arXiv | 2411.04965

table(
    5, "Table 1",
    [
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "Validation"},
        {"benchmark": "ARCc","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARCe","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WGe","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "LLaMA LLM","model": "LLaMA LLM 700M","format": "FP16"}, "11.44 27.13 43.27 44.70 68.12 53.99 47.44"),
        ({"method": "BitNet b1.58","model": "BitNet b1.58 700M","weight_bits": "1.58"}, "12.32 25.00 42.68 42.08 66.97 54.14 46.17"),
        ({"method": "BitNet a4.8 (FP4)","model": "BitNet a4.8 (FP4) 700M","weight_bits": "1.58"}, "12.40 25.17 42.68 42.36 66.27 52.96 45.89"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 700M","weight_bits": "1.58"}, "12.40 25.17 41.58 42.44 66.38 53.04 45.72"),
        ({"method": "LLaMA LLM","model": "LLaMA LLM 1.3B","format": "FP16"}, "10.82 27.90 45.16 47.65 69.91 53.35 48.79"),
        ({"method": "BitNet b1.58","model": "BitNet b1.58 1.3B","weight_bits": "1.58"}, "11.27 27.65 45.33 46.86 68.39 54.06 48.46"),
        ({"method": "BitNet a4.8 (FP4)","model": "BitNet a4.8 (FP4) 1.3B","weight_bits": "1.58"}, "11.38 28.50 44.36 47.03 68.61 54.06 48.51"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 1.3B","weight_bits": "1.58"}, "11.35 28.50 44.15 46.98 68.34 54.14 48.42"),
        ({"method": "LLaMA LLM","model": "LLaMA LLM 3B","format": "FP16"}, "9.61 29.95 48.11 55.25 71.76 57.46 52.51"),
        ({"method": "BitNet b1.58","model": "BitNet b1.58 3B","weight_bits": "1.58"}, "9.97 29.27 49.41 54.42 70.89 57.54 52.30"),
        ({"method": "BitNet a4.8 (FP4)","model": "BitNet a4.8 (FP4) 3B","weight_bits": "1.58"}, "9.99 29.10 49.24 54.60 71.38 56.12 52.08"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 3B","weight_bits": "1.58"}, "9.97 28.33 49.58 54.62 71.16 54.38 51.61"),
        ({"method": "LLaMA LLM","model": "LLaMA LLM 7B","format": "FP16"}, "9.20 33.36 51.22 58.33 73.34 58.41 54.93"),
        ({"method": "BitNet b1.58","model": "BitNet b1.58 7B","weight_bits": "1.58"}, "9.24 32.00 50.88 59.79 72.96 59.83 55.09"),
        ({"method": "BitNet a4.8 (FP4)","model": "BitNet a4.8 (FP4) 7B","weight_bits": "1.58"}, "9.42 31.57 51.22 58.20 72.47 59.59 54.61"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 7B","weight_bits": "1.58"}, "9.37 31.66 50.88 58.78 73.01 59.35 54.74"),
    ],
    training="100B RedPajama tokens",
    evaluator="lm-evaluation-harness (accuracy)",
)

table(
    6, "Table 3",
    [
        {"benchmark": "ARCc","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARCe","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WGe","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "BitNet a4.8","model": "BitNet a4.8 3B"}, "28.33 49.58 54.62 71.16 54.38 51.61"),
        ({"method": "w/ 4-bit KV","kv_bits": "4","model": "BitNet a4.8 3B"}, "28.24 48.86 54.41 71.87 55.49 51.77"),
        ({"method": "w/ 4-bit QKV","kv_bits": "4","model": "BitNet a4.8 3B"}, "27.30 48.91 54.32 71.98 56.75 51.85"),
        ({"method": "w/ 4-bit Q, 3-bit KV","kv_bits": "3","model": "BitNet a4.8 3B"}, "28.84 48.91 53.87 70.95 56.35 51.78"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 7B"}, "31.66 50.88 58.78 73.01 59.35 54.74"),
        ({"method": "w/ 4-bit KV","kv_bits": "4","model": "BitNet a4.8 7B"}, "31.40 50.93 58.68 73.12 60.85 55.00"),
        ({"method": "w/ 4-bit QKV","kv_bits": "4","model": "BitNet a4.8 7B"}, "30.63 51.30 58.45 72.52 59.83 54.55"),
        ({"method": "w/ 4-bit Q, 3-bit KV","kv_bits": "3","model": "BitNet a4.8 7B"}, "31.14 50.93 58.07 72.96 59.04 54.43"),
    ],
    training="100B RedPajama tokens",
    evaluator="lm-evaluation-harness (accuracy)",
)

table(
    8, "Table 5",
    [
        {"benchmark": "HS"},
        {"benchmark": "PQ"},
        {"benchmark": "WGe"},
        {"benchmark": "OBQA"},
        {"benchmark": "Lambada"},
        {"benchmark": "MMLU"},
        {"benchmark": "ARCc"},
        {"benchmark": "ARCe"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "BitNet b1.58","model": "BitNet b1.58 2B"}, "68.66 77.09 62.58 41.40 63.36 50.29 47.61 70.74 60.22"),
        ({"method": "BitNet a4.8","model": "BitNet a4.8 2B"}, "68.21 76.55 64.40 40.60 63.75 50.30 46.59 70.00 60.05"),
    ],
    metric="Accuracy",
    direction="higher",
    training="2T tokens",
)

coverage("Extracted Table 1 (p. 5), Table 3 (p. 6), Table 5 (p. 8). The caption gives 1.06% as the standard variance of error for Table 1 averages. The activated-parameter breakdown and TopK ablation are outside these panels. Other tables, figures and appendix results remain outside this extraction.")
