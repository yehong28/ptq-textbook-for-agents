# ICLR | c3FJN8d9Wz

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "0-shot","metric": "Accuracy","direction": "higher","shots": "0","notes": "PIQA, ARC-Easy/Challenge, HellaSwag, WinoGrande, BoolQ and OpenBookQA.","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "0-shot","metric": "Accuracy","direction": "higher","shots": "0","notes": "PIQA, ARC-Easy/Challenge, HellaSwag, WinoGrande, BoolQ and OpenBookQA.","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-30B-A3B"},
        {"benchmark": "0-shot","metric": "Accuracy","direction": "higher","shots": "0","notes": "PIQA, ARC-Easy/Challenge, HellaSwag, WinoGrande, BoolQ and OpenBookQA.","model": "Qwen3-30B-A3B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Qwen3-30B-A3B"},
    ],
    [
        ({"method": "baseline","format": "BF16"}, "3.84 74.56 68.01 7.22 66.08 60.82 8.70 71.01 77.80"),
        ({"method": "GPTQ","format": "E3"}, "4.29 72.83 66.33 7.84 64.05 57.91 9.13 69.30 75.66"),
        ({"method": "BCQ","format": "E3"}, "4.33 72.86 66.24 7.94 64.87 57.61 9.46 70.26 76.47"),
        ({"method": "MoEQ","format": "E3"}, "4.52 73.44 66.59 8.06 64.39 58.13 - - -"),
        ({"method": "PMQ","format": "E3"}, "4.57 71.90 64.33 7.96 63.87 55.58 9.26 69.91 73.75"),
        ({"method": "GEMQ","format": "E3"}, "4.20 72.52 66.04 7.38 65.22 57.64 7.42 69.06 73.49"),
        ({"method": "BMoEQ","format": "E3"}, "4.26 74.04 66.51 7.70 64.98 58.32 9.31 70.44 76.63"),
        ({"method": "BMoEQ ∗","format": "E3"}, "4.31 73.63 65.98 7.71 65.14 58.28 9.40 70.23 76.49"),
        ({"method": "GPTQ","format": "E2"}, "6.78 59.14 33.64 15.79 47.66 30.11 12.42 53.88 26.46"),
        ({"method": "BCQ","format": "E2"}, "6.12 41.98 39.19 14.17 55.37 45.47 12.47 67.93 71.51"),
        ({"method": "MoEQ","format": "E2"}, "9.84 68.74 58.40 15.74 57.71 47.27 - - -"),
        ({"method": "PMQ","format": "E2"}, "5.73 65.50 45.13 10.36 57.89 40.13 13.78 65.31 63.71"),
        ({"method": "GEMQ","format": "E2"}, "5.76 63.61 51.82 8.67 62.08 44.89 8.05 65.55 61.69"),
        ({"method": "BMoEQ","format": "E2"}, "5.24 71.15 59.22 9.55 62.20 53.05 11.46 67.96 72.55"),
        ({"method": "BMoEQ ∗","format": "E2"}, "5.53 70.19 55.13 9.68 62.05 51.72 11.88 67.19 72.24"),
    ],
    notes="BMoEQ ∗ includes RMP.",
)

table(
    8, "Table 2",
    [
        {"benchmark": "GSM8K","metric": "strict-match","direction": "higher","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "HumanEval","metric": "pass@1","direction": "higher","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "MBPP","metric": "pass@1","direction": "higher","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "GSM8K","metric": "strict-match","direction": "higher","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "HumanEval","metric": "pass@1","direction": "higher","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "MBPP","metric": "pass@1","direction": "higher","model": "Qwen1.5-MoE-A2.7B"},
        {"benchmark": "GSM8K","metric": "strict-match","direction": "higher","model": "Qwen3-30B-A3B"},
        {"benchmark": "HumanEval","metric": "pass@1","direction": "higher","model": "Qwen3-30B-A3B"},
        {"benchmark": "MBPP","metric": "pass@1","direction": "higher","model": "Qwen3-30B-A3B"},
    ],
    [
        ({"method": "baseline","format": "BF16"}, "59.59 35.37 48.40 16.76 33.54 39.20 89.46 31.71 71.20"),
        ({"method": "GPTQ","format": "E3"}, "53.45 37.20 40.20 22.14 24.39 28.00 88.40 33.54 51.20"),
        ({"method": "BCQ","format": "E3"}, "51.33 29.27 38.60 17.89 27.44 30.00 89.23 51.83 70.00"),
        ({"method": "MoEQ","format": "E3"}, "54.97 34.76 42.80 27.45 32.32 33.60 - - -"),
        ({"method": "PMQ","format": "E3"}, "49.13 21.95 36.40 45.64 15.85 23.00 83.02 0.00 5.60"),
        ({"method": "GEMQ","format": "E3"}, "49.89 34.15 35.00 23.96 26.22 28.60 82.87 0.61 6.60"),
        ({"method": "BMoEQ","format": "E3"}, "55.12 28.66 40.20 20.32 27.44 35.20 88.70 47.56 71.60"),
        ({"method": "BMoEQ ∗","format": "E3"}, "51.71 28.66 43.00 20.77 26.22 34.60 88.55 48.78 69.40"),
        ({"method": "GPTQ","format": "E2"}, "11.83 0.00 5.80 0.15 0.00 0.00 19.18 0.00 0.00"),
        ({"method": "BCQ","format": "E2"}, "7.58 5.49 5.00 1.21 2.44 0.60 82.79 32.93 61.60"),
        ({"method": "MoEQ","format": "E2"}, "28.58 21.34 0.20 21.15 16.46 18.40 - - -"),
        ({"method": "PMQ","format": "E2"}, "20.24 1.22 0.00 10.39 1.83 0.00 74.30 0.00 2.00"),
        ({"method": "GEMQ","format": "E2"}, "8.72 3.05 3.20 18.42 7.32 9.00 57.54 0.00 0.20"),
        ({"method": "BMoEQ","format": "E2"}, "37.15 23.17 23.40 20.55 17.07 20.20 84.46 31.10 66.40"),
        ({"method": "BMoEQ ∗","format": "E2"}, "31.92 18.90 21.80 14.40 13.41 21.80 83.47 30.49 65.00"),
    ],
    notes="BMoEQ ∗ includes RMP.",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Both E3 and E2 quality panels. Mixtral-only effective storage, active bits and kernel speedup are omitted. Other tables, figures and appendix results remain outside this extraction.")
