# arXiv | 2601.14888

table(
    8, "Table 3",
    [
        {"benchmark": "AIME-120","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MATH-500","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GPQA-Diamond","metric": "Accuracy","direction": "higher"},
        {"benchmark": "LiveCodeBench","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Drop"},
    ],
    [
        ({"method": "BF16","model": "Qwen3-0.6B"}, "11.11 74.00 79.00 28.45 12.94 41.10 -"),
        ({"method": "RTN","weight_bits": "3","model": "Qwen3-0.6B","group_size": "128"}, "0.00 0.80 0.30 24.24 0.00 5.07 -36.03"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-0.6B","group_size": "128"}, "0.00 13.27 23.33 26.43 0.00 12.61 -28.49"),
        ({"method": "AWQ","weight_bits": "3","model": "Qwen3-0.6B","group_size": "128"}, "0.00 5.20 10.01 26.77 0.00 8.40 -32.70"),
        ({"method": "Reasoning-QAT","weight_bits": "3","model": "Qwen3-0.6B","group_size": "128"}, "3.89 57.80 67.02 27.78 1.87 31.67 -9.43"),
        ({"method": "GPTQ","weight_bits": "2","model": "Qwen3-0.6B","group_size": "128"}, "0.00 0.60 0.13 0.84 0.00 0.31 -40.79"),
        ({"method": "AWQ","weight_bits": "2","model": "Qwen3-0.6B","group_size": "128"}, "0.00 0.00 0.00 23.91 0.00 4.78 -36.32"),
        ({"method": "Reasoning-QAT","weight_bits": "2","model": "Qwen3-0.6B","group_size": "128"}, "0.56 20.20 30.33 25.25 0.00 15.27 -25.83"),
        ({"method": "BF16","model": "R1-Qwen-1.5B"}, "21.67 84.40 84.61 36.87 16.04 48.72 -"),
        ({"method": "RTN","weight_bits": "3","model": "R1-Qwen-1.5B","group_size": "128"}, "0.83 15.00 15.39 19.19 0.00 10.08 -38.64"),
        ({"method": "GPTQ","weight_bits": "3","model": "R1-Qwen-1.5B","group_size": "128"}, "10.00 71.60 75.66 23.74 9.33 38.07 -10.65"),
        ({"method": "AWQ","weight_bits": "3","model": "R1-Qwen-1.5B","group_size": "128"}, "3.33 48.80 65.81 37.88 4.85 32.13 -16.58"),
        ({"method": "Reasoning-QAT","weight_bits": "3","model": "R1-Qwen-1.5B","group_size": "128"}, "16.39 79.80 79.35 30.30 10.45 43.26 -5.46"),
        ({"method": "GPTQ","weight_bits": "2","model": "R1-Qwen-1.5B","group_size": "128"}, "0.00 3.67 2.86 21.89 0.00 5.68 -43.04"),
        ({"method": "AWQ","weight_bits": "2","model": "R1-Qwen-1.5B","group_size": "128"}, "0.00 0.00 0.00 25.08 0.00 5.02 -43.70"),
        ({"method": "Reasoning-QAT","weight_bits": "2","model": "R1-Qwen-1.5B","group_size": "128"}, "5.15 55.00 55.02 25.75 0.00 28.18 -20.54"),
        ({"method": "BF16","model": "Qwen3-4B"}, "58.89 95.33 94.49 56.06 48.38 70.63 -"),
        ({"method": "RTN","weight_bits": "3","model": "Qwen3-4B","group_size": "128"}, "0.00 1.40 0.99 10.60 0.00 2.60 -68.03"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-4B","group_size": "128"}, "34.17 90.07 91.74 38.05 20.77 54.96 -15.67"),
        ({"method": "AWQ","weight_bits": "3","model": "Qwen3-4B","group_size": "128"}, "25.00 87.00 90.07 37.88 19.03 51.80 -18.83"),
        ({"method": "Reasoning-QAT","weight_bits": "3","model": "Qwen3-4B","group_size": "128"}, "41.11 93.47 93.48 45.79 38.06 62.38 -8.25"),
        ({"method": "GPTQ","weight_bits": "2","model": "Qwen3-4B","group_size": "128"}, "0.00 4.80 5.28 20.70 0.00 6.16 -64.47"),
        ({"method": "AWQ","weight_bits": "2","model": "Qwen3-4B","group_size": "128"}, "0.00 0.00 0.00 25.59 0.00 5.12 -65.61"),
        ({"method": "Reasoning-QAT","weight_bits": "2","model": "Qwen3-4B","group_size": "128"}, "22.78 78.27 82.96 25.42 0.00 41.89 -28.74"),
    ],

)

table(
    8, "Table 4",
    [
        {"benchmark": "AIME-120","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MATH-500","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Standard SFT-QAT","weight_bits": "3","group_size": "128"}, "10.00 73.60 75.54 53.05"),
        ({"method": "EfficientQAT (Chen et al., 2024)","weight_bits": "3","group_size": "128"}, "10.83 74.20 76.26 53.76"),
        ({"method": "BitDistiller (Du et al., 2024)","weight_bits": "3","group_size": "128"}, "14.72 78.00 78.46 57.06"),
        ({"method": "Reasoning-QAT","weight_bits": "3","group_size": "128"}, "16.39 79.80 79.35 58.51"),
    ],
    model="R1-Qwen-1.5B",
    training="OpenR1-Math",
)

table(
    8, "Table 5",
    [
        {"benchmark": "AIME-120","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MATH-500","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "BF16"}, "21.67 84.40 84.61 63.56"),
        ({"method": "RTN","weight_bits": "3","group_size": "128"}, "0.83 15.00 15.39 10.41"),
        ({"method": "GPTQ (PTQ init)","weight_bits": "3","group_size": "128"}, "10.00 71.60 75.66 52.42"),
        ({"method": "GPTQ + SFT","weight_bits": "3","group_size": "128"}, "14.17 75.53 76.12 55.27"),
        ({"method": "GPTQ + KD","weight_bits": "3","group_size": "128"}, "13.89 78.20 77.26 56.45"),
        ({"method": "GPTQ + KD + GRPO","weight_bits": "3","group_size": "128"}, "16.39 79.80 79.35 58.51"),
    ],
    model="R1-Qwen-1.5B",
)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 8), Table 5 (p. 8). Table 3 retains signed drops and the five-task mean. Tables 4–5 use a three-task average. Earlier objective studies and expanded appendix results are excluded. Other tables, figures and appendix results remain outside this extraction.")
