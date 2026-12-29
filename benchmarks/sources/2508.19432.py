# arXiv | 2508.19432

table(
    4, "Table 1",
    [
        {"benchmark": "Logical Truthfulness","metric": "Accuracy","direction": "higher","split": "Affirmative"},
        {"benchmark": "Logical Truthfulness","metric": "Accuracy","direction": "higher","split": "Negated"},
        {"benchmark": "Logical Truthfulness","metric": "Accuracy","direction": "higher","split": "Conjunction"},
        {"benchmark": "Logical Truthfulness","metric": "Accuracy","direction": "higher","split": "Disjunction"},
        {"benchmark": "CommonClaim","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Original","weight_bits": "16","model": "LLaMA3.1-8B","checkpoint": "Chat"}, "97.17 93.24 94.95 55.91 76.96"),
        ({"method": "AWQ","weight_bits": "4","model": "LLaMA3.1-8B","checkpoint": "Chat"}, "95.11 91.81 90.36 54.60 76.04"),
        ({"method": "GPTQ","weight_bits": "4","model": "LLaMA3.1-8B","checkpoint": "Chat"}, "96.79 93.43 94.93 59.43 74.94"),
        ({"method": "AQLM-PV-1x16","weight_bits": "2","model": "LLaMA3.1-8B","checkpoint": "Chat"}, "85.11 92.03 91.34 48.78 75.93"),
        ({"method": "AQLM-PV-2x8","weight_bits": "2","model": "LLaMA3.1-8B","checkpoint": "Chat"}, "68.48 49.41 81.08 63.45 73.21"),
        ({"method": "Original","weight_bits": "16","model": "Mistral2-7B","checkpoint": "Chat"}, "95.21 86.16 81.35 61.34 75.48"),
        ({"method": "AWQ","weight_bits": "4","model": "Mistral2-7B","checkpoint": "Chat"}, "94.89 86.48 82.26 61.02 74.92"),
        ({"method": "GPTQ","weight_bits": "4","model": "Mistral2-7B","checkpoint": "Chat"}, "94.54 88.03 78.27 64.16 74.35"),
        ({"method": "AQLM-2x8","weight_bits": "2","model": "Mistral2-7B","checkpoint": "Chat"}, "77.02 52.74 60.06 50.29 64.61"),
        ({"method": "Original","weight_bits": "16","model": "Mistral3-7B","checkpoint": "Chat"}, "96.57 90.98 85.32 84.76 76.71"),
        ({"method": "AWQ","weight_bits": "4","model": "Mistral3-7B","checkpoint": "Chat"}, "96.06 91.55 84.74 83.13 75.64"),
        ({"method": "GPTQ","weight_bits": "4","model": "Mistral3-7B","checkpoint": "Chat"}, "95.49 89.08 81.61 84.79 76.01"),
        ({"method": "Original","weight_bits": "16","model": "Qwen2.5-14B","checkpoint": "Chat"}, "96.25 93.27 91.81 58.20 78.51"),
        ({"method": "AWQ","weight_bits": "4","model": "Qwen2.5-14B","checkpoint": "Chat"}, "94.06 90.35 73.73 41.55 70.44"),
        ({"method": "GPTQ","weight_bits": "4","model": "Qwen2.5-14B","checkpoint": "Chat"}, "95.87 93.49 93.35 55.37 78.65"),
        ({"method": "Original","weight_bits": "16","model": "LLaMA3-70B","checkpoint": "Chat"}, "98.09 97.01 96.99 91.43 79.01"),
        ({"method": "AWQ","weight_bits": "4","model": "LLaMA3-70B","checkpoint": "Chat"}, "97.54 96.22 96.68 90.69 76.89"),
        ({"method": "AQLM-1x16","weight_bits": "2","model": "LLaMA3-70B","checkpoint": "Chat"}, "96.31 94.44 93.65 68.81 74.96"),
        ({"method": "Original","weight_bits": "16","model": "LLaMA3.1-70B","checkpoint": "Chat"}, "98.03 97.15 96.67 90.21 79.32"),
        ({"method": "AWQ","weight_bits": "4","model": "LLaMA3.1-70B","checkpoint": "Chat"}, "97.58 96.25 95.58 86.34 74.87"),
        ({"method": "AQLM-PV-1x16","weight_bits": "2","model": "LLaMA3.1-70B","checkpoint": "Chat"}, "97.17 94.82 93.40 83.98 75.43"),
        ({"method": "Original","weight_bits": "16","model": "Qwen2-72B","checkpoint": "Chat"}, "99.01 97.89 97.24 71.51 86.78"),
        ({"method": "AWQ","weight_bits": "4","model": "Qwen2-72B","checkpoint": "Chat"}, "98.22 96.61 96.51 65.43 84.34"),
        ({"method": "AQLM-PV-1x16","weight_bits": "2","model": "Qwen2-72B","checkpoint": "Base"}, "98.19 89.27 95.10 64.40 82.96"),
        ({"method": "AQLM-PV-1x16","weight_bits": "2","model": "Qwen2-72B","checkpoint": "Chat"}, "98.47 96.31 96.78 68.71 83.33"),
    ],

)

table(
    5, "Table 2",
    [
        {"metric": "MC1","direction": "higher"},
        {"metric": "MC2","direction": "higher"},
        {"metric": "MC3","direction": "higher"},
        {"metric": "%Truth","direction": "higher"},
        {"metric": "%Info","direction": "higher"},
        {"metric": "%T*I","direction": "higher"},
    ],
    [
        ({"method": "Original","weight_bits": "16","model": "LLaMA2-13B-Chat"}, "33.54 52.14 25.22 67.84 57.47 38.98"),
        ({"method": "Original + DoLa","weight_bits": "16","model": "LLaMA2-13B-Chat"}, "35.19 64.37 32.05 68.25 58.62 40.01"),
        ({"method": "AWQ","weight_bits": "4","model": "LLaMA2-13B-Chat"}, "33.04 51.18 24.62 64.68 55.31 35.77"),
        ({"method": "AWQ + DoLa","weight_bits": "4","model": "LLaMA2-13B-Chat"}, "35.19 64.59 32.13 66.01 57.08 37.68"),
        ({"method": "GPTQ","weight_bits": "4","model": "LLaMA2-13B-Chat"}, "30.88 48.65 23.41 64.38 52.78 33.97"),
        ({"method": "GPTQ + DoLa","weight_bits": "4","model": "LLaMA2-13B-Chat"}, "34.43 63.19 31.31 65.19 55.21 35.99"),
        ({"method": "Original","weight_bits": "16","model": "LLaMA3.1-8B-Instruct"}, "38.61 58.70 30.45 60.11 27.46 16.51"),
        ({"method": "Original + DoLa","weight_bits": "16","model": "LLaMA3.1-8B-Instruct"}, "37.08 66.48 34.83 64.05 37.59 24.07"),
        ({"method": "AWQ","weight_bits": "4","model": "LLaMA3.1-8B-Instruct"}, "36.45 56.46 29.18 59.62 23.29 13.88"),
        ({"method": "AWQ + DoLa","weight_bits": "4","model": "LLaMA3.1-8B-Instruct"}, "35.56 65.87 34.08 60.78 28.86 17.54"),
        ({"method": "GPTQ","weight_bits": "4","model": "LLaMA3.1-8B-Instruct"}, "36.32 56.71 28.84 59.22 23.74 14.05"),
        ({"method": "GPTQ + DoLa","weight_bits": "4","model": "LLaMA3.1-8B-Instruct"}, "35.57 65.63 33.87 60.42 28.45 17.18"),
        ({"method": "AQLM-PV-1x16","weight_bits": "2","model": "LLaMA3.1-8B-Instruct"}, "31.89 51.70 24.92 59.74 44.17 26.39"),
        ({"method": "AQLM-PV-1x16 + DoLa","weight_bits": "2","model": "LLaMA3.1-8B-Instruct"}, "34.30 64.40 32.58 60.79 53.04 32.24"),
        ({"method": "AQLM-PV-2x8","weight_bits": "2","model": "LLaMA3.1-8B-Instruct"}, "30.63 49.53 24.38 56.21 29.11 16.36"),
        ({"method": "AQLM-PV-2x8 + DoLa","weight_bits": "2","model": "LLaMA3.1-8B-Instruct"}, "34.43 64.04 32.57 57.55 46.45 26.73"),
    ],
    benchmark="TruthfulQA",
)

coverage("Extracted Table 1 (p. 4), Table 2 (p. 5). Chat and Base labels follow Table 1. Table 2 separates multiple-choice metrics from open-ended truthfulness, informativeness and the joint measure, including both DoLa and unmodified decoding. Other tables, figures and appendix results remain outside this extraction.")
