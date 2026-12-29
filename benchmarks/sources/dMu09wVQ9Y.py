# ICLR | dMu09wVQ9Y

table(
    6, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation"},
        {"benchmark": "ARC-Challenge","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "ARC-Easy","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
    ],
    [
        ({"model": "Qwen3-30B-A3B","method": "BF16","effective_bits": "16"}, "8.70 14.06 56.66 78.96 77.74 80.63 71.11 59.06 77.93 71.73"),
        ({"method": "Uniform GPTQ","effective_bits": "3","model": "Qwen3-30B-A3B"}, "9.05 14.85 54.86 78.41 76.25 79.22 69.06 54.34 75.83 69.71"),
        ({"method": "Uniform GPTQ","effective_bits": "2.5","model": "Qwen3-30B-A3B"}, "10.14 16.88 52.65 75.72 71.86 78.40 70.32 46.73 75.36 67.29"),
        ({"method": "GEMQ","effective_bits": "2.5","model": "Qwen3-30B-A3B"}, "9.39 15.19 49.49 74.16 75 78.35 68.59 43.18 71.04 65.69"),
        ({"method": "KBVQ-MoE","effective_bits": "3","model": "Qwen3-30B-A3B"}, "9.26 - 53.24 77.27 75.53 78.89 70.01 - - -"),
        ({"method": "D2MoE","effective_bits": "2.5","model": "Qwen3-30B-A3B"}, "9.33 15.56 53.50 76.56 74.74 78.62 68.43 53.10 74.43 68.48"),
        ({"method": "BitLift-A","effective_bits": "2.5","model": "Qwen3-30B-A3B"}, "9.01 14.82 54.86 78.79 75.97 79.60 68.98 54.27 76 69.78"),
        ({"method": "BitLift-A","effective_bits": "2.375","model": "Qwen3-30B-A3B"}, "9.09 14.99 53.6 78.79 76 79.71 68.27 54.20 75.58 69.46"),
        ({"model": "OLMoE-1B-7B-0125","method": "BF16","effective_bits": "16"}, "6.65 12.14 49.32 76.39 78.18 79.71 69.53 28.44 53.57 62.16"),
        ({"method": "Uniform GPTQ","effective_bits": "3","model": "OLMoE-1B-7B-0125"}, "7.35 12.95 46.08 73.36 76.28 79.38 66.61 27.24 51.23 60.03"),
        ({"method": "Uniform GPTQ","effective_bits": "2.5","model": "OLMoE-1B-7B-0125"}, "8.82 14.94 42.83 71.42 72.17 76.17 65.11 24.86 43.32 56.55"),
        ({"method": "D2MoE","effective_bits": "2.5","model": "OLMoE-1B-7B-0125"}, "7.78 13.57 44.71 72.60 74.92 78.35 66.77 26.33 48.30 58.85"),
        ({"method": "BitLift-A","effective_bits": "2.5","model": "OLMoE-1B-7B-0125"}, "7.49 13.08 47.61 73.78 75.75 78.84 66.61 28.24 50.07 60.13"),
        ({"method": "BitLift-A","effective_bits": "2.375","model": "OLMoE-1B-7B-0125"}, "7.65 13.23 46.25 73.82 75.71 78.78 66.69 29.01 50.39 60.09"),
        ({"model": "DeepSeek-V2-Lite","method": "BF16","effective_bits": "16"}, "6.31 9.32 48.89 76.22 77.96 80.30 71.51 39.66 55.01 64.22"),
        ({"method": "Uniform GPTQ","effective_bits": "3","model": "DeepSeek-V2-Lite"}, "6.56 9.93 47.01 73.11 76.13 79.27 70.17 37.32 51.75 62.11"),
        ({"method": "Uniform GPTQ","effective_bits": "2.5","model": "DeepSeek-V2-Lite"}, "7.04 11.02 44.45 72.22 73.21 78.24 69.77 34.61 50.49 60.43"),
        ({"method": "GEMQ","effective_bits": "2.5","model": "DeepSeek-V2-Lite"}, "6.65 10.51 46.93 74.41 73.39 77.91 69.46 35.61 47.37 60.73"),
        ({"method": "D2MoE","effective_bits": "2.5","model": "DeepSeek-V2-Lite"}, "6.65 10.12 45.65 73.23 74.79 78.56 70.64 36.92 51.33 61.59"),
        ({"method": "BitLift-A","effective_bits": "2.5","model": "DeepSeek-V2-Lite"}, "6.55 9.80 47.53 74.20 76.49 79.43 70.09 38.09 51.82 62.52"),
        ({"method": "BitLift-A","effective_bits": "2.33","model": "DeepSeek-V2-Lite"}, "6.59 9.86 46.76 73.27 76.38 79.38 69.53 38.19 51.13 62.09"),
    ],
    protocol="Native router ordering without cache-resident refinement",
)

coverage("Extracted Table 1 (p. 6). BitLift-A reports nominal average routing-slot precision. D2MoE uses the paper’s precision policy. Matched routing and traffic diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
