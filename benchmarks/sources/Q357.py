# Q357 | QBB: Quantization with Binary Bases for LLMs

table(
    10, "Table 4",
    [
        {"model": "LLAMA 7B"},
        {"model": "LLAMA 13B"},
        {"model": "LLAMA 30B"},
        {"model": "LLAMA 70B"},
        {"model": "LLAMA-2 7B"},
        {"model": "LLAMA-2 13B"},
        {"model": "LLAMA-2 70B"},
    ],
    [
        ({"method": "FP16","format": "FP16"}, "5.68 5.09 4.10 3.53 5.12 4.57 3.12"),
        ({"method": "RTN","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "6.43 5.55 4.57 3.87 6.11 5.20 3.67"),
        ({"method": "GPTQ [16]","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "6.13 5.40 4.48 3.83 5.83 5.13 3.58"),
        ({"method": "AWQ [32]","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "6.08 5.34 4.39 3.76 6.15 5.12 -"),
        ({"method": "OmniQuant [48]","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "5.86 5.21 4.25 3.71 5.74 5.02 3.47"),
        ({"method": "QuIP# [54]","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "5.76 5.17 4.18 3.60 5.56 4.95 3.38"),
        ({"method": "RTN","format": "W4A16g128","weight_bits": "4","activation_bits": "16","group_size": "128"}, "5.96 5.25 4.23 3.67 5.72 4.98 3.46"),
        ({"method": "GPTQ [16]","format": "W4A16g128","weight_bits": "4","activation_bits": "16","group_size": "128"}, "5.85 5.20 4.23 3.65 5.61 4.98 3.42"),
        ({"method": "AWQ [32]","format": "W4A16g128","weight_bits": "4","activation_bits": "16","group_size": "128"}, "5.81 5.20 4.21 3.62 5.62 4.97 -"),
        ({"method": "OmniQuant [48]","format": "W4A16g128","weight_bits": "4","activation_bits": "16","group_size": "128"}, "5.77 5.17 4.19 3.62 5.58 4.95 3.40"),
        ({"method": "RTN","format": "W3A16","weight_bits": "3","activation_bits": "16"}, "25.73 11.39 14.95 10.68 539.48 10.68 7.52"),
        ({"method": "GPTQ [16]","format": "W3A16","weight_bits": "3","activation_bits": "16"}, "8.06 6.76 5.84 5.06 8.37 6.44 4.82"),
        ({"method": "AWQ [32]","format": "W3A16","weight_bits": "3","activation_bits": "16"}, "11.88 7.45 10.07 5.21 24.00 10.45 -"),
        ({"method": "OmniQuant [48]","format": "W3A16","weight_bits": "3","activation_bits": "16"}, "6.49 5.68 4.74 4.04 6.58 5.58 3.92"),
        ({"method": "QuIP# [54]","format": "W3A16","weight_bits": "3","activation_bits": "16"}, "5.98 5.31 4.36 3.78 5.79 5.10 3.56"),
        ({"method": "RTN","format": "W3A16g128","weight_bits": "3","activation_bits": "16","group_size": "128"}, "7.01 5.88 4.87 4.24 6.66 5.51 3.97"),
        ({"method": "GPTQ [16]","format": "W3A16g128","weight_bits": "3","activation_bits": "16","group_size": "128"}, "6.55 5.62 4.80 4.17 6.29 5.42 3.85"),
        ({"method": "AWQ [32]","format": "W3A16g128","weight_bits": "3","activation_bits": "16","group_size": "128"}, "6.46 5.51 4.63 3.99 6.24 5.32 -"),
        ({"method": "OmniQuant [48]","format": "W3A16g128","weight_bits": "3","activation_bits": "16","group_size": "128"}, "6.15 5.44 4.56 3.94 6.03 5.28 3.78"),
        ({"method": "QBB (Ours)","format": "W(4x1)A16g128","weight_bits": "(4x1)","activation_bits": "16","group_size": "128"}, "5.69 5.14 4.19 3.64 5.21 4.63 3.20"),
    ],
    metric="Perplexity",
    direction="lower",
    benchmark="WikiText2",
)

coverage("Extracted Table 4 (p. 10). The LLAMA 70B column follows the printed label. Phi-2 component studies remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
