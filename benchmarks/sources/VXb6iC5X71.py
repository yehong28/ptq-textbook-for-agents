# ICLR | VXb6iC5X71

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "OBQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "SIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
    ],
    [
        ({"method": "bf16","format": "bf16","model": "Llama-3.2-3B"}, "7.80 46.20 71.70 73.10 73.70 43.40 77.40 47.20 69.10 62.73"),
        ({"method": "QuaRot (NeurIPS ’24)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "10.10 38.60 59.00 65.90 66.50 35.80 74.40 43.10 65.20 56.06"),
        ({"method": "SpinQuant (ICLR ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "9.20 38.90 64.80 68.00 69.10 39.40 74.90 45.10 62.90 57.89"),
        ({"method": "KurTail (EMNLP-F ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "9.00 42.20 66.70 69.80 68.80 39.80 75.60 44.80 64.60 59.04"),
        ({"method": "ResQ (ICML ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "8.80 43.10 65.60 68.80 70.50 38.40 75.10 45.60 64.80 58.99"),
        ({"method": "OffQ (arXiv ’26)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "8.78 44.80 70.41 71.62 71.49 39.60 75.52 45.65 67.32 60.80"),
        ({"method": "Hadamard","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "9.04 43.00 67.63 66.97 71.18 40.00 74.27 45.60 65.67 59.29"),
        ({"method": "PrismQuant (k = 8)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "8.60 43.43 69.91 74.07 71.59 40.20 74.97 45.50 66.77 60.80"),
        ({"method": "PrismQuant (k = max)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.2-3B"}, "8.58 43.69 70.24 74.16 71.60 41.00 75.08 45.91 68.19 61.23"),
        ({"method": "bf16","format": "bf16","model": "Llama-3.1-8B"}, "6.23 53.50 81.19 82.08 78.90 44.80 81.23 47.19 73.56 67.81"),
        ({"method": "QuaRot (NeurIPS ’24)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "7.82 46.08 72.31 77.34 74.46 42.40 76.82 44.37 68.51 62.79"),
        ({"method": "SpinQuant (ICLR ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "7.51 47.87 76.05 76.76 74.63 43.20 79.27 45.70 67.17 63.83"),
        ({"method": "OSTQuant (ICLR ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "7.40 47.44 75.34 78.84 75.48 41.80 78.24 47.13 68.51 64.10"),
        ({"method": "BASE-Q (arXiv ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "7.17 49.15 77.19 78.56 76.41 42.40 79.16 45.85 69.22 64.74"),
        ({"method": "Hadamard","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "7.21 50.34 78.24 80.03 76.13 42.60 79.33 46.72 69.53 65.37"),
        ({"method": "PrismQuant (k = 8)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "6.99 48.89 79.00 80.12 76.95 44.20 78.13 47.24 68.35 65.36"),
        ({"method": "PrismQuant (k = max)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-8B"}, "6.92 50.77 77.86 80.55 76.72 43.00 78.84 45.50 70.24 65.43"),
        ({"method": "bf16","format": "bf16","model": "Llama-3.1-70B"}, "2.81 61.09 81.69 87.16 85.66 47.80 84.22 51.79 82.00 72.68"),
        ({"method": "QuaRot (NeurIPS ’24)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "5.31 57.51 80.35 83.27 81.45 44.80 81.66 45.60 75.77 68.80"),
        ({"method": "SpinQuant (ICLR ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "4.74 59.13 82.28 84.37 82.24 46.00 82.21 47.24 76.40 69.98"),
        ({"method": "BASE-Q (arXiv ’25)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "4.17 60.49 84.13 83.12 83.10 47.40 83.24 47.85 77.43 70.85"),
        ({"method": "Hadamard","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "4.22 60.90 83.30 85.00 83.80 47.20 83.20 48.60 78.90 71.36"),
        ({"method": "PrismQuant (k = 8)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "3.85 61.86 83.59 86.73 84.64 47.60 83.79 51.02 80.43 72.46"),
        ({"method": "PrismQuant (k = max)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Llama-3.1-70B"}, "3.89 61.52 83.63 86.42 84.59 46.60 83.57 49.08 80.35 71.97"),
    ],

)

table(
    9, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "OBQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "SIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
    ],
    [
        ({"method": "bf16","format": "bf16","model": "Qwen3-30B-A3B-Base"}, "6.11 10.70 57.68 79.55 81.41 81.40 44.00 80.96 52.15 72.53 68.71"),
        ({"method": "Hadamard","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-30B-A3B-Base"}, "6.68 11.47 55.38 79.04 81.41 79.24 44.80 79.33 50.26 70.32 67.47"),
        ({"method": "PrismQuant (k = 8)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-30B-A3B-Base"}, "6.45 11.19 57.25 79.29 81.90 80.08 45.40 80.30 51.28 72.61 68.52"),
        ({"method": "PrismQuant (k = max)","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-30B-A3B-Base"}, "6.42 11.18 55.63 79.84 83.55 79.60 44.40 79.60 51.94 71.27 68.23"),
    ],
    protocol="Three seeds, router in bf16",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 9). Table 1 combines published baselines with in-pipeline Hadamard, PrismQuant and the 70B reference. Alignment-rank ablation is omitted. Other tables, figures and appendix results remain outside this extraction.")
