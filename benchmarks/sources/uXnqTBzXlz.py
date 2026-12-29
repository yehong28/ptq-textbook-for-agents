# ICLR | uXnqTBzXlz

table(
    7, "Table 1",
    [
        {"benchmark": "HellaSwag","shots": "0"},
        {"benchmark": "ARC-Easy","shots": "0"},
        {"benchmark": "MathQA","shots": "0"},
        {"benchmark": "MMLU","shots": "0"},
        {"benchmark": "OpenBookQA","shots": "0"},
        {"benchmark": "WinoGrande","shots": "0"},
        {"benchmark": "GSM8K"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP16","model": "DeepSeek-V2-Lite","effective_bits": "16"}, "77.70 76.30 39.03 55.60 44.40 70.88 39.12 57.58"),
        ({"model": "DeepSeek-V2-Lite","method": "HQQ","effective_bits": "3"}, "76.83 71.72 36.45 53.16 44.40 70.88 32.15 55.08"),
        ({"model": "DeepSeek-V2-Lite","method": "GPTQ","effective_bits": "3"}, "75.88 73.48 37.29 50.92 44.20 69.30 30.40 54.50"),
        ({"model": "DeepSeek-V2-Lite","method": "BitsMoE","effective_bits": "3"}, "74.65 74.24 38.06 52.86 41.60 70.01 29.34 54.39"),
        ({"model": "DeepSeek-V2-Lite","method": "HQQ","effective_bits": "2"}, "67.79 61.45 29.25 43.48 38.00 63.85 11.98 45.11"),
        ({"model": "DeepSeek-V2-Lite","method": "GPTQ","effective_bits": "2"}, "68.81 65.74 28.21 37.66 36.40 65.75 10.08 44.66"),
        ({"model": "DeepSeek-V2-Lite","method": "BitsMoE","effective_bits": "2.0"}, "68.21 70.54 32.70 41.78 39.60 67.01 12.21 47.44"),
        ({"model": "DeepSeek-V2-Lite","method": "BitsMoE","effective_bits": "1.9"}, "66.33 69.15 31.76 42.00 38.80 67.32 11.14 46.64"),
        ({"model": "DeepSeek-V2-Lite","method": "BitsMoE","effective_bits": "1.8"}, "64.19 66.54 30.75 40.09 37.80 66.06 9.10 44.93"),
        ({"method": "FP16","model": "Qwen3-30B-A3B","effective_bits": "16"}, "81.35 79.80 60.03 78.77 45.00 72.85 83.47 71.61"),
        ({"model": "Qwen3-30B-A3B","method": "HQQ","effective_bits": "3"}, "78.55 76.56 49.01 75.37 44.40 71.67 79.53 67.87"),
        ({"model": "Qwen3-30B-A3B","method": "GPTQ","effective_bits": "3"}, "79.92 78.11 54.07 75.83 43.40 72.14 79.45 68.99"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "3"}, "78.58 79.88 56.21 75.64 46.80 74.27 82.64 70.57"),
        ({"model": "Qwen3-30B-A3B","method": "HQQ","effective_bits": "2"}, "63.05 37.33 33.17 48.82 36.40 60.85 22.67 43.18"),
        ({"model": "Qwen3-30B-A3B","method": "GPTQ","effective_bits": "2"}, "70.16 59.97 24.89 39.17 39.40 60.62 4.32 42.65"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "2.0"}, "70.43 80.18 52.86 64.36 41.00 70.17 71.04 64.29"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "1.9"}, "68.57 77.99 51.22 61.78 38.60 69.53 66.87 62.08"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "1.8"}, "66.21 76.14 48.41 60.40 37.00 67.40 64.75 60.04"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "1.7"}, "63.00 74.03 46.43 54.94 36.20 65.43 58.15 56.88"),
        ({"model": "Qwen3-30B-A3B","method": "BitsMoE","effective_bits": "1.6"}, "60.57 73.70 43.45 48.18 35.00 65.04 54.06 54.29"),
        ({"method": "FP16","model": "Qwen3-Next-80B-A3B","effective_bits": "16"}, "82.72 84.64 63.85 84.53 44.20 76.80 77.18 73.42"),
        ({"model": "Qwen3-Next-80B-A3B","method": "HQQ","effective_bits": "3"}, "82.11 83.50 61.17 83.81 45.60 77.03 76.57 72.83"),
        ({"model": "Qwen3-Next-80B-A3B","method": "GPTQ","effective_bits": "3"}, "81.42 84.30 59.40 82.52 44.20 76.09 76.65 72.08"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "3"}, "81.23 85.35 63.25 83.79 44.20 76.16 77.03 73.00"),
        ({"model": "Qwen3-Next-80B-A3B","method": "HQQ","effective_bits": "2"}, "78.73 83.50 50.95 79.68 43.80 70.40 66.49 67.65"),
        ({"model": "Qwen3-Next-80B-A3B","method": "GPTQ","effective_bits": "2"}, "70.24 84.30 27.47 54.63 38.60 65.59 18.35 51.31"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "2.0"}, "78.05 83.92 61.71 79.95 44.60 74.90 71.80 70.70"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "1.9"}, "77.45 83.42 61.74 79.11 44.40 75.22 70.28 70.23"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "1.8"}, "76.37 83.04 59.80 77.93 43.80 74.59 69.07 69.23"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "1.7"}, "75.07 84.09 58.46 77.13 44.00 74.74 69.60 69.01"),
        ({"model": "Qwen3-Next-80B-A3B","method": "BitsMoE","effective_bits": "1.6"}, "73.39 83.63 56.52 75.97 42.60 74.19 66.79 67.58"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
)

table(
    8, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "FP16","weight_bits": "16"}, "5.51"),
        ({"method": "HQQ","weight_bits": "2"}, "12.52"),
        ({"method": "GPTQ","weight_bits": "2"}, "9.32"),
        ({"method": "MiLo","weight_bits": "2"}, "11.74"),
        ({"method": "MoEQuant","weight_bits": "2"}, "12.04"),
        ({"method": "BitsMoE","weight_bits": "2"}, "9.12"),
    ],
    model="Qwen3-30B-A3B",
)

table(
    8, "Table 3",
    [
        {"benchmark": "HellaSwag","shots": "0"},
        {"benchmark": "ARC-Easy","shots": "0"},
        {"benchmark": "MathQA","shots": "0"},
        {"benchmark": "MMLU","shots": "0"},
        {"benchmark": "OpenBookQA","shots": "0"},
        {"benchmark": "WinoGrande","shots": "0"},
        {"benchmark": "GSM8K"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "MiLo","weight_bits": "2"}, "62.82 58.71 31.83 44.51 35.40 59.98 19.64 44.70"),
        ({"method": "MxMoE","weight_bits": "2"}, "76.91 59.30 22.81 48.45 40.40 71.27 1.90 45.86"),
        ({"method": "MoEQuant","weight_bits": "2"}, "66.44 69.70 45.09 70.02 40.00 67.72 49.36 58.33"),
        ({"method": "GEMQ","weight_bits": "2"}, "78.68 81.44 41.61 64.26 44.00 74.35 46.10 61.49"),
        ({"method": "BitsMoE","weight_bits": "2"}, "70.43 80.18 52.86 64.36 41.00 70.17 71.04 64.29"),
    ],
    metric="Accuracy",
    direction="higher",
    model="Qwen3-30B-A3B",
    unit="%",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8), Table 3 (p. 8). The three model panels retain the displayed Bits values, including fractional budgets. Basis and other controls are excluded. Other tables, figures and appendix results remain outside this extraction.")
