# arXiv | 2504.05352

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Hella.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Wino.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","format": "FP16","model": "LLAMA1-7B"}, "5.68 27.34 7.08 77.37 52.48 41.38 73.06 73.00 67.01 64.05"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLAMA1-7B"}, "6.41 49.73 8.43 74.81 50.13 38.74 70.98 68.80 61.56 61.01"),
        ({"method": "Atom","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLAMA1-7B"}, "6.30 30.28 7.98 75.35 51.60 36.69 70.86 67.27 64.33 62.21"),
        ({"method": "QuaRot","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "LLAMA1-7B"}, "14.39 222.95 27.70 59.52 37.88 26.62 62.20 41.56 54.62 47.07"),
        ({"method": "Atom","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "LLAMA1-7B"}, "16.65 298.78 33.87 57.24 35.23 26.11 53.98 36.77 50.51 43.31"),
        ({"method": "BiLLM","format": "W(1+1)A16","model": "LLAMA1-7B"}, "35.04 421.27 39.59 61.20 36.00 25.70 62.70 36.80 51.10 45.58"),
        ({"method": "BiLLM","format": "W(1+1)A4","model": "LLAMA1-7B"}, "18304 17152 20736 50.05 25.38 26.54 49.63 26.05 49.49 37.86"),
        ({"method": "Ours","format": "W(1+1)A(1×4)","model": "LLAMA1-7B"}, "8.58 76.09 12.27 68.88 45.03 30.89 69.63 55.41 59.35 54.87"),
        ({"method": "FP16","format": "FP16","model": "LLAMA2-7B"}, "5.47 22.51 6.97 76.93 53.58 40.53 71.07 72.96 67.17 63.71"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLAMA2-7B"}, "6.32 71.21 8.67 74.32 51.60 38.23 68.41 69.24 61.56 60.89"),
        ({"method": "Atom","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLAMA2-7B"}, "6.18 27.94 8.05 75.24 52.74 37.12 71.16 67.89 63.93 62.58"),
        ({"method": "QuaRot","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "LLAMA2-7B"}, "49.98 571.22 80.14 54.41 28.45 23.21 57.89 28.57 48.15 40.11"),
        ({"method": "Atom","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "LLAMA2-7B"}, "19.49 508.82 39.85 56.69 32.32 23.21 58.53 35.74 49.49 42.66"),
        ({"method": "BiLLM","format": "W(1+1)A16","model": "LLAMA2-7B"}, "32.48 3877.38 40.52 60.60 36.20 24.40 61.80 34.80 52.40 45.03"),
        ({"method": "BiLLM","format": "W(1+1)A4","model": "LLAMA2-7B"}, "16128 17152 15168 50.22 26.30 27.90 45.23 26.10 49.88 37.61"),
        ({"method": "Ours","format": "W(1+1)A(1×4)","model": "LLAMA2-7B"}, "8.89 69.46 12.74 68.72 46.13 30.55 66.12 55.76 58.01 54.22"),
    ],

)

table(
    7, "Table 2",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Hella.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Wino.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","format": "FP16","model": "Vicuna-v1.5-7B"}, "6.78 26.78 8.55 77.80 56.06 39.93 75.69 71.06 67.80 64.72"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Vicuna-v1.5-7B"}, "7.80 52.44 10.87 73.67 53.20 37.71 72.45 67.66 60.93 62.12"),
        ({"method": "Atom","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Vicuna-v1.5-7B"}, "7.22 31.75 9.36 75.14 55.60 37.63 77.25 67.08 64.40 64.42"),
        ({"method": "QuaRot","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "Vicuna-v1.5-7B"}, "39.51 226.50 65.17 55.66 33.38 22.75 62.08 31.71 50.51 44.03"),
        ({"method": "Atom","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "Vicuna-v1.5-7B"}, "15.96 107.68 25.13 56.64 31.90 29.61 64.07 46.30 55.33 47.31"),
        ({"method": "Ours","format": "W(1+1)A(1×4)","model": "Vicuna-v1.5-7B"}, "9.51 45.61 13.35 69.97 50.00 33.45 71.96 57.81 59.43 57.10"),
        ({"method": "FP16","format": "FP16","model": "Vicuna-v1.5-13B"}, "5.95 25.15 7.78 78.40 56.44 44.80 76.51 74.63 69.06 66.64"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Vicuna-v1.5-13B"}, "6.81 54.16 9.64 74.81 51.43 40.53 70.73 70.96 62.12 62.51"),
        ({"method": "Atom","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Vicuna-v1.5-13B"}, "6.32 27.64 8.25 76.44 54.67 43.34 74.83 72.07 66.46 65.37"),
        ({"method": "QuaRot","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "Vicuna-v1.5-13B"}, "18.32 273.86 37.86 56.69 36.49 26.11 62.42 38.40 53.59 45.54"),
        ({"method": "Atom","format": "W2A4","weight_bits": "2","activation_bits": "4","model": "Vicuna-v1.5-13B"}, "19.84 174.63 36.39 54.95 34.13 25.68 61.74 37.55 52.17 44.37"),
        ({"method": "Ours","format": "W(1+1)A(1×4)","model": "Vicuna-v1.5-13B"}, "7.91 49.71 11.45 71.44 52.36 38.65 68.93 62.34 62.35 59.35"),
    ],

)

table(
    7, "Table 3",
    [
        {"split": "MMLU-STEM"},
        {"split": "MMLU-humanities"},
        {"split": "MMLU-social science"},
        {"split": "MMLU-others"},
        {"split": "Avg."},
    ],
    [
        ({"method": "FP16","format": "FP16"}, "30.9 33.2 37.9 37.9 34.8"),
        ({"method": "Atom","format": "W2A4","weight_bits": "2","activation_bits": "4"}, "25.6 24.0 23.6 27.6 25.1"),
        ({"method": "Ours","format": "W(1+1)A(1×4)"}, "29.4 26.0 30.5 27.2 28.0"),
    ],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
    model="LLAMA1-7B",
    unit="%",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 3 (p. 7). The composite W(1+1) and A(1×4) precision labels are retained literally. Component ablations and appendix models are omitted. Other tables, figures and appendix results remain outside this extraction.")
