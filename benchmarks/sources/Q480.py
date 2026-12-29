# Q480 | PuzzleMoE: Efficient Compression of Large Mixture-of-Experts Models via Fine-Grained Expert Merging and Bit-packed Inference

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c"},
        {"benchmark": "ARC-e"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "PIQA"},
        {"benchmark": "BoolQ"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "MMLU"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Vanilla","protocol": "Sparsity 0%","model": "Mixtral-8x7B-v0.1"}, "3.84 56.7 84.1 64.9 82.4 85.4 77.2 67.9 74.1"),
        ({"method": "NAEE","protocol": "Sparsity 25%","model": "Mixtral-8x7B-v0.1"}, "5.01 52.0 82.0 61.9 80.9 84.0 75.1 58.1 70.6"),
        ({"method": "STUN","protocol": "Sparsity 25%","model": "Mixtral-8x7B-v0.1"}, "- 52.7 81.8 60.8 - 83.1 72.7 63.3 -"),
        ({"method": "D2","protocol": "Sparsity 20%","model": "Mixtral-8x7B-v0.1"}, "4.65 51.0 80.0 61.0 81.0 - 75.0 - -"),
        ({"method": "HC-SMoE","protocol": "Sparsity 25%","model": "Mixtral-8x7B-v0.1"}, "5.31 50.3 79.3 61.3 80.7 84.9 75.4 59.4 70.2"),
        ({"method": "Sub-MoE","protocol": "Sparsity 25%","model": "Mixtral-8x7B-v0.1"}, "5.16 49.0 80.0 62.0 - 86.0 75.0 59.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 25%","model": "Mixtral-8x7B-v0.1"}, "4.10 55.3 83.2 64.2 82.1 85.4 75.5 66.8 73.2±0.2"),
        ({"method": "NAEE","protocol": "Sparsity 50%","model": "Mixtral-8x7B-v0.1"}, "6.49 48.1 78.5 57.8 79.1 81.0 73.0 47.3 66.4"),
        ({"method": "D2","protocol": "Sparsity 40%","model": "Mixtral-8x7B-v0.1"}, "5.28 47.0 78.0 57.0 78.0 - 73.0 - -"),
        ({"method": "HC-SMoE","protocol": "Sparsity 50%","model": "Mixtral-8x7B-v0.1"}, "7.65 41.1 72.0 55.5 76.0 80.8 72.1 49.0 63.8"),
        ({"method": "Wanda","protocol": "Sparsity 2:4","model": "Mixtral-8x7B-v0.1"}, "5.89 48.3 78.8 58.7 79.5 79.2 74.5 62.0 68.7"),
        ({"method": "Sub-MoE","protocol": "Sparsity 50%","model": "Mixtral-8x7B-v0.1"}, "6.97 45.0 75.0 57.0 - 84.0 72.0 48.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 50%","model": "Mixtral-8x7B-v0.1"}, "4.36 53.8 82.4 63.3 81.7 85.3 75.8 65.7 72.6±0.2"),
        ({"method": "Vanilla","protocol": "Sparsity 0%","model": "Deepseek-MoE-16b"}, "6.51 44.6 75.9 58.1 78.8 72.8 70.1 37.8 62.6"),
        ({"method": "D2","protocol": "Sparsity 20%","model": "Deepseek-MoE-16b"}, "6.84 41.0 74.0 55.0 76.0 - 69.0 - -"),
        ({"method": "HC-SMoE","protocol": "Sparsity 25%","model": "Deepseek-MoE-16b"}, "24.48 36.7 65.1 44.3 73.1 66.4 65.7 24.5 53.7"),
        ({"method": "Sub-MoE","protocol": "Sparsity 25%","model": "Deepseek-MoE-16b"}, "8.48 40.0 72.0 54.0 - 73.0 70.0 27.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 25%","model": "Deepseek-MoE-16b"}, "6.68 44.0 75.7 57.2 78.7 73.1 70.6 37.2 62.4±0.3"),
        ({"method": "D2","protocol": "Sparsity 40%","model": "Deepseek-MoE-16b"}, "7.93 36.0 69.0 45.0 72.0 - 65.0 - -"),
        ({"method": "Wanda","protocol": "Sparsity 2:4","model": "Deepseek-MoE-16b"}, "8.46 37.4 71.2 51.4 76.2 75.9 69.2 31.0 58.9"),
        ({"method": "HC-SMoE","protocol": "Sparsity 50%","model": "Deepseek-MoE-16b"}, "89.94 22.3 41.9 31.2 62.3 62.3 55.3 23.0 42.6"),
        ({"method": "Sub-MoE","protocol": "Sparsity 50%","model": "Deepseek-MoE-16b"}, "13.71 32.0 63.0 44.0 - 68.0 65.0 22.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 50%","model": "Deepseek-MoE-16b"}, "6.88 43.0 75.2 56.3 78.4 74.5 70.3 36.9 62.1±0.4"),
        ({"method": "Vanilla","protocol": "Sparsity 0%","model": "Qwen1.5-MoE-A2.7B"}, "7.22 41.0 73.2 58.0 80.0 79.5 68.9 61.0 65.9"),
        ({"method": "D2","protocol": "Sparsity 20%","model": "Qwen1.5-MoE-A2.7B"}, "10.91 33.6 68.3 51.0 74.6 75.1 66.8 52.4 60.3"),
        ({"method": "HC-SMoE","protocol": "Sparsity 25%","model": "Qwen1.5-MoE-A2.7B"}, "11.28 34.8 67.5 50.4 74.1 74.2 66.1 51.0 59.7"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 25%","model": "Qwen1.5-MoE-A2.7B"}, "7.37 40.9 73.4 57.3 79.7 79.2 69.6 60.4 65.8±0.2"),
        ({"method": "D2","protocol": "Sparsity 40%","model": "Qwen1.5-MoE-A2.7B"}, "27.89 27.8 47.6 42.7 68.0 66.2 60.3 37.5 50.0"),
        ({"method": "Wanda","protocol": "Sparsity 2:4","model": "Qwen1.5-MoE-A2.7B"}, "8.81 38.7 72.2 52.6 77.5 76.2 67.8 55.8 63.0"),
        ({"method": "HC-SMoE","protocol": "Sparsity 50%","model": "Qwen1.5-MoE-A2.7B"}, "78.04 23.9 41.1 31.2 60.9 56.6 56.1 23.2 41.9"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 50%","model": "Qwen1.5-MoE-A2.7B"}, "7.55 40.7 73.5 56.5 79.4 78.6 69.4 60.0 65.4±0.2"),
        ({"method": "Vanilla","protocol": "Sparsity 0%","model": "Qwen3-MoE-30B-A3B"}, "8.70 52.7 79.3 59.5 79.6 88.7 70.4 77.8 72.6"),
        ({"method": "D2","protocol": "Sparsity 20%","model": "Qwen3-MoE-30B-A3B"}, "12.78 42.1 70.6 45.1 76.6 86.2 69.1 66.2 65.1"),
        ({"method": "HC-SMoE","protocol": "Sparsity 25%","model": "Qwen3-MoE-30B-A3B"}, "14.94 40.1 70.8 48.1 71.2 82.4 63.2 60.8 62.4"),
        ({"method": "Sub-MoE","protocol": "Sparsity 25%","model": "Qwen3-MoE-30B-A3B"}, "13.59 44.0 70.0 47.0 - 86.0 66.0 65.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 25%","model": "Qwen3-MoE-30B-A3B"}, "9.08 51.6 78.9 58.3 79.3 88.2 70.4 76.6 71.9±0.3"),
        ({"method": "D2","protocol": "Sparsity 40%","model": "Qwen3-MoE-30B-A3B"}, "31.07 35.7 65.2 43.1 70.1 83.5 60.2 47.9 58.0"),
        ({"method": "Wanda","protocol": "Sparsity 2:4","model": "Qwen3-MoE-30B-A3B"}, "11.77 48.2 76.1 51.1 76.3 88.0 70.5 72.1 68.9"),
        ({"method": "HC-SMoE","protocol": "Sparsity 50%","model": "Qwen3-MoE-30B-A3B"}, "42.32 34.3 60.9 44.6 69.8 80.8 54.0 39.6 54.9"),
        ({"method": "Sub-MoE","protocol": "Sparsity 50%","model": "Qwen3-MoE-30B-A3B"}, "21.05 40.0 69.0 41.0 - 84.0 63.0 56.0 -"),
        ({"method": "PuzzleMoE","protocol": "Sparsity 50%","model": "Qwen3-MoE-30B-A3B"}, "9.50 51.0 78.5 57.1 78.9 88.0 70.1 75.1 71.2±0.4"),
    ],
    metric="Accuracy",
    direction="higher",
)

table(
    8, "Table 2",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "8"},
    ],
    [
        ({"method": "Baseline","protocol": "Sparsity 0%"}, "57.6"),
        ({"method": "NAEE","calibration": "C4","protocol": "Sparsity 25%"}, "41.5"),
        ({"method": "NAEE","calibration": "Math","protocol": "Sparsity 25%"}, "48.7"),
        ({"method": "PuzzleMoE","calibration": "C4","protocol": "Sparsity 25%"}, "55.4"),
        ({"method": "NAEE","calibration": "C4","protocol": "Sparsity 50%"}, "28.6"),
        ({"method": "NAEE","calibration": "Math","protocol": "Sparsity 50%"}, "38.8"),
        ({"method": "Wanda","calibration": "C4","protocol": "Sparsity 50%"}, "32.2"),
        ({"method": "PuzzleMoE","calibration": "C4","protocol": "Sparsity 50%"}, "51.7"),
    ],
    model="Mixtral-8x7B",
)

table(
    8, "Table 3",
    [
        {"benchmark": "Math-500"},
        {"benchmark": "AIME24"},
        {"benchmark": "AIME25"},
    ],
    [
        ({"method": "Baseline (0%)"}, "97.2 83.3 72.9"),
        ({"method": "HC-SMoE (25%)"}, "24.6 0.0 0.0"),
        ({"method": "PuzzleMoE (25%)"}, "96.2 71.1 61.5"),
    ],
    model="Qwen3-MoE",
    metric="Accuracy",
    direction="higher",
)

table(
    8, "Table 4",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "Avg Accuracy"},
    ],
    [
        ({"method": "PuzzleMoE","calibration": "C4"}, "51.7 72.6"),
        ({"method": "PuzzleMoE","calibration": "Math"}, "51.7 72.5"),
    ],
    model="Mixtral-8x7B",
    metric="Accuracy",
    direction="higher",
)

table(
    8, "Table 5",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg Acc","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Mixtral-8x7B","method": "PuzzleMoE Random","protocol": "Sparsity 50%"}, "4.36±0.01 72.6±0.2"),
        ({"model": "Mixtral-8x7B","method": "PuzzleMoE Searched","protocol": "Sparsity 50%"}, "4.35 72.9"),
        ({"model": "Deepseek-MoE","method": "PuzzleMoE Random","protocol": "Sparsity 50%"}, "6.88±0.01 62.1±0.3"),
        ({"model": "Deepseek-MoE","method": "PuzzleMoE Searched","protocol": "Sparsity 50%"}, "6.86 62.4"),
    ],

)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8), Table 3 (p. 8), Table 4 (p. 8), Table 5 (p. 8). Sparsity labels retain both percentages and the 2:4 pattern. Table 1 includes reported uncertainties in the average. Other tables, figures and appendix results remain outside this extraction.")
