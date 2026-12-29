# Q497 | Representation Drift Compensation: A Near-Zero Inference Cost Enhancement for LLM Decomposition

table(
    6, "Table 2",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg. Acc."},
        {"benchmark": "BoolQ"},
        {"benchmark": "PIQA"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "ARC"},
        {"benchmark": "OBQA"},
        {"benchmark": "MMLU"},
    ],
    [
        ({"model": "LLaMA-2-7B","method": "Dense","protocol": "Compression ratio 0%"}, "5.469 64.10 77.77 79.05 69.38 75.92 60.37 44.2 45.7"),
        ({"model": "LLaMA-2-7B","method": "LLM-Pruner","protocol": "Compression ratio 20%"}, "12.375 54.61 63.58 76.22 62.59 68.55 50.82 41.0 23.3"),
        ({"model": "LLaMA-2-7B","method": "SliceGPT","protocol": "Compression ratio 20%"}, "10.295 41.95 37.98 60.72 59.67 44.45 37.78 30.8 26.4"),
        ({"model": "LLaMA-2-7B","method": "FLAP","protocol": "Compression ratio 20%"}, "6.764 53.18 53.94 74.54 62.98 64.74 48.86 39.6 31.9"),
        ({"model": "LLaMA-2-7B","method": "ASVD","protocol": "Compression ratio 20%"}, "12.575 48.88 63.58 67.57 61.17 55.80 41.77 32.8 26.6"),
        ({"model": "LLaMA-2-7B","method": "Dobi-SVD","protocol": "Compression ratio 20%"}, "9.389 46.04 55.11 66.27 58.48 51.55 38.41 33.0 27.1"),
        ({"model": "LLaMA-2-7B","method": "SVD-LLM","protocol": "Compression ratio 20%"}, "8.074 47.28 54.86 66.00 62.04 53.53 39.09 36.6 27.0"),
        ({"model": "LLaMA-2-7B","method": "Basis Sharing","protocol": "Compression ratio 20%"}, "7.704 51.72 57.49 71.22 63.06 59.90 48.33 39.4 26.0"),
        ({"model": "LLaMA-2-7B","method": "Decomper","protocol": "Compression ratio 20%"}, "6.762 56.05 62.57 74.97 65.82 65.88 52.86 41.0 32.4"),
        ({"model": "LLaMA-2-13B","method": "Dense","protocol": "Compression ratio 0%"}, "4.881 67.55 80.55 80.41 72.53 79.41 63.27 45.6 55.4"),
        ({"model": "LLaMA-2-13B","method": "LLM-Pruner","protocol": "Compression ratio 20%"}, "11.251 56.39 62.97 77.97 60.77 71.26 55.69 44.0 22.8"),
        ({"model": "LLaMA-2-13B","method": "SliceGPT","protocol": "Compression ratio 20%"}, "8.696 44.88 37.86 62.24 63.54 47.30 39.25 38.6 31.0"),
        ({"model": "LLaMA-2-13B","method": "FLAP","protocol": "Compression ratio 20%"}, "6.213 58.18 66.42 75.57 67.25 69.19 39.25 40.8 41.2"),
        ({"model": "LLaMA-2-13B","method": "ASVD","protocol": "Compression ratio 20%"}, "7.945 55.49 75.54 73.34 66.46 63.27 46.44 39.8 32.6"),
        ({"model": "LLaMA-2-13B","method": "Dobi-SVD","protocol": "Compression ratio 20%"}, "5.832 61.84 75.84 76.50 68.35 71.37 55.69 43.4 47.9"),
        ({"model": "LLaMA-2-13B","method": "SVD-LLM","protocol": "Compression ratio 20%"}, "6.728 55.65 70.40 71.76 68.43 59.59 49.72 41.0 34.6"),
        ({"model": "LLaMA-2-13B","method": "Basis Sharing","protocol": "Compression ratio 20%"}, "6.649 57.89 72.91 73.23 69.61 62.68 53.93 42.2 34.6"),
        ({"model": "LLaMA-2-13B","method": "Decomper","protocol": "Compression ratio 20%"}, "5.468 61.90 71.71 76.82 69.06 72.66 59.34 42.2 44.1"),
        ({"model": "LLaMA-3-8B","method": "Dense","protocol": "Compression ratio 0%"}, "6.140 69.35 80.95 80.85 73.01 79.13 65.47 45.0 64.9"),
        ({"model": "LLaMA-3-8B","method": "LLM-Pruner","protocol": "Compression ratio 20%"}, "14.662 50.39 60.70 72.47 63.69 58.18 43.00 34.4 27.7"),
        ({"model": "LLaMA-3-8B","method": "SliceGPT","protocol": "Compression ratio 20%"}, "19.473 37.05 37.83 54.41 56.75 35.73 29.06 28.2 25.4"),
        ({"model": "LLaMA-3-8B","method": "Dobi-SVD","protocol": "Compression ratio 20%"}, "14.930 48.01 63.39 64.42 63.06 49.39 39.75 34.4 29.9"),
        ({"model": "LLaMA-3-8B","method": "SVD-LLM","protocol": "Compression ratio 20%"}, "17.233 50.63 68.41 66.27 65.98 50.81 44.09 33.6 31.8"),
        ({"model": "LLaMA-3-8B","method": "Basis Sharing","protocol": "Compression ratio 20%"}, "13.803 52.55 67.66 69.42 66.30 56.48 46.88 39.2 27.6"),
        ({"model": "LLaMA-3-8B","method": "Decomper","protocol": "Compression ratio 20%"}, "11.172 54.59 62.69 69.97 66.22 60.60 51.67 37.4 36.5"),
        ({"model": "Qwen3-8B","method": "Dense","protocol": "Compression ratio 0%"}, "9.251 70.16 86.61 77.69 67.96 74.84 40.73 42.0 74.7"),
        ({"model": "Qwen3-8B","method": "ASVD","protocol": "Compression ratio 20%"}, "21.289 56.41 71.68 72.42 59.59 60.20 52.53 36.6 45.7"),
        ({"model": "Qwen3-8B","method": "Dobi-SVD","protocol": "Compression ratio 20%"}, "14.00 55.17 74.37 68.88 63.69 56.03 46.05 36.0 50.3"),
        ({"model": "Qwen3-8B","method": "SVD-LLM","protocol": "Compression ratio 20%"}, "15.119 58.13 75.14 70.35 65.04 55.86 56.54 35.4 50.2"),
        ({"model": "Qwen3-8B","method": "Basis Sharing","protocol": "Compression ratio 20%"}, "14.908 58.66 76.45 71.33 65.59 61.99 53.53 38.8 48.1"),
        ({"model": "Qwen3-8B","method": "Decomper","protocol": "Compression ratio 20%"}, "13.699 61.25 77.65 71.11 66.69 59.83 58.85 35.8 61.3"),
        ({"model": "OPT-30B","method": "Dense","protocol": "Compression ratio 0%"}, "9.500 57.40 70.12 78.07 68.59 72.13 51.71 39.8 27.1"),
        ({"model": "OPT-30B","method": "SliceGPT","protocol": "Compression ratio 30%"}, "13.750 44.00 38.84 66.59 58.56 51.97 37.87 34.4 25.9"),
        ({"model": "OPT-30B","method": "SVD-LLM","protocol": "Compression ratio 30%"}, "12.188 53.70 61.10 76.06 63.69 68.60 47.86 40.4 24.6"),
        ({"model": "OPT-30B","method": "Decomper","protocol": "Compression ratio 30%"}, "10.125 55.74 68.50 76.82 66.46 69.43 50.29 38.8 25.3"),
    ],
    metric="Accuracy",
    direction="higher",
)

table(
    7, "Table 3",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","method": "Decomper w/o compensation"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","method": "Decomper w/ compensation"},
        {"benchmark": "Common-sense reasoning average","metric": "Accuracy","direction": "higher","method": "Decomper w/o compensation"},
        {"benchmark": "Common-sense reasoning average","metric": "Accuracy","direction": "higher","method": "Decomper w/ compensation"},
    ],
    [
        ({"model": "LLaMA-2-7B","protocol": "Compression ratio 30%"}, "9.27 8.07 53.6 55.2"),
        ({"model": "LLaMA-2-13B","protocol": "Compression ratio 30%"}, "7.52 6.55 56.9 59.6"),
        ({"model": "LLaMA-3-8B","protocol": "Compression ratio 30%"}, "29.22 16.16 47.3 50.7"),
        ({"model": "OPT-6.7B","protocol": "Compression ratio 30%"}, "41.25 12.38 47.1 55.1"),
        ({"model": "OPT-13B","protocol": "Compression ratio 30%"}, "23.5 12.94 48.6 56.6"),
        ({"model": "OPT-30B","protocol": "Compression ratio 30%"}, "12.19 10.13 57.9 60.1"),
        ({"model": "LLaMA-2-7B","protocol": "Compression ratio 40%"}, "14.10 10.43 45.8 50.0"),
        ({"model": "LLaMA-2-13B","protocol": "Compression ratio 40%"}, "9.80 8.09 51.7 55.8"),
        ({"model": "LLaMA-3-8B","protocol": "Compression ratio 40%"}, "89.53 26.66 38.1 42.7"),
        ({"model": "OPT-6.7B","protocol": "Compression ratio 40%"}, "153 14.25 39.4 52.0"),
        ({"model": "OPT-13B","protocol": "Compression ratio 40%"}, "68.0 15.88 42.6 52.7"),
        ({"model": "OPT-30B","protocol": "Compression ratio 40%"}, "13.8 10.75 55.4 58.6"),
    ],

)

table(
    7, "Table 4",
    [
        {"protocol": "Calibration samples 512"},
        {"protocol": "Calibration samples 1024"},
        {"protocol": "Calibration samples 2048"},
    ],
    [
        ({"calibration": "WikiText2"}, "6.95 6.91 6.87"),
        ({"calibration": "C4"}, "7.34 7.43 7.40"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
    model="LLaMA-2-13B",
    method="Decomper (30%)",
)

table(
    8, "Table 5",
    [
        {"method": "Dense"},
        {"method": "GPTQ","format": "4-bit"},
        {"method": "GPTQ","format": "3-bit"},
        {"method": "Decomper (20%) + 4-bit","format": "4-bit"},
    ],
    [
        ({"model": "LLaMA-2-7B","metric": "Memory","unit": "GB","direction": "lower"}, "12.55 3.7 2.8 2.5"),
        ({"model": "LLaMA-2-7B","metric": "Perplexity","direction": "lower"}, "5.47 6.22 6.96 6.55"),
        ({"model": "LLaMA-3-8B","metric": "Memory","unit": "GB","direction": "lower"}, "14.96 5.4 4.6 4.5"),
        ({"model": "LLaMA-3-8B","metric": "Perplexity","direction": "lower"}, "6.14 10.49 16.58 11.72"),
    ],
    benchmark="WikiText2",
)

coverage("Extracted Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 7), Table 5 (p. 8). Table 3 omits relative changes. Table 5 retains bit labels, without imputing activation precision or a quantizer to the combined row. Other tables, figures and appendix results remain outside this extraction.")
