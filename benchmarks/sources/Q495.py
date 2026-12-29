# Q495 | Zero Sum SVD: Balancing Loss Sensitivity for Low Rank LLM Compression

table(
    6, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "OpenBookQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-Easy","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-Challenge","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Average","metric": "Relative accuracy drop","unit": "%","direction": "lower"},
    ],
    [
        ({"method": "BASELINE","protocol": "Maintenance ratio 1.0"}, "5.68 8.35 7.34 0.34 0.75 0.42 0.70 0.57 0.79 0.28 0.55 0.0%"),
        ({"method": "ASVD","protocol": "Maintenance ratio 0.8"}, "11.14 16.55 15.93 0.25 0.53 0.27 0.64 0.41 0.68 0.24 0.43 21.8"),
        ({"method": "SVD-LLM","protocol": "Maintenance ratio 0.8"}, "7.94 16.22 15.84 0.22 0.58 0.29 0.63 0.43 0.69 0.24 0.44 20.0"),
        ({"method": "DOBI-SVD","protocol": "Maintenance ratio 0.8"}, "8.54 14.83 10.01 0.26 0.59 0.31 0.66 0.44 0.70 0.23 0.46 16.4"),
        ({"method": "ZS-SVD","protocol": "Maintenance ratio 0.8"}, "6.74 11.87 10.74 0.31 0.70 0.37 0.68 0.49 0.74 0.24 0.50 9.1"),
        ({"method": "ZS-SVD 1X","protocol": "Maintenance ratio 0.8"}, "6.61 11.26 10.57 0.31 0.72 0.39 0.67 0.49 0.74 0.25 0.51 7.3"),
        ({"method": "ZS-SVD 5X","protocol": "Maintenance ratio 0.8"}, "6.43 11.17 10.42 0.32 0.72 0.39 0.67 0.50 0.75 0.25 0.51 7.3"),
        ({"method": "DOBI-SVD∗","protocol": "Maintenance ratio 0.8","mixed_precision": "Dobi-SVD remapping with 8-bit copy"}, "6.08 15.39 7.83 0.27 0.65 0.37 0.68 0.54 0.77 0.27 0.51 7.3"),
        ({"method": "ZS-SVD∗","protocol": "Maintenance ratio 0.8","mixed_precision": "Dobi-SVD remapping with 8-bit copy"}, "5.90 8.81 7.95 0.35 0.74 0.41 0.70 0.56 0.78 0.26 0.54 1.8"),
        ({"method": "ASVD","protocol": "Maintenance ratio 0.6"}, "1407 3292 1109 0.13 0.28 0.22 0.48 0.26 0.55 0.19 0.30 45.5"),
        ({"method": "SVD-LLM","protocol": "Maintenance ratio 0.6"}, "13.11 63.75 49.83 0.19 0.42 0.25 0.58 0.33 0.60 0.21 0.37 32.7"),
        ({"method": "DOBI-SVD","protocol": "Maintenance ratio 0.6"}, "13.54 46.38 23.54 0.22 0.41 0.27 0.58 0.34 0.61 0.23 0.38 30.9"),
        ({"method": "ZS-SVD","protocol": "Maintenance ratio 0.6"}, "11.44 43.19 34.13 0.23 0.52 0.26 0.62 0.35 0.64 0.22 0.41 25.5"),
        ({"method": "ZS-SVD 1X","protocol": "Maintenance ratio 0.6"}, "9.96 37.13 27.76 0.24 0.56 0.28 0.61 0.37 0.64 0.22 0.42 23.6"),
        ({"method": "ZS-SVD 5X","protocol": "Maintenance ratio 0.6"}, "9.45 36.52 26.20 0.23 0.56 0.29 0.62 0.38 0.66 0.22 0.42 23.6"),
        ({"method": "DOBI-SVD∗","protocol": "Maintenance ratio 0.6","mixed_precision": "Dobi-SVD remapping with 8-bit copy"}, "8.12 43.85 12.63 0.28 0.65 0.32 0.62 0.45 0.72 0.25 0.47 14.5"),
        ({"method": "ZS-SVD∗","protocol": "Maintenance ratio 0.6","mixed_precision": "Dobi-SVD remapping with 8-bit copy"}, "6.96 12.72 11.52 0.32 0.71 0.36 0.68 0.48 0.74 0.24 0.50 9.1"),
        ({"method": "ASVD","protocol": "Maintenance ratio 0.4"}, "57057 45218 43036 0.12 0.26 0.21 0.49 0.26 0.53 0.18 0.29 47.3"),
        ({"method": "SVD-LLM","protocol": "Maintenance ratio 0.4"}, "53.74 438.58 345.49 0.14 0.28 0.22 0.50 0.27 0.55 0.21 0.31 43.6"),
        ({"method": "DOBI-SVD","protocol": "Maintenance ratio 0.4"}, "46.18 238.91 190.62 0.15 0.31 0.20 0.52 0.28 0.54 0.22 0.32 41.8"),
        ({"method": "ZS-SVD","protocol": "Maintenance ratio 0.4"}, "45.17 334.85 212.57 0.15 0.31 0.21 0.54 0.28 0.55 0.21 0.32 41.8"),
        ({"method": "ZS-SVD 1X","protocol": "Maintenance ratio 0.4"}, "26.92 222.93 121.32 0.17 0.35 0.21 0.54 0.29 0.56 0.21 0.33 40.0"),
        ({"method": "ZS-SVD 5X","protocol": "Maintenance ratio 0.4"}, "20.41 163.58 88.56 0.17 0.37 0.22 0.55 0.30 0.57 0.21 0.34 38.2"),
        ({"method": "ZS-SVD 10X","protocol": "Maintenance ratio 0.4"}, "18.49 144.89 76.86 0.17 0.38 0.23 0.55 0.30 0.58 0.22 0.35 36.4"),
        ({"method": "DOBI-SVD∗","protocol": "Maintenance ratio 0.4","mixed_precision": "Dobi-SVD remapping with 8-bit copy"}, "9.95 67.62 17.94 0.23 0.52 0.24 0.56 0.38 0.65 0.23 0.40 27.3"),
        ({"method": "ZS-SVD†","protocol": "Maintenance ratio 0.4","weight_bits": "8","mixed_precision": "Half-prune + Quantize"}, "6.73 11.78 10.69 0.29 0.72 0.38 0.68 0.49 0.75 0.25 0.51 7.3"),
    ],
    model="LLaMA-7B",
)

table(
    8, "Table 8",
    [
        {"protocol": "Truncation"},
        {"protocol": "Remapping","mixed_precision": "8-bit remapping"},
        {"protocol": "HQ","weight_bits": "8"},
    ],
    [
        ({"method": "SVD-LLM"}, "53.74 14.98 7.95"),
        ({"method": "DOBI-SVD"}, "46.18 9.95 8.79"),
        ({"method": "ZS-SVD"}, "45.17 9.25 6.73"),
    ],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    model="LLaMA-7B",
    notes="60% pruning. HQ retains twice the parameters before quantization.",
)

coverage("Extracted Table 1 (p. 6), Table 8 (p. 8). LLaMA-7B maintenance-ratio panel and direct quantization ablation. Cross-model and hardware panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
