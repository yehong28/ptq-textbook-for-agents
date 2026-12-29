# arXiv | 2612.33476

table(
    7, "Table 1",
    [
        {"metric": "Pass@1","unit": "%","direction": "higher"},
        {"metric": "Vote@k","unit": "%","direction": "higher"},
        {"metric": "Mean length","unit": "tokens"},
        {"metric": "Truncation rate","unit": "%","direction": "lower"},
    ],
    [
        ({"method": "BF16 Base","model": "Qwen3-8B","calibration": "Full precision","effective_bits": "16.00"}, "71.25 80.0 16,450 11.3"),
        ({"method": "Affine INT3, unweighted MSE","weight_bits": "3","model": "Qwen3-8B","calibration": "None","effective_bits": "4.00","group_size": "32"}, "34.17 45.0 21,912 44.2"),
        ({"method": "Affine INT3, traj. Fisher (FQ, K = 3)","weight_bits": "3","model": "Qwen3-8B","calibration": "MATH (no AIME)","effective_bits": "4.00","group_size": "32","notes": "FQ vs. MSE +28.12 pp, paired 95% CI [20.00, 36.46]."}, "62.29 75.0 17,937 12.9"),
        ({"method": "BF16 Base","model": "Qwen3.5-35B-A3B","calibration": "Full precision","effective_bits": "16.00"}, "84.17 88.3 18,553 14.6"),
        ({"method": "Symmetric INT3","weight_bits": "3","model": "Qwen3.5-35B-A3B","calibration": "None","effective_bits": "3.50","group_size": "32"}, "21.67 31.7 29,172 76.7"),
        ({"method": "FQ, integer zero-point (INT3-Int)","weight_bits": "3","model": "Qwen3.5-35B-A3B","calibration": "Short no-think","effective_bits": "3.59","group_size": "32"}, "66.67 85.0 21,656 30.4"),
        ({"method": "Affine INT3, unweighted MSE","weight_bits": "3","model": "Qwen3.5-35B-A3B","calibration": "None","effective_bits": "4.00","group_size": "32"}, "65.42 80.0 24,514 34.6"),
        ({"method": "Affine INT3, traj. Fisher (FQ, K = 3)","weight_bits": "3","model": "Qwen3.5-35B-A3B","calibration": "Short no-think","effective_bits": "4.00","group_size": "32","notes": "FQ vs. MSE +15.00 pp, paired 95% CI [6.67, 23.75]."}, "80.42 85.0 19,923 17.1"),
    ],
    benchmark="AIME",
    protocol="Native 32K",
)

table(
    8, "Table 3",
    [
        {"metric": "Pass@1","unit": "%","direction": "higher"},
        {"metric": "Vote@4","unit": "%","direction": "higher"},
        {"metric": "Mean length","unit": "tokens"},
        {"metric": "Truncation rate","unit": "%","direction": "lower"},
        {"metric": "Closure rate","unit": "%","direction": "higher"},
        {"metric": "Solved-uncommitted","unit": "%","direction": "lower"},
    ],
    [
        ({"method": "Restore top 3.87% routed, element-wise","effective_bits": "4.01"}, "25.83% 36.7% 28,682 75.0% 25.8% 41.5%"),
        ({"method": "Restore 4.07% dense core, whole projection","effective_bits": "4.03"}, "82.08% 88.3% 19,943 15.0% 86.3% 7.5%"),
    ],
    benchmark="AIME",
    protocol="Native 32K, 60 × 4",
    model="Qwen3.5-35B-A3B",
    checkpoint="INT3-Sym",
    notes="Dense core vs. routed +56.25 pp, paired 95% CI [45.83, 66.25].",
)

table(
    9, "Table 4",
    [
        {"metric": "Prefix KL","direction": "lower","protocol": "80 AIME response prefixes up to 4096 tokens each"},
        {"metric": "Pass@1","unit": "%","direction": "higher"},
        {"metric": "Vote@8","unit": "%","direction": "higher"},
        {"metric": "Mean length","unit": "tokens"},
        {"metric": "Truncation rate","unit": "%","direction": "lower"},
    ],
    [
        ({"method": "BF16 Base","mixed_precision": "100% BF16","effective_bits": "16.00"}, "0.0000 71.25 80.0 16,450 11.3"),
        ({"method": "MXFP4 FQ (ceil)","mixed_precision": "0% BF16","effective_bits": "4.25"}, "0.0958 56.25 66.7 17,244 6.9"),
        ({"method": "MXFP4 FQ-H (rec., ceil)","mixed_precision": "2% BF16","effective_bits": "4.48"}, "0.0852 62.71 71.7 16,737 6.0"),
        ({"method": "MXFP4 FQ-H (ceil)","mixed_precision": "4% BF16","effective_bits": "4.72"}, "0.0745 62.50 75.0 17,023 9.2"),
        ({"method": "MXFP4 FQ-H (ceil)","mixed_precision": "6% BF16","effective_bits": "4.95"}, "0.0699 62.92 76.7 17,273 9.8"),
        ({"method": "HiFloat4 RTN","mixed_precision": "0% BF16","effective_bits": "4.50"}, "0.0583 66.04 78.3 17,724 12.5"),
        ({"method": "HiFloat4 FQ-Smooth","mixed_precision": "0% BF16","effective_bits": "4.50"}, "0.0441 66.88 75.0 16,066 6.7"),
        ({"method": "HiFloat4 FQ","mixed_precision": "0% BF16","effective_bits": "4.50"}, "0.0372 65.00 78.3 16,517 9.6"),
        ({"method": "HiFloat4 FQ-H","mixed_precision": "2% BF16","effective_bits": "4.73"}, "0.0328 64.79 75.0 16,612 11.0"),
        ({"method": "HiFloat4 FQ-H","mixed_precision": "4% BF16","effective_bits": "4.96"}, "0.0296 62.29 76.7 17,247 11.5"),
    ],
    model="Qwen3-8B",
    benchmark="AIME",
    protocol="Native 32K",
    notes="MLX-native ceil for MXFP4. HiFloat4 uses fake quantization.",
)

table(
    9, "Table 5",
    [
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "AIME","protocol": "32K"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "GPQA-Diamond","protocol": "16K"},
        {"metric": "Truncation rate","unit": "%","direction": "lower","benchmark": "GPQA-Diamond","protocol": "16K"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "MMLU-512","protocol": "16K"},
        {"benchmark": "MMLU-512","protocol": "16K","metric": "Repeated 8-gram rate","unit": "%"},
    ],
    [
        ({"method": "BF16 Base","mixed_precision": "100% BF16","effective_bits": "16.00"}, "71.25 55.9 6.8 83.5 45.3"),
        ({"method": "MXFP4 RTN (floor)","mixed_precision": "0% BF16","effective_bits": "4.25"}, "45.00 44.8 12.6 79.7 56.8"),
        ({"method": "MXFP4 FQ-H (2%, ceil, rec.)","mixed_precision": "2% BF16","effective_bits": "4.48"}, "62.71 50.5 4.8 79.3 49.7"),
        ({"method": "MXFP4 FQ-H (4%, ceil)","mixed_precision": "4% BF16","effective_bits": "4.72"}, "62.50 53.8 5.9 80.0 47.2"),
        ({"method": "HiFloat4 RTN","mixed_precision": "0% BF16","effective_bits": "4.50"}, "66.04 51.3 11.5 81.4 52.5"),
        ({"method": "HiFloat4 FQ-Smooth","mixed_precision": "0% BF16","effective_bits": "4.50"}, "66.88 56.9 4.0 80.8 48.2"),
        ({"method": "HiFloat4 FQ","mixed_precision": "0% BF16","effective_bits": "4.50"}, "65.00 54.3 6.7 82.0 47.8"),
        ({"method": "HiFloat4 FQ-H","mixed_precision": "2% BF16","effective_bits": "4.73"}, "64.79 54.3 7.6 81.6 47.6"),
    ],
    model="Qwen3-8B",
)

table(
    10, "Table 6",
    [
        {"metric": "Prefix KL","direction": "lower","protocol": "80 AIME response prefixes up to 4096 tokens each"},
        {"metric": "Pass@1","unit": "%","direction": "higher"},
        {"metric": "Vote@8","unit": "%","direction": "higher"},
        {"metric": "Truncation rate","unit": "%","direction": "lower"},
    ],
    [
        ({"method": "BF16 Base","effective_bits": "16.00"}, "0.0000 71.25 80.0 11.3"),
        ({"method": "Round-to-nearest (RTN)","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.1712 45.00 55.0 10.8"),
        ({"method": "QuaRot [Ashkboos et al., 2024]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.3258 10.83 18.3 63.8"),
        ({"method": "RHT-32 [Castro et al., 2025, Shao et al., 2026]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.1419 43.12 58.3 34.0"),
        ({"method": "SmoothQuant (SQ) [Xiao et al., 2023]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.1366 53.33 63.3 6.5"),
        ({"method": "SQ + unweighted 5-exp search","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.1225 57.29 68.3 8.3"),
        ({"method": "FQ (ours, floor)","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.1048 56.88 71.7 9.6"),
        ({"method": "MR-GPTQ (+1.8h offline) [Egiazarian et al., 2026]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.0618 59.58 73.3 12.3"),
        ({"method": "FlatQuant [Sun et al., 2025]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, floor"}, "0.0654 62.29 70.0 13.5"),
        ({"method": "FQ + Midmax [Frumkin et al., 2026]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, midmax"}, "0.0942 59.79 70.0 7.3"),
        ({"method": "FQ-H (2%, floor)","effective_bits": "4.47","format": "OCP MXFP4","protocol": "Native 32K, mixed floor"}, "0.0992 59.58 73.3 12.5"),
        ({"method": "SQ + activation mag. (ActMag)","effective_bits": "4.72","format": "OCP MXFP4","protocol": "Native 32K, mixed floor"}, "0.1301 52.71 63.3 11.3"),
        ({"method": "FQ-H (4%, floor)","effective_bits": "4.72","format": "OCP MXFP4","protocol": "Native 32K, mixed floor"}, "0.0912 59.38 76.7 12.1"),
        ({"method": "FlatQuant (ceil) [Sun et al., 2025]","effective_bits": "4.25","format": "OCP MXFP4","protocol": "Native 32K, MLX-native ceil"}, "0.0544 63.96 73.3 6.7"),
        ({"method": "FQ-H (2%, ceil, rec.)","effective_bits": "4.48","format": "OCP MXFP4","protocol": "Native 32K, MLX-native ceil"}, "0.0852 62.71 71.7 6.0"),
    ],
    model="Qwen3-8B",
    benchmark="AIME",
    protocol="Native 32K",
)

table(
    11, "Table 7",
    [
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "MATH-500"},
        {"metric": "Mean length","unit": "tokens","benchmark": "MATH-500"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "GPQA"},
        {"metric": "Mean length","unit": "tokens","benchmark": "GPQA"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "LiveCodeBench"},
        {"metric": "Mean length","unit": "tokens","benchmark": "LiveCodeBench"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "MMLU"},
        {"metric": "Mean length","unit": "tokens","benchmark": "MMLU"},
    ],
    [
        ({"method": "BF16 Base","format": "BF16","effective_bits": "16.00","mixed_precision": "100% BF16"}, "89.5 4,994 55.9 8,598 54.3 11,396 83.5 2,008"),
        ({"method": "RTN (floor)","format": "W4A4","weight_bits": "4","activation_bits": "4","effective_bits": "4.25","mixed_precision": "0% BF16"}, "85.2 5,418 44.8 9,111 37.5 12,885 79.7 2,159"),
        ({"method": "SmoothQuant (floor)","format": "W4A4","weight_bits": "4","activation_bits": "4","effective_bits": "4.25","mixed_precision": "0% BF16"}, "87.2 4,830 46.7 8,296 47.8 12,121 78.9 1,931"),
        ({"method": "FQ (floor)","format": "W4A4","weight_bits": "4","activation_bits": "4","effective_bits": "4.25","mixed_precision": "0% BF16"}, "88.6 5,066 48.5 8,404 46.0 12,063 80.3 2,028"),
        ({"method": "FQ-H (4%, floor)","format": "W4A4","weight_bits": "4","activation_bits": "4","effective_bits": "4.72","mixed_precision": "4% BF16"}, "87.6 4,939 49.6 8,263 47.5 11,647 80.4 1,889"),
        ({"method": "FQ-H (2%, ceil, rec.)","format": "W4A4","weight_bits": "4","activation_bits": "4","effective_bits": "4.48","mixed_precision": "2% BF16"}, "89.1 4,904 50.5 7,874 48.0 11,896 79.3 1,942"),
    ],
    model="Qwen3-8B",
    protocol="OCP MXFP4 transfer, 16K",
)

table(
    11, "Table 8",
    [
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "MATH-500"},
        {"metric": "Mean length","unit": "tokens","benchmark": "MATH-500"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "GPQA"},
        {"metric": "Mean length","unit": "tokens","benchmark": "GPQA"},
        {"metric": "Pass@1","unit": "%","direction": "higher","benchmark": "LiveCodeBench"},
        {"metric": "Mean length","unit": "tokens","benchmark": "LiveCodeBench"},
    ],
    [
        ({"method": "BF16 Base","format": "BF16","effective_bits": "16.00","mixed_precision": "100% outlier column"}, "89.5 4,994 55.9 8,598 54.3 11,396"),
        ({"method": "INT3-Sym","format": "W3A16","weight_bits": "3","activation_bits": "16","effective_bits": "3.50","mixed_precision": "0% outlier column"}, "51.6 12,342 20.8 11,237 2.8 16,112"),
        ({"method": "INT3 + 1% outlier (SqueezeLLM-style)","format": "W3A16","weight_bits": "3","activation_bits": "16","effective_bits": "3.82","mixed_precision": "1% outlier column"}, "85.1 5,977 48.2 8,836 44.0 12,695"),
        ({"method": "FQ Affine INT3","format": "W3A16","weight_bits": "3","activation_bits": "16","effective_bits": "4.00","mixed_precision": "0% outlier column"}, "87.5 5,228 51.0 8,658 46.8 12,011"),
    ],
    model="Qwen3-8B",
    protocol="Weight-only transfer, 16K",
)

coverage("Extracted Table 1 (p. 7), Table 3 (p. 8), Table 4 (p. 9), Table 5 (p. 9), Table 6 (p. 10), Table 7 (p. 11), Table 8 (p. 11). AIME, restoration, format comparisons and domain transfer. Curvature, entropy-shift diagnostics, decoding overhead and separate hardware measurements are omitted. Other tables, figures and appendix results remain outside this extraction.")
