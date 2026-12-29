# arXiv | 2601.07878

table(
    9, "Table 1",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "BoolQ"},
        {"benchmark": "HS"},
        {"benchmark": "PIQA"},
        {"benchmark": "Wino"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Full Precision"}, "39.93 69.28 71.07 56.7 78.4 67.17 63.76"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "wikitext2","group_size": "64"}, "27.39 50.29 63.67 42.26 67.90 56.20 51.29"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "wikitext2","group_size": "64","notes": "nproj = 128, sw_w = 0.2"}, "27.22 49.75 63.24 43.90 68.88 59.27 52.04"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "64"}, "26.19 50.42 63.18 42.03 68.66 57.62 51.35"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "64","notes": "nproj = 128, sw_w = 0.2"}, "27.56 50.21 63.03 43.57 69.75 56.83 51.83"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128"}, "25.17 47.90 60.92 39.54 66.21 52.25 48.67"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128","notes": "nproj = 128, sw_w = 0.2"}, "26.88 49.11 63.42 41.91 68.17 56.91 51.07"),
        ({"method": "OmniQuant","format": "W3A16","weight_bits": "3","activation_bits": "16","calibration": "mixed"}, "35.32 62.63 64.46 51.81 74.54 64.80 58.93"),
        ({"method": "Proposed","format": "W3A16","weight_bits": "3","activation_bits": "16","calibration": "mixed","notes": "nproj = 256, sw_w = 0.2"}, "35.58 63.68 64.68 52.50 74.86 66.30 59.60"),
        ({"method": "OmniQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "wikitext2"}, "23.55 41.96 60.12 36.81 61.64 53.35 46.24"),
        ({"method": "Proposed","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "wikitext2","notes": "nproj = 256, sw_w = 0.1"}, "26.11 48.91 62.05 40.53 63.60 52.33 48.92"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLaMA-2-7B",
)

table(
    9, "Table 2",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "BoolQ"},
        {"benchmark": "HS"},
        {"benchmark": "PIQA"},
        {"benchmark": "Wino"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Full Precision"}, "45.56 73.27 69.02 59.70 78.73 69.53 65.97"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128"}, "29.10 60.06 62.57 45.72 70.29 56.27 54.00"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128","notes": "nproj = 256, sw_w = 0.1"}, "29.95 58.67 62.75 45.94 71.27 57.06 54.27"),
        ({"method": "OmniQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "wikitext2"}, "27.65 51.68 62.63 45.51 67.46 53.83 51.46"),
        ({"method": "Proposed","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "wikitext2","notes": "nproj = 1024, sw_w = 0.05"}, "29.01 54.67 63.94 46.41 66.70 53.42 52.36"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLaMA-2-13B",
)

table(
    9, "Table 3",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "BoolQ"},
        {"benchmark": "HS"},
        {"benchmark": "PIQA"},
        {"benchmark": "Wino"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Full Precision"}, "30.63 65.70 66.09 50.48 76.28 65.27 59.08"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "wikitext2","group_size": "128"}, "23.72 55.18 60.03 34.60 67.68 53.12 49.06"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "wikitext2","group_size": "128","notes": "nproj = 512, sw_w = 0.05"}, "24.06 55.30 61.16 36.08 68.28 54.14 49.84"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128"}, "23.12 55.18 62.11 39.43 68.50 54.62 50.49"),
        ({"method": "Proposed","format": "W2A16","weight_bits": "2","activation_bits": "16","calibration": "mixed","group_size": "128","notes": "nproj = 1024, sw_w = 0.05"}, "23.55 54.25 62.54 39.07 68.61 55.41 50.57"),
    ],
    metric="Accuracy",
    direction="higher",
    model="OPT-6.7B",
)

table(
    10, "Table 4",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "BoolQ"},
        {"benchmark": "HS"},
        {"benchmark": "PIQA"},
        {"benchmark": "Wino"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "TesseraQ (repr.)","format": "W2A16","weight_bits": "2","activation_bits": "16","model": "LLaMA-2-7B","group_size": "128"}, "35.70 70.10 41.10 50.30 75.00 59.20 55.23"),
        ({"method": "TesseraQ + SW (ours)","format": "W2A16","weight_bits": "2","activation_bits": "16","model": "LLaMA-2-7B","group_size": "128","notes": "nproj = 128, sw_w = 0.10"}, "36.10 70.55 41.07 50.85 74.89 59.80 55.54"),
        ({"method": "TesseraQ (repr.)","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaMA-2-7B","group_size": "128"}, "41.35 74.35 47.10 55.25 77.40 63.50 59.83"),
        ({"method": "TesseraQ + SW (ours)","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaMA-2-7B","group_size": "128","notes": "nproj = 256, sw_w = 0.10"}, "41.80 74.48 47.45 55.75 77.36 63.95 60.13"),
        ({"method": "TesseraQ (repr.) (5-task)","format": "W2A16","weight_bits": "2","activation_bits": "16","model": "LLaMA-3.1-8B","group_size": "128"}, "35.40 68.60 - 49.90 75.30 66.00 59.04"),
        ({"method": "TesseraQ + SW (ours) (5-task)","format": "W2A16","weight_bits": "2","activation_bits": "16","model": "LLaMA-3.1-8B","group_size": "128","notes": "nproj = 128, sw_w = 0.10"}, "35.55 68.85 - 50.00 75.55 66.05 59.20"),
        ({"method": "TesseraQ (repr.) (5-task)","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaMA-3.1-8B","group_size": "128"}, "47.10 79.10 - 57.50 79.00 72.60 67.06"),
        ({"method": "TesseraQ + SW (ours) (5-task)","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaMA-3.1-8B","group_size": "128","notes": "nproj = 256, sw_w = 0.10"}, "47.30 79.35 - 57.65 79.20 72.60 67.22"),
    ],
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 9), Table 3 (p. 9), Table 4 (p. 10). The OmniQuant comparisons include the projection count and SW loss weight for each proposed configuration. TesseraQ averages for LLaMA-3.1-8B cover five tasks because BoolQ is unavailable. Other tables, figures and appendix results remain outside this extraction.")
