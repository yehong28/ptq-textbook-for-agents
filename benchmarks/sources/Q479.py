# Q479 | Training-Free Hashing-Based Attention via Binary Principal Components

table(
    5, "Table 1",
    [
        {"benchmark": "InfiniteBench En.Sum"},
        {"benchmark": "InfiniteBench En.QA"},
        {"benchmark": "InfiniteBench En.MC"},
        {"benchmark": "InfiniteBench En.Dia"},
        {"benchmark": "InfiniteBench Zh.QA"},
        {"benchmark": "InfiniteBench Math.F"},
        {"benchmark": "InfiniteBench R.PK"},
        {"benchmark": "InfiniteBench Avg."},
        {"benchmark": "LongBench v2 Easy"},
        {"benchmark": "LongBench v2 Hard"},
        {"benchmark": "LongBench v2 Short"},
        {"benchmark": "LongBench v2 Medium"},
        {"benchmark": "LongBench v2 Long"},
        {"benchmark": "LongBench v2 Avg."},
    ],
    [
        ({"method": "Full","protocol": "Token Full"}, "32.13 25.78 69.00 19.50 31.90 25.43 99.32 43.30 31.2 28.3 33.3 27.0 27.8 29.4"),
        ({"method": "PyramidKV","protocol": "Token 2K"}, "27.87 25.83 69.00 19.00 31.51 25.43 99.32 42.57 30.7 28.0 33.9 26.0 26.9 29.0"),
        ({"method": "Cake","protocol": "Token 2K"}, "28.58 25.52 69.00 18.00 30.80 25.43 99.32 42.38 31.8 28.6 33.9 27.4 27.8 29.8"),
        ({"method": "CompressKV","protocol": "Token 2K"}, "29.84 25.79 69.00 19.50 31.60 25.43 99.32 42.92 31.2 28.3 33.3 26.5 28.7 29.4"),
        ({"method": "Quest","protocol": "Token 2K"}, "17.63 24.61 69.43 18.50 31.29 25.43 99.32 40.89 28.1 26.0 31.1 24.7 24.1 26.8"),
        ({"method": "MagicPIG","protocol": "Token Default"}, "32.10 25.71 69.00 20.00 30.70 25.43 99.32 43.18 29.7 26.4 33.9 24.7 23.1 27.6"),
        ({"method": "BinaryPC","protocol": "Token 2%"}, "33.06 24.82 69.00 19.00 31.87 25.43 99.32 43.21 32.8 28.0 35.0 26.0 28.7 29.8"),
        ({"method": "BinaryPC","protocol": "Token 2K"}, "32.30 25.19 69.00 18.50 31.98 25.43 99.32 43.10 32.8 28.0 33.9 27.0 28.7 29.8"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 2%"}, "32.61 25.44 69.00 17.50 32.35 25.43 99.32 43.09 31.8 28.6 33.9 27.4 28.7 29.4"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 2K"}, "32.23 25.28 69.00 18.00 32.32 25.43 99.32 43.08 31.8 27.7 34.4 25.1 28.7 29.2"),
    ],
    metric="Task score",
    direction="higher",
    model="Llama-3.1-8B",
)

table(
    6, "Table 2",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "COQA"},
        {"benchmark": "MMLU"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "Full","protocol": "Token Full","model": "Llama-3-8B"}, "54.50 80.53 59.73 64.92"),
        ({"method": "Quest","protocol": "Token 64","model": "Llama-3-8B"}, "3.10 75.69 27.87 35.55"),
        ({"method": "MagicPIG","protocol": "Token Default","model": "Llama-3-8B"}, "40.40 76.77 52.21 56.46"),
        ({"method": "Spotlight","protocol": "Token 5%","model": "Llama-3-8B"}, "40.00 80.11 56.81 58.97"),
        ({"method": "BinaryPC","protocol": "Token 5%","model": "Llama-3-8B"}, "42.60 79.63 55.70 59.31"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 5%","model": "Llama-3-8B"}, "52.00 80.28 59.18 63.82"),
        ({"method": "Full","protocol": "Token Full","model": "Llama-3.1-8B"}, "73.80 78.82 65.60 72.74"),
        ({"method": "Quest","protocol": "Token 64","model": "Llama-3.1-8B"}, "12.00 71.82 25.78 36.53"),
        ({"method": "MagicPIG","protocol": "Token Default","model": "Llama-3.1-8B"}, "60.90 75.34 56.46 64.23"),
        ({"method": "BinaryPC","protocol": "Token 5%","model": "Llama-3.1-8B"}, "69.20 78.74 64.50 70.81"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 5%","model": "Llama-3.1-8B"}, "70.60 78.80 64.08 71.16"),
    ],
    metric="Task score",
    direction="higher",
)

table(
    7, "Table 4",
    [
        {"benchmark": "RULER","split": "8K"},
        {"benchmark": "RULER","split": "16K"},
        {"benchmark": "RULER","split": "32K"},
        {"benchmark": "RULER","split": "64K"},
        {"benchmark": "RULER","split": "128K"},
        {"benchmark": "RULER","split": "Avg."},
    ],
    [
        ({"method": "Full","protocol": "Token Full"}, "94.32 93.96 87.10 85.19 76.49 87.41"),
        ({"method": "TOPK","protocol": "Token 2%"}, "91.53 91.37 88.80 83.39 73.62 85.74"),
        ({"method": "PyramidKV","protocol": "Token 2K"}, "82.64 79.39 72.69 68.34 48.52 70.32"),
        ({"method": "Cake","protocol": "Token 2K"}, "91.48 85.37 78.14 72.28 61.61 77.78"),
        ({"method": "CompressKV","protocol": "Token 2K"}, "89.52 83.83 78.83 74.60 65.32 78.42"),
        ({"method": "Quest","protocol": "Token 2K"}, "92.36 90.52 83.10 78.45 65.39 81.96"),
        ({"method": "MagicPIG","protocol": "Token Default"}, "91.28 90.82 85.26 83.96 72.07 84.68"),
        ({"method": "BinaryPC","protocol": "Token 2%"}, "91.67 90.86 87.73 84.36 73.23 85.57"),
        ({"method": "BinaryPC","protocol": "Token 2K"}, "94.47 93.98 88.86 85.09 72.89 87.06"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 2%"}, "90.56 91.15 87.36 84.14 73.27 85.29"),
        ({"method": "BinaryPC w/ OPC","protocol": "Token 2K"}, "94.17 93.88 89.55 84.77 72.56 86.99"),
    ],
    metric="Task score",
    direction="higher",
    model="Llama-3.1-8B-Instruct",
)

coverage("Extracted Table 1 (p. 5), Table 2 (p. 6), Table 4 (p. 7). The token budget is separate from hash precision. Additional LongBench results and ablations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
