# Q517 | SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot

table(
    6, "Table 1",
    [
        {"model": "OPT-125M"},
        {"model": "OPT-350M"},
        {"model": "OPT-1.3B"},
    ],
    [
        ({"method": "Dense","protocol": "Dense"}, "27.66 22.00 14.62"),
        ({"method": "Magnitude","protocol": "Sparsity 50%"}, "193. 97.80 1.7e4"),
        ({"method": "AdaPrune","protocol": "Sparsity 50%"}, "58.66 48.46 32.52"),
        ({"method": "SparseGPT","protocol": "Sparsity 50%"}, "36.85 31.58 17.46"),
    ],
    benchmark="raw-WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    6, "Table 1",
    [
        {"model": "OPT-2.7B"},
        {"model": "OPT-6.7B"},
        {"model": "OPT-13B"},
        {"model": "OPT-30B"},
        {"model": "OPT-66B"},
        {"model": "OPT-175B"},
    ],
    [
        ({"method": "Dense","protocol": "Sparsity 0%"}, "12.47 10.86 10.13 9.56 9.34 8.35"),
        ({"method": "Magnitude","protocol": "Sparsity 50%"}, "265. 969. 1.2e4 168. 4.2e3 4.3e4"),
        ({"method": "SparseGPT","protocol": "Sparsity 50%"}, "13.48 11.55 11.17 9.79 9.32 8.21"),
        ({"method": "SparseGPT","protocol": "Sparsity 4:8"}, "14.98 12.56 11.77 10.30 9.65 8.45"),
        ({"method": "SparseGPT","protocol": "Sparsity 2:4"}, "17.18 14.20 12.96 10.90 10.09 8.74"),
    ],
    benchmark="raw-WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    8, "Table 2",
    [
        {"benchmark": "Lamb."},
        {"benchmark": "PIQA"},
        {"benchmark": "ARC-e"},
        {"benchmark": "ARC-c"},
        {"benchmark": "Story."},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "Dense","protocol": "Sparsity 0%"}, "75.59 81.07 71.04 43.94 79.82 70.29"),
        ({"method": "Magnitude","protocol": "Sparsity 50%"}, "00.02 54.73 28.03 25.60 47.10 31.10"),
        ({"method": "SparseGPT","protocol": "Sparsity 50%"}, "78.47 80.63 70.45 43.94 79.12 70.52"),
        ({"method": "SparseGPT","protocol": "Sparsity 4:8"}, "80.30 79.54 68.85 41.30 78.10 69.62"),
        ({"method": "SparseGPT","protocol": "Sparsity 2:4"}, "80.92 79.54 68.77 39.25 77.08 69.11"),
    ],
    metric="Accuracy",
    direction="higher",
    model="OPT-175B",
    shots="0",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 8). This covers sparsity results, including scientific notation as printed. Joint quantization results shown as curves are omitted. Other tables, figures and appendix results remain outside this extraction.")
