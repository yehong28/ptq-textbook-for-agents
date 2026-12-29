# Q546 | Týr-the-Pruner: Structural Pruning LLMs via Global Sparsity Distribution Optimization

table(
    6, "Table 1",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower","split": "test","protocol": "Sequence length 4096"},
        {"benchmark": "Average Downstream Accuracy","metric": "Accuracy","direction": "higher","unit": "%"},
    ],
    [
        ({"method": "N/A (0% sparsity)"}, "5.84 64.77"),
    ],
    model="Llama-3.1-8B",
    notes="Original model. Table 1 averages eight downstream tasks including five-shot MMLU.",
)

table(
    9, "Table 7",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower","split": "test","protocol": "Sequence length 4096"},
        {"benchmark": "Arc-C","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "Arc-E","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "OBQA","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","unit": "%","shots": "5"},
        {"benchmark": "AVG","metric": "Accuracy","direction": "higher","unit": "%"},
    ],
    [
        ({"method": "Týr-the-Pruner","format": "FP16","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (100%)."}, "30.89 31.83 65.36 66.64 39.99 24.80 58.12 61.80 33.76 47.79"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (%99.1)."}, "34.79 31.06 64.65 66.09 39.34 24.60 60.77 60.77 31.43 47.34"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (%99.6)."}, "31.31 31.23 64.94 65.50 40.18 25.80 58.84 61.80 32.45 47.59"),
        ({"method": "RTN","format": "FP8E4M3","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (%99.5)."}, "31.05 31.31 65.28 66.45 40.17 24.60 58.84 61.48 32.28 47.55"),
        ({"method": "SparseGPT [9] @ 50%","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (%93.3)."}, "47.05 27.99 59.39 65.32 37.38 23.60 53.07 61.48 28.32 44.57"),
        ({"method": "ALPS [25] @ M4N2","notes": "Applied to Týr-the-Pruner at 50% structural pruning. Printed AVG annotation (%87.3)."}, "70.22 23.04 53.62 63.43 34.22 21.40 52.71 58.17 27.34 41.74"),
    ],
    model="Llama-3.1-8B",
)

coverage("Extracted Table 1 (p. 6), Table 7 (p. 9). Section 3.4 includes all six post-pruning controls and variants. Table 1 contributes the unpruned model for comparison. The remaining sparsity-only results are outside this extraction. Other tables, figures and appendix results remain outside this extraction.")
