# Q545 | DuoGPT: Training-free Dual Sparsity through Activation-aware Pruning in LLMs

table(
    10, "Table 4",
    [
        {"format": "FP16","weight_bits": "16"},
        {"format": "INT8","weight_bits": "8","group_size": "128","notes": "Weight-only uniform integer quantization with channel-wise RTN."},
        {"format": "INT4","weight_bits": "4","group_size": "128","notes": "Weight-only uniform integer quantization with channel-wise RTN."},
    ],
    [
        ({"model": "LLaMA-2-7B","method": "SparseGPT"}, "8.98 9.02 14.2"),
        ({"model": "LLaMA-2-7B","method": "DuoGPT"}, "8.58 8.58 13.8"),
        ({"model": "LLaMA-2-13B","method": "SparseGPT"}, "7.39 7.41 10.0"),
        ({"model": "LLaMA-2-13B","method": "DuoGPT"}, "7.17 7.18 9.39"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
    protocol="50% dual sparsity",
)

coverage("Extracted Table 4 (p. 10). All weight-precision comparisons are included. The GSM8K, pruning and ablation panels are outside this extraction. Other tables, figures and appendix results remain outside this extraction.")
