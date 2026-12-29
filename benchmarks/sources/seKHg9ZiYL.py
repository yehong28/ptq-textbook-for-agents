# ICLR | seKHg9ZiYL

table(
    7, "Table 2",
    [
        {"method": "Frozen","kv_bits": "16"},
        {"method": "Frozen","kv_bits": "4"},
        {"method": "ByteKV","kv_bits": "4"},
    ],
    [
        ({"model": "Llama-3.1-8B","protocol": "KeyDiff, 10% budget"}, "61.2 81.0 82.6"),
        ({"model": "Llama-3.1-8B","protocol": "KeyDiff, 5% budget"}, "44.2 68.6 73.4"),
        ({"model": "Llama-3.1-8B","protocol": "KeyDiff, 3% budget"}, "26.5 62.5 68.1"),
        ({"model": "Llama-3.1-8B","protocol": "Expected Attention, 10% budget"}, "30.9 77.7 78.8"),
        ({"model": "Llama-3.1-8B","protocol": "Expected Attention, 5% budget"}, "15.2 56.1 65.2"),
        ({"model": "Llama-3.1-8B","protocol": "Expected Attention, 3% budget"}, "10.1 36.3 56.1"),
        ({"model": "Llama-3.1-8B","protocol": "LagKV, 10% budget"}, "37.3 78.9 80.9"),
        ({"model": "Llama-3.1-8B","protocol": "LagKV, 5% budget"}, "15.3 56.8 72.6"),
        ({"model": "Llama-3.1-8B","protocol": "LagKV, 3% budget"}, "10.0 41.1 64.3"),
        ({"model": "Llama-3.1-8B","protocol": "k-norm, 10% budget"}, "20.0 43.4 43.2"),
        ({"model": "Llama-3.1-8B","protocol": "k-norm, 5% budget"}, "7.5 28.2 31.6"),
        ({"model": "Llama-3.1-8B","protocol": "k-norm, 3% budget"}, "5.2 22.1 22.9"),
        ({"model": "Qwen3-8B","protocol": "KeyDiff, 10% budget"}, "48.2 76.0 78.6"),
        ({"model": "Qwen3-8B","protocol": "KeyDiff, 5% budget"}, "30.7 63.7 65.9"),
        ({"model": "Qwen3-8B","protocol": "KeyDiff, 3% budget"}, "20.3 52.9 57.8"),
        ({"model": "Qwen3-8B","protocol": "Expected Attention, 10% budget"}, "58.8 83.5 92.4"),
        ({"model": "Qwen3-8B","protocol": "Expected Attention, 5% budget"}, "39.7 66.7 79.5"),
        ({"model": "Qwen3-8B","protocol": "Expected Attention, 3% budget"}, "20.2 60.4 70.8"),
        ({"model": "Qwen3-8B","protocol": "LagKV, 10% budget"}, "34.9 75.4 86.5"),
        ({"model": "Qwen3-8B","protocol": "LagKV, 5% budget"}, "12.8 59.5 77.2"),
        ({"model": "Qwen3-8B","protocol": "LagKV, 3% budget"}, "8.2 42.5 66.3"),
        ({"model": "Qwen3-8B","protocol": "k-norm, 10% budget"}, "8.9 52.1 65.9"),
        ({"model": "Qwen3-8B","protocol": "k-norm, 5% budget"}, "5.8 18.1 46.7"),
        ({"model": "Qwen3-8B","protocol": "k-norm, 3% budget"}, "4.7 9.6 33.7"),
    ],
    benchmark="RULER-13",
    metric="Accuracy",
    direction="higher",
    notes="Adapted KeyDiff averages four seeds. Other adapted rows use one. Llama LagKV and k-norm carry full-cache caveats in the caption footnote.",
)

coverage("Extracted Table 2 (p. 7). Full within-selector results. Shorter control comparisons and supplemental variants are omitted. Other tables, figures and appendix results remain outside this extraction.")
