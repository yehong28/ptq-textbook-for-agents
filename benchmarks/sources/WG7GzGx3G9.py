# ICLR | WG7GzGx3G9

table(
    7, "Table 1",
    [
        {"model": "LLaMA 2-13B"},
        {"model": "LLaMA 2-70B"},
        {"model": "LLaMA 3-8B"},
        {"model": "LLaMA 3.1-8B"},
        {"model": "LLaMA 3-70B"},
        {"model": "LLaMA 3.1-70B"},
        {"model": "Mixtral"},
        {"model": "Mistral"},
        {"model": "Qwen 1.5-7B"},
        {"model": "Qwen 1.5-14B"},
    ],
    [
        ({"method": "FP16","format": "16-16","weight_bits": "16","activation_bits": "16","kv_bits": "16"}, "5.00 3.30 6.13 6.24 2.80 2.81 3.84 5.94 7.95 7.44"),
        ({"method": "RTN","format": "16-4","weight_bits": "16","activation_bits": "4","kv_bits": "16"}, "5e3 Nan 4e2 2e2 3e4 1e4 8e2 7e2 6e3 2e4"),
        ({"method": "SmoothQuant","format": "16-4","weight_bits": "16","activation_bits": "4","kv_bits": "16"}, "97.04 Nan 5e2 2e2 74.23 48.59 88.68 47.92 2e2 1e2"),
        ({"method": "RS","format": "16-4","weight_bits": "16","activation_bits": "4","kv_bits": "16"}, "6.40 4.52 11.44 9.71 11.31 7.27 5.72 7.39 10.95 9.74"),
        ({"method": "QuaRot","format": "16-4","weight_bits": "16","activation_bits": "4","kv_bits": "16"}, "5.24 3.72 7.77 7.81 1e2 5.67 4.68 6.29 9.07 8.18"),
        ({"method": "RRS","format": "16-4","weight_bits": "16","activation_bits": "4","kv_bits": "16"}, "5.22 3.74 7.55 7.60 6.32 5.03 4.50 6.21 8.91 8.16"),
        ({"method": "RTN","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "7e3 2e5 9e2 5e2 1e5 2e4 8e2 7e2 9e3 3e4"),
        ({"method": "SmoothQuant","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "34.50 1e2 8e2 4e2 5e2 2e2 3e2 76.25 3e2 1e2"),
        ({"method": "GPTQ","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "5e3 2e6 9e2 4e2 1e5 2e4 1e3 6e2 1e4 3e4"),
        ({"method": "RS","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "8.79 6.95 10.47 10.39 7e3 1e4 7.37 8.16 13.32 10.38"),
        ({"method": "QuaRot","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "5.39 3.85 8.38 8.38 57.33 6.26 4.80 6.38 9.34 8.32"),
        ({"method": "RRS","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "5.36 3.86 8.11 8.12 6.66 5.56 4.63 6.31 9.17 8.29"),
        ({"method": "RTN","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "7e3 2e5 1e3 6e2 1e5 2e4 9e2 7e2 1e4 2e4"),
        ({"method": "SmoothQuant","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "56.60 1e2 1e3 6e2 5e2 3e2 2e2 78.39 3e2 2e2"),
        ({"method": "GPTQ","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "5e3 1e6 1e3 5e2 1e5 2e4 1e3 6e2 1e4 3e4"),
        ({"method": "RS","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "9.15 7.08 11.52 11.19 8e3 1e4 7.98 8.64 13.97 10.62"),
        ({"method": "QuaRot","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "5.51 3.89 8.76 8.80 49.73 6.46 4.93 6.45 9.55 8.43"),
        ({"method": "RRS","format": "4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "5.45 3.89 8.42 8.49 6.87 5.69 4.74 6.35 9.37 8.35"),
    ],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
)

coverage("Extracted Table 1 (p. 7). The first scheme uses 16-bit weights, 4-bit activations and 16-bit KV. Accuracy, training-based comparisons and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
