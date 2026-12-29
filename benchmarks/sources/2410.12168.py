# arXiv | 2410.12168

table(
    10, "Table 1",
    [
        {"model": "LLaMA-7B"},
        {"model": "LLaMA-13B"},
        {"model": "LLaMA-30B"},
        {"model": "LLaMA-65B"},
        {"model": "LLaMA-2-7B"},
        {"model": "LLaMA-2-13B"},
        {"model": "LLaMA-2-70B"},
        {"model": "LLaMA-3-8B"},
        {"model": "LLaMA-3-70B"},
    ],
    [
        ({"method": "Full Precision","format": "FP16"}, "5.68 5.09 4.10 3.56 5.12 4.57 3.12 6.14 2.86"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "5.78 5.19 4.23 5.37 5.54 4.95 3.36 6.28 2.99"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "6.13 5.40 4.48 3.83 5.83 5.13 3.58 7.02 3.44"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "6.08 5.34 4.39 3.76 6.15 5.12 3.54 7.09 3.40"),
        ({"method": "Omniquant","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "5.86 5.21 4.25 3.71 5.74 5.02 3.47 6.81 3.29"),
        ({"method": "FMPQ","format": "W4Ax","weight_bits": "4"}, "5.88 5.29 4.27 3.78 5.71 5.10 3.48 6.88 3.36"),
        ({"method": "Omniquant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "11.26 10.87 10.33 9.17 14.26 12.30 9.93 14.27 9.75"),
        ({"method": "QoQ","format": "W4A8 KV4","kv_bits": "4","weight_bits": "4","activation_bits": "8"}, "5.93 5.28 4.34 3.83 5.75 5.12 3.52 6.89 3.38"),
        ({"method": "FMPQ","format": "W4AxKV4","kv_bits": "4","weight_bits": "4"}, "5.95 5.32 4.31 3.82 5.73 5.19 3.56 6.91 3.41"),
    ],
    benchmark="WikiText",
    metric="Perplexity",
    direction="lower",
)

table(
    10, "Table 2",
    [
        {"benchmark": "PIQA"},
        {"benchmark": "ARC-e"},
        {"benchmark": "ARC-c"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "Winogrande"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "Full Precision","format": "FP16","model": "LLaMA-3-8B"}, "79.9 80.1 50.4 60.2 72.8 68.6"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaMA-3-8B"}, "79.5 79.7 49.0 60.0 73.2 68.3"),
        ({"method": "Omniquant","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaMA-3-8B"}, "78.4 77.9 48.5 58.8 72.7 67.2"),
        ({"method": "QoQ","format": "W4A8 KV4","kv_bits": "4","weight_bits": "4","activation_bits": "8","model": "LLaMA-3-8B"}, "77.1 77.2 47.8 57.6 72.0 66.3"),
        ({"method": "FMPQ","format": "W4AxKV4","kv_bits": "4","weight_bits": "4","model": "LLaMA-3-8B"}, "77.5 76.7 47.5 58.9 72.1 66.5"),
        ({"method": "Full Precision","format": "FP16","model": "LLaMA-3-70B"}, "82.4 86.9 60.3 66.4 80.6 75.3"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaMA-3-70B"}, "82.2 86.9 60.2 66.3 80.7 75.3"),
        ({"method": "Omniquant","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaMA-3-70B"}, "82.7 86.3 59.0 65.7 80.9 74.9"),
        ({"method": "QoQ","format": "W4A8 KV4","kv_bits": "4","weight_bits": "4","activation_bits": "8","model": "LLaMA-3-70B"}, "81.4 85.7 58.4 64.9 79.9 74.0"),
        ({"method": "FMPQ","format": "W4AxKV4","kv_bits": "4","weight_bits": "4","model": "LLaMA-3-70B"}, "82.5 85.2 58.3 65.0 79.6 74.1"),
    ],
    metric="Accuracy",
    direction="higher",
    shots="0",
)

coverage("Extracted Table 1 (p. 10), Table 2 (p. 10). The variable activation setting remains Ax as printed. The individual task scores and reported average are retained separately. Other tables, figures and appendix results remain outside this extraction.")
