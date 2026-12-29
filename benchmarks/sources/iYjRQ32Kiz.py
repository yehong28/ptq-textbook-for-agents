# ICLR | iYjRQ32Kiz

table(
    8, "Table 1",
    [
        {"benchmark": "MATH500"},
        {"benchmark": "AIME-120"},
        {"benchmark": "GSM8K"},
        {"benchmark": "GPQA-Diamond"},
        {"benchmark": "LiveCodeBench"},
        {"benchmark": "Avg."},
    ],
    [
        ({"model": "DeepSeek-R1-Distill-Qwen-1.5B","method": "BF16"}, "84.7 23.3 84.5 36.2 16.4 49.0"),
        ({"method": "QuaRot","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "1.4 0.0 0.9 12.0 0.0 2.9"),
        ({"method": "FlatQuant","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "66.1 8.6 76.8 32.0 7.5 38.2"),
        ({"method": "RECAP","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "79.4 18.3 79.9 32.8 12.1 44.5"),
        ({"method": "QuaRot","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "0.6 0.0 0.7 22.2 0.0 4.7"),
        ({"method": "FlatQuant","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "67.1 9.6 80.4 32.8 7.8 39.5"),
        ({"method": "RECAP","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "82.1 22.1 80.9 34.3 11.9 46.3"),
        ({"model": "DeepSeek-R1-Distill-Qwen-7B","method": "BF16"}, "93.9 46.1 91.2 51.0 36.7 63.8"),
        ({"method": "QuaRot","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "1.4 0.0 0.4 24.6 0.0 5.3"),
        ({"method": "FlatQuant","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "84.1 26.1 90.9 46.6 12.4 52.0"),
        ({"method": "RECAP","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "91.0 34.7 90.9 48.7 18.8 56.8"),
        ({"method": "QuaRot","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "1.0 0.0 0.6 22.4 0.0 4.8"),
        ({"method": "FlatQuant","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "88.4 35.8 90.0 48.0 23.1 57.1"),
        ({"method": "RECAP","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "DeepSeek-R1-Distill-Qwen-7B"}, "93.0 43.3 90.1 50.0 26.9 60.7"),
        ({"model": "Qwen3-4B","method": "BF16"}, "95.3 58.9 94.5 56.1 48.4 70.6"),
        ({"method": "QuaRot","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-4B"}, "89.8 29.2 91.8 45.5 23.1 55.9"),
        ({"method": "FlatQuant","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-4B"}, "89.9 32.8 92.1 47.5 29.1 58.3"),
        ({"method": "RECAP","format": "W4A4KV4","weight_bits": "4","activation_bits": "4","kv_bits": "4","model": "Qwen3-4B"}, "94.2 48.6 92.8 49.0 37.4 64.4"),
        ({"method": "QuaRot","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "Qwen3-4B"}, "95.0 56.7 93.5 43.4 42.5 66.2"),
        ({"method": "FlatQuant","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "Qwen3-4B"}, "94.4 57.5 92.8 50.0 45.5 68.0"),
        ({"method": "RECAP","format": "W4A8KV4","weight_bits": "4","activation_bits": "8","kv_bits": "4","model": "Qwen3-4B"}, "95.2 58.3 93.5 50.5 47.8 69.1"),
    ],
    metric="Score",
    direction="higher",
    unit="%",
)

coverage("Extracted Table 1 (p. 8). The repeated BF16 reference is recorded once per model. Prefix and objective ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
