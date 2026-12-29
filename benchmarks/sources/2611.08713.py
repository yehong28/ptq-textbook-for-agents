# arXiv | 2611.08713

table(
    10, "Table 2",
    [
        {"benchmark": "LCB","metric": "pass@1"},
        {"benchmark": "HMMT","metric": "avg@16"},
        {"benchmark": "AIME","metric": "avg@16"},
    ],
    [
        ({"method": "BF16","format": "BF16","model": "Qwen3-4B","kv_bits": "16"}, "36.57 51.25 63.13"),
        ({"method": "NVFP4","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-4B","kv_bits": "4","protocol": "NVFP4 KV"}, "23.71 31.88 50.00"),
        ({"method": "ResServe","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-4B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0"}, "28.86 37.92 58.75"),
        ({"method": "MXFP4","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-4B","kv_bits": "4","protocol": "NVFP4 KV"}, "10.57 14.58 28.13"),
        ({"method": "ResServe","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-4B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0.25"}, "20.86 33.96 50.83"),
        ({"method": "BF16","format": "BF16","model": "Qwen3-8B","kv_bits": "16"}, "45.14 55.83 68.33"),
        ({"method": "NVFP4","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-8B","kv_bits": "4","protocol": "NVFP4 KV"}, "24.29 43.13 56.25"),
        ({"method": "ResServe","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-8B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0"}, "35.14 48.96 61.04"),
        ({"method": "MXFP4","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-8B","kv_bits": "4","protocol": "NVFP4 KV"}, "12.00 22.08 36.88"),
        ({"method": "ResServe","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-8B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0.25"}, "27.14 40.63 55.21"),
        ({"method": "BF16","format": "BF16","model": "Qwen3-32B","kv_bits": "16"}, "51.14 64.38 75.63"),
        ({"method": "NVFP4","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-32B","kv_bits": "4","protocol": "NVFP4 KV"}, "42.29 55.21 71.46"),
        ({"method": "ResServe","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-32B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0"}, "46.29 61.67 71.25"),
        ({"method": "MXFP4","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-32B","kv_bits": "4","protocol": "NVFP4 KV"}, "31.43 45.83 57.71"),
        ({"method": "ResServe","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3-32B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0.25"}, "38.00 52.50 67.08"),
        ({"method": "BF16","format": "BF16","model": "Qwen3.8-27B","kv_bits": "16"}, "84.00 79.38 84.17"),
        ({"method": "NVFP4","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3.8-27B","kv_bits": "4","protocol": "NVFP4 KV"}, "79.43 80.83 88.75"),
        ({"method": "ResServe","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3.8-27B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0"}, "77.71 78.96 88.33"),
        ({"method": "MXFP4","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3.8-27B","kv_bits": "4","protocol": "NVFP4 KV"}, "70.86 66.25 72.92"),
        ({"method": "ResServe","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Qwen3.8-27B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0.25"}, "74.86 72.29 78.75"),
        ({"method": "BF16","format": "BF16","model": "Swift-27B","kv_bits": "16"}, "83.43 76.25 82.08"),
        ({"method": "NVFP4","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Swift-27B","kv_bits": "4","protocol": "NVFP4 KV"}, "76.57 75.42 81.46"),
        ({"method": "ResServe","format": "NVFP4","weight_bits": "4","activation_bits": "4","model": "Swift-27B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0"}, "77.71 78.33 85.42"),
        ({"method": "MXFP4","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Swift-27B","kv_bits": "4","protocol": "NVFP4 KV"}, "65.71 62.50 67.71"),
        ({"method": "ResServe","format": "MXFP4","weight_bits": "4","activation_bits": "4","model": "Swift-27B","kv_bits": "4","protocol": "NVFP4 KV, prefill ratio 0.25"}, "77.43 69.17 75.83"),
    ],
    direction="higher",
    unit="%",
)

coverage("Extracted Table 2 (p. 10). All system quality rows including the BF16 KV references. The HTTP latency table is excluded. Other tables, figures and appendix results remain outside this extraction.")
