# Q425 | MUSTAFAR: Promoting Unstructured Sparsity for KV Cache Pruning in LLM Inference

table(
    8, "Table 6",
    [
        {"benchmark": "LongBench / NtrvQA"},
        {"benchmark": "LongBench / HotpotQA"},
        {"benchmark": "LongBench / GovReport"},
        {"benchmark": "LongBench / TREC"},
        {"benchmark": "LongBench / Pcount"},
        {"benchmark": "LongBench / Lcc"},
    ],
    [
        ({"method": "Naive","kv_bits": "16"}, "23.39 46.39 29.91 74.50 4.50 57.11"),
        ({"method": "KIVI","kv_bits": "4","protocol": "Dense"}, "23.60 46.39 29.84 74.50 5.00 57.35"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.5 V0.0"}, "23.46 46.21 28.90 74.50 5.50 56.05"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.7 V0.0"}, "23.35 45.40 26.46 73.50 4.83 52.41"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.0 V0.5"}, "23.68 46.39 29.10 74.50 5.50 58.30"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.0 V0.7"}, "24.10 45.66 27.21 74.00 5.50 59.30"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.5 V0.5"}, "23.22 46.06 28.18 74.00 6.00 56.04"),
        ({"method": "Mustafar + KIVI","kv_bits": "4","protocol": "K0.7 V0.7"}, "23.74 45.50 23.57 70.50 6.25 54.12"),
        ({"method": "KIVI","kv_bits": "2","protocol": "Dense"}, "23.33 45.47 29.69 74.50 6.50 50.38"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.5 V0.0"}, "22.86 45.29 29.39 74.00 5.50 49.92"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.7 V0.0"}, "22.88 44.60 26.91 73.00 4.50 43.84"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.0 V0.5"}, "23.65 45.67 29.05 74.00 5.50 51.94"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.0 V0.7"}, "23.68 45.47 27.57 74.00 5.50 52.90"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.5 V0.5"}, "22.46 45.47 28.61 74.00 4.50 48.76"),
        ({"method": "Mustafar + KIVI","kv_bits": "2","protocol": "K0.7 V0.7"}, "22.72 45.18 23.84 71.00 5.12 45.68"),
    ],
    model="Llama-3-8B-Instruct",
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 6 (p. 8). Joint pruning and cache quantization with dense KIVI and 16-bit controls. Pruning-only, H2O and efficiency panels are excluded. Other tables, figures and appendix results remain outside this extraction.")
