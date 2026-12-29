# arXiv | 2612.38796

table(
    3, "Table 2",
    [
        {"model": "Qwen2.5-1.5B"},
        {"model": "Qwen2.5-7B"},
        {"model": "Mistral-7B"},
    ],
    [
        ({"method": "BF16"}, "63 84 40"),
        ({"method": "Simple symmetric 4-bit","kv_bits": "4","group_size": "32"}, "0 0 39"),
        ({"method": "Symmetric, channel K and V","kv_bits": "4","group_size": "32"}, "3 0 36"),
        ({"method": "Asymmetric, channel K and V","kv_bits": "4","group_size": "32"}, "1 0 37"),
        ({"method": "Symmetric, token K, channel V","kv_bits": "4","group_size": "32"}, "0 4 38"),
        ({"method": "Asymmetric, token K, channel V","kv_bits": "4","group_size": "32"}, "67 82 39"),
        ({"method": "Asymmetric, window 32","kv_bits": "4","group_size": "32"}, "66 79 41"),
        ({"method": "Asymmetric, window 128","kv_bits": "4","group_size": "32"}, "70 81 45"),
        ({"method": "Asymmetric, 128, delayed","kv_bits": "4","group_size": "32"}, "69 84 46"),
        ({"method": "Packed KIVI, window 128","kv_bits": "4","group_size": "32"}, "69 84 46"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
)

table(
    4, "Table 5",
    [
        {"protocol": "All K and V"},
        {"protocol": "Keys of layers ≥1"},
        {"protocol": "All values"},
        {"protocol": "All but layer-0 K"},
        {"protocol": "Layer-0 keys only"},
    ],
    [
        ({"method": "E4M3"}, "6 69 65 64 3"),
        ({"method": "E5M2"}, "0 62 71 54 4"),
        ({"method": "4-bit integer"}, "0 17 60 17 0"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Qwen2.5-1.5B",
)

table(
    4, "Table 5",
    [
        {},
    ],
    [
        ({"method": "BF16"}, "63"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Qwen2.5-1.5B",
)

table(
    7, "Table 9",
    [
        {"method": "Clean"},
        {"method": "E4"},
        {"method": "Fix"},
        {"method": "Rand"},
    ],
    [
        ({"model": "Qwen2.5-1.5B","notes": "Mean removed prompt error energy 7.23%. Rand is the mean of three draws."}, "71 3 70 5.0"),
        ({"model": "Qwen2.5-3B","notes": "Mean removed prompt error energy 7.79%. Rand is the mean of three draws."}, "79 69 80 75.0"),
        ({"model": "Qwen2.5-7B","notes": "Mean removed prompt error energy 5.44%. Rand is the mean of three draws."}, "84 6 89 5.3"),
        ({"model": "Qwen2.5-14B","notes": "Mean removed prompt error energy 10.71%. Rand is the mean of three draws."}, "86 84 84 83.3"),
        ({"model": "Phi-3-mini","notes": "Mean removed prompt error energy 3.25%. Rand is the mean of three draws."}, "77 77 76 76.0"),
        ({"model": "OLMo2-7B","notes": "Mean removed prompt error energy 46.87%. Rand is the mean of three draws."}, "69 66 65 66.0"),
        ({"model": "Llama-3.1-8B","notes": "Mean removed prompt error energy 3.60%. Rand is the mean of three draws."}, "76 73 72 73.3"),
        ({"model": "Gemma2-9B","notes": "Mean removed prompt error energy 15.73%. Rand is the mean of three draws."}, "80 80 80 80.0"),
        ({"model": "DeepSeek-LLM-7B","notes": "Mean removed prompt error energy 3.64%. Rand is the mean of three draws."}, "68 66 66 66.7"),
        ({"model": "Mistral-7B","notes": "Mean removed prompt error energy 4.51%. Rand is the mean of three draws."}, "44 40 42 39.3"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    protocol="FP32 first-layer attention, only layer-0 keys rounded",
)

table(
    7, "Table 10",
    [
        {},
    ],
    [
        ({"method": "BF16","protocol": "Reference"}, "84"),
        ({"method": "Raw keys","protocol": "Unit scale"}, "3"),
        ({"method": "Mean center","protocol": "Unit scale"}, "80"),
        ({"method": "Random center of equal norm","protocol": "Unit scale"}, "4"),
        ({"method": "Raw keys","protocol": "Calculated scale"}, "0"),
        ({"method": "Mean center, raw-key scale","protocol": "Calculated scale"}, "82"),
        ({"method": "Mean center, residual scale","protocol": "Calculated scale"}, "83"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Qwen2.5-7B",
    notes="Only layer-0 keys rounded.",
)

table(
    8, "Table 11",
    [
        {"method": "BF16"},
        {"method": "Prompt keys"},
        {"method": "Generated keys"},
        {"method": "Both"},
    ],
    [
        ({"model": "Qwen2.5-1.5B"}, "77 31 4 5"),
        ({"model": "Qwen2.5-3B"}, "89 75 85 75"),
        ({"model": "Qwen2.5-7B"}, "91 18 10 7"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    protocol="Only layer-0 keys rounded, 100 further questions",
)

table(
    8, "Table 12",
    [
        {"model": "Qwen2.5-7B"},
        {"model": "Qwen2.5-3B"},
        {"model": "Phi-3-mini"},
    ],
    [
        ({"method": "BF16"}, "175 161 157"),
        ({"method": "Full FP8"}, "9 144 153"),
        ({"method": "KeepL0"}, "169 159 157"),
        ({"method": "Middle layer"}, "8 136 149"),
        ({"method": "Last layer"}, "8 145 151"),
        ({"method": "Random layers, mean"}, "8.2 142.2 153.2"),
        ({"method": "Functional calibration","notes": "Selected layer indices by model (0), (0), (7)."}, "169 159 148"),
        ({"method": "Reconstruction calibration","notes": "Selected layer indices by model (27), (0), (4)."}, "8 159 154"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 200",
    direction="higher",
    split="Unseen questions",
)

table(
    10, "Table 13",
    [
        {"metric": "Bytes per token","unit": "bytes","direction": "lower"},
        {"metric": "Token slots","unit": "slots"},
        {"metric": "Correct answers"},
    ],
    [
        ({"method": "BF16"}, "57,344 149,776 82"),
        ({"method": "Full FP8"}, "28,672 299,568 4"),
        ({"method": "KeepL0"}, "29,184 294,320 85"),
        ({"method": "KeepL0-KV"}, "29,696 289,232 82"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Qwen2.5-7B",
    evaluator="vLLM",
    protocol="8 GiB",
)

table(
    11, "Table 17",
    [
        {"model": "R1-1.5B","protocol": "Output limit 4,096","benchmark": "MATH-500","split": "First 200","unit": "out of 200"},
        {"model": "R1-1.5B","protocol": "Output limit 8,192","benchmark": "MATH-500","split": "First 200","unit": "out of 200"},
        {"model": "R1-7B","protocol": "Output limit 4,096","benchmark": "MATH-500","split": "First 200","unit": "out of 200"},
        {"model": "R1-7B","protocol": "Output limit 8,192","benchmark": "MATH-500","split": "First 200","unit": "out of 200"},
        {"model": "Qwen2.5-7B","protocol": "Output limit 512, 23 GiB"},
    ],
    [
        ({"method": "BF16"}, "121 136 143 167 81"),
        ({"method": "Full FP8"}, "0 0 0 0 4"),
        ({"method": "Fixed bias"}, "96 97 131 134 86"),
        ({"method": "Prompt mean"}, "89 91 137 139 84"),
        ({"method": "Rotated bias"}, "120 138 140 166 84"),
        ({"method": "KeepL0"}, "121 136 142 163 82"),
        ({"method": "KeepL0-KV"}, "124 134 139 162 86"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
)

table(
    11, "Table 18",
    [
        {"method": "BF16"},
        {"format": "E4M3","method": "Full quantization"},
        {"format": "E4M3","method": "KeepL0"},
        {"format": "E5M2","method": "Full quantization"},
        {"format": "E5M2","method": "KeepL0"},
        {"format": "4-bit integer","method": "Full quantization"},
        {"format": "4-bit integer","method": "KeepL0"},
    ],
    [
        ({"model": "Qwen2.5-7B"}, "84 2 84 3 86 0 80"),
        ({"model": "OLMo2-7B"}, "70 64 67 59 67 66 62"),
        ({"model": "Gemma2-9B"}, "82 82 82 84 80 82 79"),
        ({"model": "Llama-3.1-8B"}, "74 75 71 77 76 76 76"),
        ({"model": "Mistral-7B"}, "40 38 39 42 43 39 41"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
)

table(
    11, "Table 19",
    [
        {"metric": "Relative bytes","unit": "%","direction": "lower"},
        {"metric": "Correct answers"},
    ],
    [
        ({"method": "Full FP8","protocol": "FP8 path"}, "50.00 2"),
        ({"method": "KIVI-4","protocol": "Grouped kernels"}, "51.18 84"),
        ({"method": "KeepL0","protocol": "Wider layer-0 page"}, "50.89 84"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Qwen2.5-7B",
)

table(
    11, "Table 20",
    [
        {"metric": "Correct answers","unit": "out of 1,319"},
        {"metric": "Accuracy","unit": "%"},
    ],
    [
        ({"method": "BF16"}, "567 42.99"),
        ({"method": "Token-wise 4-bit"}, "536 40.64"),
        ({"method": "Token-wise 2-bit"}, "34 2.58"),
        ({"method": "2-bit with layer-0 keys in BF16"}, "44 3.34"),
        ({"method": "2-bit with middle-layer keys in BF16"}, "37 2.81"),
        ({"method": "KIVI-2"}, "544 41.24"),
    ],
    benchmark="GSM8K",
    metric="Correct answers",
    unit="out of 100",
    direction="higher",
    model="Mistral-7B",
    split="All 1,319 questions",
)

coverage("Extracted Table 2 (p. 3), Table 5 (p. 4), Table 9 (p. 7), Table 10 (p. 7), Table 11 (p. 8), Table 12 (p. 8), Table 13 (p. 10), Table 17 (p. 11), Table 18 (p. 11), Table 19 (p. 11), Table 20 (p. 11). Accuracy panels separate layer interventions, output limits and test subsets. Memory-only, throughput, error diagnostics and policy transition counts are omitted. Other tables, figures and appendix results remain outside this extraction.")
