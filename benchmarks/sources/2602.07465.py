# arXiv | 2602.07465

table(
    2, "Table 1",
    [
        {"model": "Qwen3-4B-IT","weight_bits": "4"},
        {"model": "Qwen3-4B-IT","weight_bits": "3"},
        {"model": "Qwen3-4B-IT","weight_bits": "2","group_size": "128"},
        {"model": "Gemma3-4B-IT","weight_bits": "4"},
        {"model": "Gemma3-4B-IT","weight_bits": "3"},
        {"model": "Gemma3-4B-IT","weight_bits": "2","group_size": "128"},
        {"model": "LLaMA3.2-3B-IT","weight_bits": "4"},
        {"model": "LLaMA3.2-3B-IT","weight_bits": "3"},
        {"model": "LLaMA3.2-3B-IT","weight_bits": "2","group_size": "128"},
    ],
    [
        ({"method": "GPTQ"}, "55.01±0.60 41.99±0.27 43.23±0.64 50.94±0.46 43.38±0.62 38.66±0.14 33.20±0.07 33.61±0.46 37.97±0.60"),
        ({"method": "GPTQ + MaCa"}, "56.08±0.15 46.28±0.15 45.51±0.62 51.95±0.59 44.79±0.75 39.26±0.27 33.26±0.15 33.58±0.25 39.83±0.37"),
        ({"method": "GPTAQ"}, "55.39±0.86 43.30±0.47 34.15±0.31 54.50±0.98 44.31±0.95 38.91±0.09 43.04±0.41 36.43±0.41 38.59±0.52"),
        ({"method": "GPTAQ + MaCa"}, "57.21±0.30 51.24±0.11 39.70±0.93 54.97±1.28 46.20±2.70 38.94±0.21 45.75±0.56 39.22±0.96 39.04±1.45"),
    ],
    benchmark="Eight-task average",
    metric="Accuracy",
    direction="higher",
    shots="0",
    unit="%",
)

table(
    2, "Table 1",
    [
        {"model": "Qwen3-8B-IT","weight_bits": "4"},
        {"model": "Qwen3-8B-IT","weight_bits": "3"},
        {"model": "Qwen3-8B-IT","weight_bits": "2","group_size": "128"},
        {"model": "Gemma3-12B-IT","weight_bits": "4"},
        {"model": "Gemma3-12B-IT","weight_bits": "3"},
        {"model": "Gemma3-12B-IT","weight_bits": "2","group_size": "128"},
        {"model": "LLaMA3.1-8B-IT","weight_bits": "4"},
        {"model": "LLaMA3.1-8B-IT","weight_bits": "3"},
        {"model": "LLaMA3.1-8B-IT","weight_bits": "2","group_size": "128"},
    ],
    [
        ({"method": "GPTQ"}, "58.40±0.26 43.96±0.98 40.62±0.09 57.08±1.60 47.46±3.10 38.33±0.91 35.16±0.14 34.65±0.33 41.28±0.19"),
        ({"method": "GPTQ + MaCa"}, "60.96±0.34 49.80±1.30 49.39±1.89 58.84±0.53 51.21±1.06 38.64±0.48 35.31±0.42 35.80±0.93 44.52±1.04"),
        ({"method": "GPTAQ"}, "60.92±0.32 47.21±1.45 43.02±1.00 59.88±1.47 52.06±2.95 38.96±0.77 52.06±0.31 41.97±0.17 41.67±1.31"),
        ({"method": "GPTAQ + MaCa"}, "61.89±0.41 55.88±1.00 44.61±1.38 61.43±0.18 54.81±0.56 40.78±1.42 54.11±0.83 46.57±0.57 42.35±0.62"),
    ],
    benchmark="Eight-task average",
    metric="Accuracy",
    direction="higher",
    shots="0",
    unit="%",
)

table(
    3, "Table 2",
    [
        {"model": "Qwen3-4B-IT"},
        {"model": "Gemma3-4B-IT"},
        {"model": "LLaMA3.2-3B-IT"},
    ],
    [
        ({"method": "GPTQ"}, "6.07±1.27 8.29±0.52 0.14±0.06"),
        ({"method": "GPTQ + MaCa"}, "8.31±1.06 9.49±0.36 0.14±0.13"),
        ({"method": "GPTAQ"}, "10.81±0.22 9.71±0.32 3.64±0.02"),
        ({"method": "GPTAQ + MaCa"}, "11.12±1.62 9.72±0.47 3.84±0.18"),
    ],
    benchmark="LongBench",
    metric="Overall score",
    direction="higher",
    weight_bits="4",
)

coverage("Extracted Table 1 (p. 2), Table 2 (p. 3). Both tables retain means and standard deviations from three seeds. Table 2 gains relative to the parent quantizers are omitted, as is the aggregation ablation. Other tables, figures and appendix results remain outside this extraction.")
