# ICLR | UkH0vfqnDF

table(
    8, "Table 1",
    [
        {"split": "Qasper QA"},
        {"split": "Hotpot QA"},
        {"split": "GovReport"},
        {"split": "MultiNews"},
        {"split": "Trec"},
        {"split": "TriviaQA"},
        {"split": "Passage Retrieval"},
        {"split": "RepoBench-P"},
        {"split": "Avg."},
    ],
    [
        ({"method": "16bit","kv_bits": "16","model": "Llama-3.1-8B"}, "13.76 11.86 29.88 5.89 72.67 90.15 43.57 65.78 41.70"),
        ({"method": "QuaRot","kv_bits": "2","model": "Llama-3.1-8B","group_size": "32"}, "13.73 9.24 18.23 1.75 73.00 89.68 42.46 55.46 37.94"),
        ({"method": "RotateKV","kv_bits": "2","model": "Llama-3.1-8B","group_size": "32"}, "13.13 10.97 17.82 1.28 72.33 90.56 38.83 58.95 37.98"),
        ({"method": "KIVI","kv_bits": "2","model": "Llama-3.1-8B","group_size": "32"}, "14.66 10.71 24.41 2.70 73.00 89.83 38.95 64.42 39.84"),
        ({"method": "OTT","kv_bits": "2","model": "Llama-3.1-8B","group_size": "32"}, "13.27 10.70 29.45 4.65 73.00 90.02 39.39 65.45 40.74"),
        ({"method": "TurboQuant+","kv_bits": "2.5","model": "Llama-3.1-8B"}, "13.85 10.04 26.60 3.18 72.33 89.91 41.51 62.82 40.03"),
        ({"method": "OScaR (ours)","kv_bits": "2","model": "Llama-3.1-8B","group_size": "32"}, "13.68 11.61 29.45 5.68 73.33 90.41 44.46 65.39 41.75"),
        ({"method": "16bit","kv_bits": "16","model": "Qwen3-8B"}, "13.10 10.27 29.56 21.96 71.33 91.95 95.81 62.47 49.56"),
        ({"method": "QuaRot","kv_bits": "2","model": "Qwen3-8B","group_size": "32"}, "11.70 7.47 20.13 15.01 33.00 89.52 91.33 52.88 40.13"),
        ({"method": "RotateKV","kv_bits": "2","model": "Qwen3-8B","group_size": "32"}, "12.74 6.78 14.11 10.59 71.00 88.81 91.57 48.00 42.95"),
        ({"method": "KIVI","kv_bits": "2","model": "Qwen3-8B","group_size": "32"}, "11.86 9.03 28.12 21.58 71.00 91.09 91.92 58.96 47.95"),
        ({"method": "OTT","kv_bits": "2","model": "Qwen3-8B","group_size": "32"}, "11.86 9.26 28.56 21.82 71.00 91.36 92.39 59.41 48.21"),
        ({"method": "TurboQuant+","kv_bits": "2.5","model": "Qwen3-8B"}, "12.53 8.35 28.47 21.66 71.33 90.95 88.92 58.23 47.56"),
        ({"method": "OScaR (ours)","kv_bits": "2","model": "Qwen3-8B","group_size": "32"}, "12.35 9.94 28.33 21.46 72.00 91.46 92.78 61.57 48.74"),
    ],
    benchmark="LongBench-E",
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 1 (p. 8). TurboQuant+ uses 2.5 bits. The caption specifies INT2 at group size 32 for the remaining quantized methods. The reported mean is a separate column. Other tables, figures and appendix results remain outside this extraction.")
