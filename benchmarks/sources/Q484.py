# Q484 | NestedFP: High-Performance, Memory-Efficient Dual-Precision Floating Point Support for LLMs

table(
    3, "Table 1",
    [
        {"model": "Llama 3.1 8B","method": "FP16"},
        {"model": "Llama 3.1 8B","method": "FP8"},
        {"model": "Mistral Nemo","method": "FP16"},
        {"model": "Mistral Nemo","method": "FP8"},
        {"model": "Phi-4","method": "FP16"},
        {"model": "Phi-4","method": "FP8"},
        {"model": "Mistral Small","method": "FP16"},
        {"model": "Mistral Small","method": "FP8"},
    ],
    [
        ({"benchmark": "Minerva Math"}, "18.2 17.6 17.2 16.5 42.7 42.9 35.4 34.2"),
        ({"benchmark": "MMLU Pro"}, "33.3 32.8 35.4 35.3 53.1 52.7 54.3 53.6"),
        ({"benchmark": "BBH"}, "39.5 38.6 41.6 40.6 27.5 27.1 52.4 50.8"),
    ],
    metric="Accuracy",
    direction="higher",
)

table(
    8, "Table 2",
    [
        {"method": "FP8(B) baseline","benchmark": "Minerva Math"},
        {"method": "FP8(N) NestedFP","benchmark": "Minerva Math"},
        {"method": "FP8(B) baseline","benchmark": "MMLU Pro"},
        {"method": "FP8(N) NestedFP","benchmark": "MMLU Pro"},
        {"method": "FP8(B) baseline","benchmark": "BBH"},
        {"method": "FP8(N) NestedFP","benchmark": "BBH"},
    ],
    [
        ({"model": "Llama 3.1 8B"}, "17.6 17.2 32.8 33.2 38.6 39.0"),
        ({"model": "Mistral Nemo 12B"}, "16.5 16.4 35.3 34.7 40.6 40.0"),
        ({"model": "Phi-4 14B"}, "42.9 42.9 52.7 53.3 27.1 28.7"),
        ({"model": "Mistral Small 24B"}, "34.2 35.2 53.6 53.7 50.8 51.1"),
        ({"model": "Llama 3.1 70B"}, "35.7 34.6 48.1 47.4 49.1 49.7"),
        ({"model": "DeepSeek-R1-Distill-Llama 70B"}, "46.0 45.5 49.2 49.4 53.2 53.4"),
    ],
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 1 (p. 3), Table 2 (p. 8). Both quality comparisons. Reported deltas and latency-dependent service levels are omitted. Other tables, figures and appendix results remain outside this extraction.")
