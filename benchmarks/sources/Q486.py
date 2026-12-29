# Q486 | DP-LLM: Runtime Model Adaptation with Dynamic Layer-wise Precision Assignment

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText2","protocol": "Target precision 3.25 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 3.50 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 3.75 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 4.00 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 4.25 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 4.50 bits"},
        {"benchmark": "WikiText2","protocol": "Target precision 4.75 bits"},
        {"benchmark": "C4","protocol": "Target precision 3.25 bits"},
        {"benchmark": "C4","protocol": "Target precision 3.50 bits"},
        {"benchmark": "C4","protocol": "Target precision 3.75 bits"},
        {"benchmark": "C4","protocol": "Target precision 4.00 bits"},
        {"benchmark": "C4","protocol": "Target precision 4.25 bits"},
        {"benchmark": "C4","protocol": "Target precision 4.50 bits"},
        {"benchmark": "C4","protocol": "Target precision 4.75 bits"},
    ],
    [
        ({"method": "LLM-MQ","model": "Llama-3-8B"}, "7.62 7.38 7.21 7.07 6.94 6.83 6.73 12.01 11.66 11.42 11.21 10.97 10.78 10.66"),
        ({"method": "HAWQ-V2","model": "Llama-3-8B"}, "7.47 7.21 7.01 6.83 6.67 6.56 6.44 11.77 11.41 11.09 10.76 10.45 10.28 10.06"),
        ({"method": "DP-LLM","model": "Llama-3-8B"}, "7.35 7.00 6.77 6.59 6.49 6.41 6.37 11.57 11.03 10.65 10.25 10.10 9.97 9.89"),
        ({"method": "LLM-MQ","model": "Phi-3-Medium (14B)"}, "5.26 5.17 5.09 5.04 4.87 4.74 4.56 9.57 9.49 9.45 9.40 9.34 9.22 9.09"),
        ({"method": "HAWQ-V2","model": "Phi-3-Medium (14B)"}, "5.18 5.06 4.94 4.83 4.72 4.57 4.47 9.45 9.38 9.28 9.21 9.13 9.05 9.00"),
        ({"method": "DP-LLM","model": "Phi-3-Medium (14B)"}, "5.02 4.81 4.70 4.61 4.55 4.49 4.43 9.30 9.17 9.10 9.03 9.00 8.97 8.95"),
    ],
    metric="Perplexity",
    direction="lower",
)

table(
    9, "Table 2",
    [
        {"benchmark": "GSM8K","protocol": "Target precision 3.25 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 3.50 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 3.75 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 4.00 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 4.25 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 4.50 bits"},
        {"benchmark": "GSM8K","protocol": "Target precision 4.75 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 3.25 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 3.50 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 3.75 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 4.00 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 4.25 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 4.50 bits"},
        {"benchmark": "MBPP","protocol": "Target precision 4.75 bits"},
    ],
    [
        ({"method": "LLM-MQ","model": "Llama-3-8B"}, "33.1 35.6 38.4 38.8 40.4 41.2 41.3 45.0 45.4 48.2 48.9 48.9 48.5 46.6"),
        ({"method": "HAWQ-V2","model": "Llama-3-8B"}, "37.7 38.2 41.0 43.7 45.8 44.2 45.2 47.5 47.8 50.8 48.9 51.1 52.2 50.8"),
        ({"method": "DP-LLM","model": "Llama-3-8B"}, "36.7 39.4 42.2 42.8 45.6 45.7 46.9 47.8 50.4 49.4 49.2 51.3 52.9 53.6"),
        ({"method": "LLM-MQ","model": "Phi-3-Medium (14B)"}, "80.2 81.2 81.3 82.3 82.2 82.6 82.3 65.8 66.3 62.5 62.3 61.1 62.5 63.5"),
        ({"method": "HAWQ-V2","model": "Phi-3-Medium (14B)"}, "81.0 79.8 81.0 81.9 82.4 83.2 83.1 67.9 66.3 62.5 63.9 65.3 65.3 62.8"),
        ({"method": "DP-LLM","model": "Phi-3-Medium (14B)"}, "81.6 82.0 83.9 84.3 83.9 84.2 83.3 66.0 65.8 68.6 67.2 69.1 66.5 64.9"),
    ],
    metric="Downstream score",
    direction="higher",
)

table(
    9, "Table 2",
    [
        {"benchmark": "BBH","protocol": "Target precision 3.25 bits"},
        {"benchmark": "BBH","protocol": "Target precision 3.50 bits"},
        {"benchmark": "BBH","protocol": "Target precision 3.75 bits"},
        {"benchmark": "BBH","protocol": "Target precision 4.00 bits"},
        {"benchmark": "BBH","protocol": "Target precision 4.25 bits"},
        {"benchmark": "BBH","protocol": "Target precision 4.50 bits"},
        {"benchmark": "BBH","protocol": "Target precision 4.75 bits"},
        {"benchmark": "MATH","protocol": "Target precision 3.25 bits"},
        {"benchmark": "MATH","protocol": "Target precision 3.50 bits"},
        {"benchmark": "MATH","protocol": "Target precision 3.75 bits"},
        {"benchmark": "MATH","protocol": "Target precision 4.00 bits"},
        {"benchmark": "MATH","protocol": "Target precision 4.25 bits"},
        {"benchmark": "MATH","protocol": "Target precision 4.50 bits"},
        {"benchmark": "MATH","protocol": "Target precision 4.75 bits"},
    ],
    [
        ({"method": "LLM-MQ","model": "Llama-3-8B"}, "43.9 45.6 46.9 47.5 47.9 48.9 48.3 11.2 9.0 9.4 11.2 11.6 11.8 11.8"),
        ({"method": "HAWQ-V2","model": "Llama-3-8B"}, "44.5 45.4 47.8 49.1 50.0 48.9 50.0 10.0 10.2 10.0 13.4 13.4 14.0 14.4"),
        ({"method": "DP-LLM","model": "Llama-3-8B"}, "46.3 47.0 48.4 48.5 49.0 50.2 50.6 10.6 12.0 12.8 12.8 15.0 15.4 14.8"),
        ({"method": "LLM-MQ","model": "Phi-3-Medium (14B)"}, "57.3 57.1 57.6 57.7 57.8 58.5 58.4 30.4 29.6 30.4 31.0 31.0 31.6 34.2"),
        ({"method": "HAWQ-V2","model": "Phi-3-Medium (14B)"}, "57.3 57.1 57.7 57.8 58.0 58.5 58.4 30.8 31.4 29.4 31.4 32.6 33.0 34.2"),
        ({"method": "DP-LLM","model": "Phi-3-Medium (14B)"}, "57.3 57.9 58.1 58.5 58.3 58.3 58.9 32.0 33.0 32.4 32.2 33.6 34.6 34.2"),
    ],
    metric="Downstream score",
    direction="higher",
)

table(
    8, "Table 3",
    [
        {"protocol": "Target precision 3.5 bits"},
        {"protocol": "Target precision 4.0 bits"},
        {"protocol": "Target precision 4.5 bits"},
    ],
    [
        ({"benchmark": "WikiText2","method": "DP-LLM Exact"}, "6.98 6.56 6.40"),
        ({"benchmark": "WikiText2","method": "DP-LLM Approx."}, "7.00 6.59 6.41"),
        ({"benchmark": "C4","method": "DP-LLM Exact"}, "11.00 10.23 9.97"),
        ({"benchmark": "C4","method": "DP-LLM Approx."}, "11.03 10.25 9.97"),
    ],
    metric="Perplexity",
    direction="lower",
    model="Llama-3-8B",
)

table(
    9, "Table 4",
    [
        {"effective_bits": "3.25"},
        {"effective_bits": "3.50"},
        {"effective_bits": "3.75"},
        {"effective_bits": "4.00"},
        {"effective_bits": "4.25"},
        {"effective_bits": "4.50"},
        {"effective_bits": "4.75"},
        {"protocol": "Geomean"},
    ],
    [
        ({"model": "Llama-3-8B","hardware": "Jetson"}, "2.39 2.30 3.48 3.62 2.83 3.46 4.24 3.12"),
        ({"model": "Llama-3-8B","hardware": "4060Ti"}, "1.56 0.74 0.66 0.66 0.58 0.45 0.53 0.68"),
        ({"model": "Phi-3-Medium (14B)","hardware": "Jetson"}, "2.33 1.83 2.71 4.10 2.58 0.99 0.06 1.32"),
        ({"model": "Phi-3-Medium (14B)","hardware": "4060Ti"}, "1.67 0.84 0.08 1.14 1.12 0.44 0.13 0.50"),
    ],
    method="DP-LLM",
    metric="Overhead vs. static latency",
    direction="lower",
    benchmark="Runtime estimation and decoding",
    unit="%",
)

table(
    9, "Table 5",
    [
        {"effective_bits": "3.25"},
        {"effective_bits": "3.50"},
        {"effective_bits": "3.75"},
        {"effective_bits": "4.00"},
        {"effective_bits": "4.25"},
        {"effective_bits": "4.50"},
        {"effective_bits": "4.75"},
        {"method": "FP16"},
    ],
    [
        ({"model": "Llama-3-8B","hardware": "Jetson"}, "28.77 30.18 31.87 33.49 34.67 36.23 37.81 86.36"),
        ({"model": "Llama-3-8B","hardware": "4060Ti"}, "15.54 16.26 17.09 17.94 18.78 19.62 20.47 55.43"),
        ({"model": "Phi-3-Medium (14B)","hardware": "Jetson"}, "43.84 46.49 49.73 53.48 56.37 58.79 61.05 158.73"),
        ({"model": "Phi-3-Medium (14B)","hardware": "4060Ti"}, "23.33 24.83 26.31 28.18 28.89 31.28 32.95 OOM"),
    ],
    method="DP-LLM",
    metric="TPOT",
    direction="lower",
    benchmark="Runtime estimation and decoding",
    unit="ms",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 9), Table 3 (p. 8), Table 4 (p. 9), Table 5 (p. 9). Target precision is retained as a target, distinct from effective bit width in the runtime tables. The OOM entry is preserved. Other tables, figures and appendix results remain outside this extraction.")
