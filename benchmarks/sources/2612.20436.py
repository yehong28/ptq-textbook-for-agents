# arXiv | 2612.20436

table(
    10, "Table 3",
    [
        {"benchmark": "MATH500"},
        {"benchmark": "AMC23"},
        {"benchmark": "AIME25"},
        {"benchmark": "Avg."},
    ],
    [
        ({"model": "Qwen3-30B-A3B","method": "FP16","effective_bits": "16"}, "96.85 98.44 74.17 89.82"),
        ({"model": "Qwen3-30B-A3B","method": "Uniform + RTN","effective_bits": "2"}, "76.40 61.25 22.50 53.38"),
        ({"model": "Qwen3-30B-A3B","method": "Uniform + GPTQ","effective_bits": "2"}, "90.60 90.00 56.67 79.09"),
        ({"model": "Qwen3-30B-A3B","method": "GEMQ","effective_bits": "2"}, "86.89 89.69 64.17 80.25"),
        ({"model": "Qwen3-30B-A3B","method": "Ours","effective_bits": "2"}, "96.50 96.88 65.83 86.40"),
        ({"model": "Qwen3-30B-A3B","method": "GEMQ","effective_bits": "1.5"}, "86.44 89.69 60.42 78.85"),
        ({"model": "Qwen3-30B-A3B","method": "Ours","effective_bits": "1.5"}, "92.48 95.63 66.67 84.93"),
        ({"model": "Qwen3.5-35B-A3B","method": "FP16","effective_bits": "16"}, "95.98 99.06 84.17 93.07"),
        ({"model": "Qwen3.5-35B-A3B","method": "Uniform + RTN","effective_bits": "2"}, "72.40 70.00 35.00 59.13"),
        ({"model": "Qwen3.5-35B-A3B","method": "Uniform + GPTQ","effective_bits": "2"}, "81.50 91.88 63.33 78.90"),
        ({"model": "Qwen3.5-35B-A3B","method": "GEMQ","effective_bits": "2"}, "93.32 98.44 85.00 92.25"),
        ({"model": "Qwen3.5-35B-A3B","method": "Ours","effective_bits": "2"}, "91.78 99.06 82.08 90.97"),
        ({"model": "Qwen3.5-35B-A3B","method": "GEMQ","effective_bits": "1.5"}, "80.48 92.50 81.67 84.88"),
        ({"model": "Qwen3.5-35B-A3B","method": "Ours","effective_bits": "1.5"}, "86.03 94.38 77.92 86.11"),
        ({"model": "GPT-OSS-20B","method": "Native MXFP4","effective_bits": "4"}, "95.90 98.75 78.33 90.99"),
        ({"model": "GPT-OSS-20B","method": "GEMQ","effective_bits": "2.5"}, "94.73 96.88 69.58 87.06"),
        ({"model": "GPT-OSS-20B","method": "Ours","effective_bits": "2.5"}, "95.18 97.19 69.17 87.18"),
        ({"model": "GPT-OSS-20B","method": "Uniform + RTN","effective_bits": "2"}, "4.40 5.63 0.00 3.34"),
        ({"model": "GPT-OSS-20B","method": "Uniform + GPTQ","effective_bits": "2"}, "86.40 87.50 41.67 71.86"),
        ({"model": "GPT-OSS-20B","method": "GEMQ","effective_bits": "2"}, "91.70 92.81 54.58 79.70"),
        ({"model": "GPT-OSS-20B","method": "Ours","effective_bits": "2"}, "96.50 97.19 69.17 87.62"),
    ],
    metric="Avg@8 accuracy",
    direction="higher",
    unit="%",
    notes="Eight independent completions per question. Bits are nominal average routed-expert weight precision. GEMQ and Ours use RTN.",
)

table(
    12, "Table 5",
    [
        {"metric": "Model residency","unit": "GiB","direction": "lower"},
        {"metric": "KV-cache capacity","unit": "GiB","direction": "higher"},
        {"metric": "Output throughput","unit": "tokens/s","direction": "higher"},
        {"metric": "p95 time to first token","unit": "s","direction": "lower"},
        {"metric": "p95 request latency","unit": "s","direction": "lower"},
        {"metric": "Preemptions per cohort","direction": "lower"},
    ],
    [
        ({"method": "FP16"}, "56.88 11.47 508.9±5.7 204.59 240.88 11"),
        ({"method": "FP8 W8A8"}, "29.04 39.31 804.0±3.4 105.17 153.01 10"),
        ({"method": "W4A16 (Marlin)"}, "17.22 51.12 1118.9±5.1 19.49 105.94 6"),
        ({"method": "Mixed (avg. 2-bit)"}, "11.56 56.77 1254.6±5.5 19.14 98.25 0"),
    ],
    model="Qwen3-30B-A3B",
    benchmark="Serving under equal GPU memory",
    protocol="8192 input and 2048 output tokens, 60 concurrent requests. Marlin in vLLM for W4A16 and mixed.",
)

coverage("Extracted Table 3 (p. 10), Table 5 (p. 12). Generation and serving measurements. Relative speed ratios and distortion-correlation diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
