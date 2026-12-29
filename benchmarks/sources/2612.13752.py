# arXiv | 2612.13752

table(
    5, "Table 1",
    [
        {"metric": "Binding","unit": "%"},
        {"metric": "Flips","unit": "%"},
        {"metric": "Violations","unit": "count"},
    ],
    [
        ({"model": "Llama-4-Scout","protocol": "softmax, greedy"}, "35.2% 6.2% 0"),
        ({"model": "Mixtral-8x7B","protocol": "softmax, greedy"}, "38.9% 7.9% 0"),
        ({"model": "gpt-oss-120b","protocol": "softmax, greedy"}, "93.6% 24.6% 0"),
        ({"model": "DeepSeek-V2-Lite","protocol": "softmax, greedy"}, "93.7% 58.3% 0"),
        ({"model": "Qwen3-30B-A3B","protocol": "softmax, greedy"}, "99.8% 56.7% 0"),
        ({"model": "DeepSeek-V4-Flash","protocol": "sqrtsoftplus, bias"}, "99.0% 37.7% 0"),
        ({"model": "MiniMax-M2.7","protocol": "sigmoid, bias"}, "99.8% 46.8% 0"),
        ({"model": "GLM-5.2","protocol": "sigmoid, bias"}, "99.9% 47.6% 0"),
        ({"model": "Kimi-K2.5","protocol": "sigmoid, bias"}, "99.8% 46.8% 0"),
        ({"model": "DeepSeek-V3.2","protocol": "sigmoid, bias, grouped"}, "99.9% 59.1% 0"),
    ],
    method="Absmax RTN",
    weight_bits="4",
    group_size="32",
    benchmark="Routing certificate",
    notes="Pre-registered thresholds, margins in the selection domain.",
)

table(
    11, "Table 5",
    [
        {"benchmark": "Natural text, Gutenberg and code","metric": "Median ΔNLL","unit": "nats","direction": "lower"},
        {"benchmark": "ARC-Easy","metric": "Accuracy change","unit": "pp","direction": "higher"},
    ],
    [
        ({"method": "RTN","weight_bits": "4","notes": "Accuracy CI [−0.6, 2.2]."}, "0.00025 +0.8"),
        ({"method": "RTN","weight_bits": "3","notes": "Accuracy CI [−4.8, −0.6]."}, "0.00680 −2.6"),
        ({"method": "RTN","weight_bits": "2","notes": "No interval reported."}, "1.812 −16.6"),
    ],
    model="DeepSeek-V2-Lite",
    protocol="Expert weights only, no calibration",
)

table(
    19, "Table 10",
    [
        {"method": "Quantize every expert","weight_bits": "4"},
        {"method": "Quarter resident, substitute others","weight_bits": "16"},
    ],
    [
        ({"model": "DeepSeek-V4-Flash"}, "0.060 0.198"),
        ({"model": "DeepSeek-V3.2"}, "0.099 0.351"),
        ({"model": "GLM-5.2"}, "0.060 0.278"),
        ({"model": "Kimi-K2.5"}, "0.058 0.285"),
        ({"model": "MiniMax-M2.7"}, "0.050 0.209"),
        ({"model": "Qwen3-30B-A3B"}, "0.090 0.269"),
        ({"model": "gpt-oss-120b"}, "0.058 0.203"),
        ({"model": "Llama-4-Scout"}, "0.062 0.343"),
        ({"model": "Mixtral-8x7B"}, "0.041 0.642"),
    ],
    benchmark="Held-out routing comparison",
    metric="Mean routing TV",
    direction="lower",
    protocol="Equal expert memory, held-out half",
)

coverage("Extracted Table 1 (p. 5), Table 5 (p. 11), Table 10 (p. 19). Certificate, RTN depth sweep and expert-memory comparison. Conditional and routing-repair analyses are omitted. Other tables, figures and appendix results remain outside this extraction.")
