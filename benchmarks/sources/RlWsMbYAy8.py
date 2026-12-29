# ICLR | RlWsMbYAy8

table(
    8, "Table 2",
    [
        {"benchmark": "TruthfulQA","metric": "MC2","direction": "higher"},
        {"benchmark": "ARC-Challenge","metric": "Score","direction": "higher"},
        {"benchmark": "Hella.","metric": "Score","direction": "higher"},
        {"benchmark": "Wino.","metric": "Score","direction": "higher"},
        {"benchmark": "PIQA","metric": "Score","direction": "higher"},
        {"benchmark": "MMLU","metric": "Score","direction": "higher"},
        {"benchmark": "C-EVAL","metric": "Score","direction": "higher"},
        {"benchmark": "Avg.","metric": "Score","direction": "higher"},
    ],
    [
        ({"method": "FP"}, "41.98 63.14 37.79 61.56 60.34 44.18 64.04 53.29"),
        ({"method": "RTN","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "40.64 59.90 37.29 59.35 60.88 42.33 58.77 51.31"),
        ({"method": "AWQ","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "41.86 57.17 36.90 58.48 60.61 41.40 56.02 50.35"),
        ({"method": "DLLMQuant+","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.23 61.09 37.71 59.12 61.43 42.83 59.96 52.05"),
        ({"method": "QuaRot","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.35 62.71 37.96 61.25 60.50 43.97 63.52 53.18"),
        ({"method": "DLLMQuant++","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "41.74 62.71 37.96 61.64 60.94 44.08 63.89 53.28"),
        ({"method": "STaR-Quant","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "40.27 55.80 35.87 58.72 57.62 40.96 54.53 49.11"),
        ({"method": "TempoQuant","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "41.49 63.82 37.92 61.56 60.45 44.30 64.41 53.42"),
        ({"method": "RTN","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "48.35 23.12 25.19 50.67 51.47 24.34 26.00 35.59"),
        ({"method": "AWQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "54.10 23.89 25.55 50.67 49.13 24.92 22.73 35.86"),
        ({"method": "DLLMQuant+","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "49.33 25.60 25.37 49.33 52.07 24.73 24.89 35.90"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "48.10 25.34 28.38 49.64 54.08 27.54 23.33 36.63"),
        ({"method": "DLLMQuant++","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "40.88 55.46 32.27 51.93 56.58 41.77 37.00 45.13"),
        ({"method": "STaR-Quant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "36.84 43.60 29.46 51.62 54.19 34.85 34.70 40.75"),
        ({"method": "TempoQuant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "41.74 58.79 35.03 59.10 61.86 42.59 57.06 50.88"),
    ],
    model="LLaDA-8B-Instruct",
    shots="0",
    unit="%",
)

coverage("Extracted Table 2 (p. 8). The reported mean includes TruthfulQA-MC2. Correlation and trajectory diagnostics are excluded. Other tables, figures and appendix results remain outside this extraction.")
