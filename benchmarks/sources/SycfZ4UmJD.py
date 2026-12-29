# ICLR | SycfZ4UmJD

table(
    8, "Table 1",
    [
        {"benchmark": "HumanEval","metric": "Score","model": "LLaDA-8B-Instruct"},
        {"benchmark": "MBPP","metric": "Score","model": "LLaDA-8B-Instruct"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "LLaDA-8B-Instruct","protocol": "Strict accuracy"},
        {"benchmark": "MATH","metric": "Accuracy","direction": "higher","model": "LLaDA-8B-Instruct","evaluator": "math verify"},
        {"benchmark": "HumanEval","metric": "Score","model": "Dream-v0-Base-7B"},
        {"benchmark": "MBPP","metric": "Score","model": "Dream-v0-Base-7B"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "Dream-v0-Base-7B","protocol": "Strict accuracy"},
        {"benchmark": "MATH","metric": "Accuracy","direction": "higher","model": "Dream-v0-Base-7B","evaluator": "math verify"},
    ],
    [
        ({"method": "FP16 reference"}, "43.29 39.40 77.56 32.72 49.39 55.20 71.80 34.02"),
        ({"method": "DuQuant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "34.15 34.40 74.75 30.20 37.80 43.80 61.56 25.18"),
        ({"method": "DuQuant + BTT FFN","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "39.02 37.20 76.35 30.54 41.46 49.40 63.68 26.30"),
        ({"method": "DuQuant + BTT FFN+Attn","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "36.59 34.80 76.65 30.08 32.93 47.80 63.38 26.14"),
        ({"method": "QuaRot (GPTQ)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "32.93 33.80 75.66 29.96 31.10 41.60 56.25 22.40"),
        ({"method": "QuaRot (GPTQ) + BTT FFN","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "39.02 34.40 75.28 29.66 37.80 41.80 58.45 22.42"),
        ({"method": "QuaRot (GPTQ) + BTT FFN+Attn","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "35.37 33.20 75.51 29.94 34.76 41.80 55.88 23.10"),
    ],
    direction="higher",
    unit="%",
)

table(
    8, "Table 2",
    [
        {"benchmark": "HumanEval","metric": "Score","model": "LLaDA-8B-Instruct"},
        {"benchmark": "MBPP","metric": "Score","model": "LLaDA-8B-Instruct"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "LLaDA-8B-Instruct","protocol": "Strict accuracy"},
        {"benchmark": "MATH","metric": "Accuracy","direction": "higher","model": "LLaDA-8B-Instruct","evaluator": "math verify"},
        {"benchmark": "HumanEval","metric": "Score","model": "Dream-v0-Base-7B"},
        {"benchmark": "MBPP","metric": "Score","model": "Dream-v0-Base-7B"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "Dream-v0-Base-7B","protocol": "Strict accuracy"},
        {"benchmark": "MATH","metric": "Accuracy","direction": "higher","model": "Dream-v0-Base-7B","evaluator": "math verify"},
    ],
    [
        ({"method": "FP16 reference"}, "43.29 39.40 77.56 32.72 49.39 55.20 71.80 34.02"),
        ({"method": "DuQuant","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.07 36.20 78.09 32.66 50.00 56.40 72.93 34.08"),
        ({"method": "DuQuant + BTT FFN","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.68 38.20 77.94 32.48 56.10 54.60 72.78 33.84"),
        ({"method": "DuQuant + BTT FFN+Attn","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "43.90 39.00 77.03 33.06 51.83 54.60 72.78 33.82"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.68 36.60 79.30 32.88 51.22 53.60 72.33 33.54"),
        ({"method": "SmoothQuant + BTT FFN","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "42.68 39.80 78.01 33.46 51.83 54.80 73.09 34.14"),
        ({"method": "SmoothQuant + BTT FFN+Attn","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "43.29 38.20 78.17 32.28 49.39 52.20 73.46 33.78"),
    ],
    direction="higher",
    unit="%",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Each quantizer is evaluated alone and with the FFN or FFN+attention transformation. Average deltas and component controls are excluded. Other tables, figures and appendix results remain outside this extraction.")
