# arXiv | 2612.24291

table(
    6, "Table 1",
    [
        {"metric": "Strict accuracy","direction": "higher","unit": "%"},
        {"metric": "Permissive accuracy","direction": "higher","unit": "%"},
        {"metric": "Mean tokens"},
        {"metric": "Capped","unit": "count"},
        {"metric": "Open","unit": "count"},
        {"metric": "Tokens per solve","direction": "lower"},
    ],
    [
        ({"method": "SpinQuant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "48.2 64.8 7,557.5 258 239 15,680"),
        ({"method": "Rotation, α = 0.25","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "49.8 64.2 7,583.8 251 244 15,229"),
        ({"method": "Rotation, α = 0.50","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "50.2 60.2 7,346.4 249 240 14,634"),
        ({"method": "Rotation, α = 0.75","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "54.6 64.4 7,224.7 223 211 13,232"),
        ({"method": "Rotation, α = 1.00","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "46.6 61.4 7,712.1 268 257 16,550"),
        ({"method": "Rotation, α = 1.50","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "54.4 66.2 7,195.0 228 217 13,226"),
        ({"method": "ConciseQuant (both stages)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "56.4 69.6 7,150.2 216 204 12,678"),
    ],
    model="Qwen3.5-9B",
    benchmark="MATH-500",
    protocol="All 500 problems",
    notes="Open counts outputs without a thinking delimiter. Tokens per solve divides all output tokens by strict successes.",
)

coverage("Extracted Table 1 (p. 6). Main rotation sweep with SpinQuant and both stages of ConciseQuant. Boundary shifts and checkpoint controls are excluded. Other tables, figures and appendix results remain outside this extraction.")
