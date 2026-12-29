# LJ3qgkXdhV  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"benchmark":"FineWeb-Edu","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "10.96 17.20"),
],
    model="Qwen3-8B")

table(8, "Table 2", [
    {"effective_bits":"2.25","benchmark":"FineWeb-Edu","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"2.25","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"2.5","benchmark":"FineWeb-Edu","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"2.5","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"3.5","benchmark":"FineWeb-Edu","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"3.5","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"4.0","benchmark":"FineWeb-Edu","metric":"Perplexity","direction":"lower"},
    {"effective_bits":"4.0","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"RCO (g=4, T =200)"}, "20.60 32.44 15.78 24.73 11.41 17.86 11.17 17.52"),
    ({"method":"RCO (g=32, T =50)"}, "20.66 32.94 15.43 24.00 11.46 18.00 11.14 17.40"),
    ({"method":"RCO (g=16, T =200)"}, "20.47 32.45 15.45 23.79 11.45 17.91 11.16 17.46"),
    ({"method":"EvoPress (100 gen)"}, "21.40 33.92 15.64 24.63 11.50 18.07 11.16 17.58"),
    ({"method":"IMPQ †"}, "24.18 38.68 18.79 29.84 12.31 19.09 11.42 17.76"),
    ({"method":"HIGGS ‡"}, "32.07 53.61 20.08 31.15 11.65 18.22 11.28 17.70"),
],
    model="Qwen3-8B",
    mixed_precision="GPTQ per layer and bitwidth")

coverage("Table 2 includes all mixed-precision perplexity results and caption FP16 values. Wall-clock costs and other studies are omitted.")
