# 2403.03507  GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection

table(7, "Table 3", [
    {"checkpoint":"40K steps"},
    {"checkpoint":"80K steps"},
    {"checkpoint":"120K steps"},
    {"checkpoint":"150K steps"},
], [
    ({"method":"8-bit GaLore"}, "17.94 15.39 14.95 14.65"),
    ({"method":"8-bit Adam"}, "18.09 15.47 14.83 14.61"),
],
    model="LLaMA 7B",
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="validation")

coverage("Table 3 compares 8-bit GaLore with 8-bit Adam on C4. Low-rank comparisons outside the 8-bit panel, training curves and memory estimates are excluded.")
