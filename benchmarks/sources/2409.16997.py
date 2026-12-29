# 2409.16997  INT-FLASHATTENTION:

table(7, "Table 1", [
    {"method":"FlashAttention [FP8]"},
    {"method":"INT-FlashAttention [half-INT8]"},
    {"method":"INT-FlashAttention [full-INT8]"},
], [
    ({"protocol":"Sequence length 1k"}, "7.46 0.890 4.05"),
    ({"protocol":"Sequence length 2k"}, "7.50 0.802 4.18"),
    ({"protocol":"Sequence length 4k"}, "7.66 0.843 4.21"),
    ({"protocol":"Sequence length 8k"}, "7.51 0.932 4.38"),
    ({"protocol":"Sequence length 16k"}, "7.57 0.775 4.52"),
],
    benchmark="Normally distributed activations",
    model="Attention",
    metric="Mean relative error",
    direction="lower",
    unit="%")

table(8, "Table 2", [
    {"method":"FlashAttention [FP8]"},
    {"method":"INT-FlashAttention [half-INT8]"},
    {"method":"INT-FlashAttention [full-INT8]"},
], [
    ({"protocol":"Sequence length 1k"}, "8.94 0.317 1.69"),
    ({"protocol":"Sequence length 2k"}, "9.15 0.300 1.62"),
    ({"protocol":"Sequence length 4k"}, "8.89 0.280 1.65"),
    ({"protocol":"Sequence length 8k"}, "9.02 0.299 1.85"),
    ({"protocol":"Sequence length 16k"}, "8.97 0.296 1.82"),
],
    benchmark="Uniformly distributed activations",
    model="Attention",
    metric="Mean relative error",
    direction="lower",
    unit="%")

coverage("Tables 1–2 include activation reconstruction error at all five sequence lengths. The inference speed chart is excluded.")
