# Q196  M+Adam: Low-Precision Training via Additive–Multiplicative Optimization

table(7, "Table 2", [
    {"model":"LLaMA2-style 60M"},
    {"model":"LLaMA2-style 130M"},
    {"model":"LLaMA2-style 350M"},
    {"model":"LLaMA2-style 1B"},
], [
    ({"method":"AdamW","format":"FP32 / TF32"}, "29.047 22.615 15.955 14.011"),
    ({"method":"AdamW","format":"BF16 / BF16"}, "29.865 23.587 19.156 15.642"),
    ({"method":"AdamW + Kahan","format":"BF16 / BF16"}, "29.275 22.859 18.758 14.854"),
    ({"method":"AdamW + SR","format":"BF16 / BF16"}, "29.277 22.646 18.720 14.346"),
    ({"method":"M+Adam","format":"BF16 / BF16"}, "29.035 22.032 16.607 14.139"),
    ({"method":"AdamW","format":"BF16 / FP8"}, "30.151 23.594 19.234 16.346"),
    ({"method":"M+Adam","format":"BF16 / FP8"}, "29.201 22.136 17.905 15.690"),
    ({"method":"AdamW","format":"FP8 / FP8"}, "31.560 24.966 21.674 17.235"),
    ({"method":"M+Adam","format":"FP8 / FP8"}, "30.484 24.284 19.395 16.712"),
    ({"method":"AdamW","format":"NVFP4 / FP8"}, "33.884 27.517 24.941 19.066"),
    ({"method":"M+Adam","format":"NVFP4 / FP8"}, "30.948 25.511 20.796 17.692"),
],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="validation",
    training="1× Chinchilla budget",
    notes="Weights / compute. Best validation perplexity over the hyperparameter sweep unless otherwise noted.")

coverage("Table 2 includes every precision and optimizer row. Hyperparameter and optimizer-state tables are outside this extraction.")
