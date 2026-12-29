# 2306.12929  Quantizable Transformers: Removing Outliers by

table(9, "Table 2", [
    {"format":"FP16/32"},
    {"format":"W8A8","weight_bits":"8","activation_bits":"8"},
], [
    ({"method":"Vanilla"}, "4.49±0.01 1294±1046"),
    ({"method":"Clipped softmax"}, "4.39±0.00 4.52±0.01"),
    ({"method":"Gated attention"}, "4.45±0.03 4.65±0.04"),
],
    model="BERT",
    split="validation",
    benchmark="Wikipedia",
    metric="Perplexity",
    direction="lower",
    protocol="Masked language modeling")

table(9, "Table 2", [
    {"format":"FP16/32"},
    {"format":"W8A8","weight_bits":"8","activation_bits":"8"},
], [
    ({"method":"Vanilla"}, "15.84±0.05 21.18±1.89"),
    ({"method":"Clipped softmax"}, "16.29±0.07 37.20±2.40"),
    ({"method":"Gated attention"}, "15.55±0.05 16.02±0.07"),
],
    model="OPT-125m",
    split="validation",
    benchmark="Wikipedia",
    metric="Perplexity",
    direction="lower",
    protocol="Causal language modeling")

table(9, "Table 2", [
    {"format":"FP16/32"},
    {"format":"W8A8","weight_bits":"8","activation_bits":"8"},
], [
    ({"method":"Vanilla"}, "80.75±0.10 69.24±6.93"),
    ({"method":"Clipped softmax"}, "80.89±0.13 79.77±0.25"),
    ({"method":"Gated attention"}, "81.01±0.06 79.82±0.11"),
],
    model="ViT-S/16",
    split="validation",
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher")

table(9, "Table 3", [
    {"format":"FP16"},
    {"format":"W8A8","weight_bits":"8","activation_bits":"8"},
], [
    ({"method":"Vanilla"}, "13.19 37.52±3.84"),
    ({"method":"Gated attention"}, "13.01 14.42±0.06"),
],
    model="OPT-350m",
    split="validation",
    benchmark="Wikipedia",
    metric="Perplexity",
    direction="lower",
    protocol="Causal language modeling")

table(9, "Table 3", [
    {"format":"FP16"},
    {"format":"W8A8","weight_bits":"8","activation_bits":"8"},
], [
    ({"method":"Vanilla"}, "12.13 989.6±175"),
    ({"method":"Gated attention"}, "12.21 29.95±0.42"),
],
    model="OPT-1.3B",
    split="validation",
    benchmark="Wikipedia",
    metric="Perplexity",
    direction="lower",
    protocol="Causal language modeling")

coverage("Tables 2–3 include full and reduced precision perplexity or accuracy with uncertainty as printed. Activation norms, kurtosis and hyperparameter sweeps are excluded.")
