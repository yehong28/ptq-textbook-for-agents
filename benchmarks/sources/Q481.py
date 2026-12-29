# Q481 | Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing

table(
    7, "Table 1",
    [
        {"format": "FP16"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla","protocol": "γ, ζ = 0 1"}, "4.49±0.01 735±55 3076±262 1294±1046"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = 0 1.003"}, "4.48±0.01 715±335 2159±238 451±57"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = 0 1.03"}, "4.49±0.00 741±66 1707±1249 1469±646"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = −0.003 1"}, "4.46±0.00 688±64 2149±110 636±566"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = −0.03 1"}, "4.41±0.01 20±1 80±6 4.55±0.01"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = −0.003 1.003"}, "4.47±0.00 683±23 2494±1205 268±120"),
        ({"method": "Clipped softmax","protocol": "γ, ζ = −0.03 1.03"}, "4.43±0.03 22±3 73±8 4.56±0.05"),
    ],
    benchmark="Wikipedia",
    split="validation",
    direction="lower",
    metric="MLM perplexity",
    model="BERT-base-uncased",
)

table(
    9, "Table 2",
    [
        {"format": "FP16/32"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "4.49±0.01 735±55 3076±262 1294±1046"),
        ({"method": "Clipped softmax"}, "4.39±0.00 21.5±1.5 80±6 4.52±0.01"),
        ({"method": "Gated attention"}, "4.45±0.03 39.2±26.0 201±181 4.65±0.04"),
    ],
    benchmark="Wikipedia",
    split="validation",
    direction="lower",
    metric="MLM perplexity",
    model="BERT-base-uncased",
)

table(
    9, "Table 2",
    [
        {"format": "FP16/32"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "15.84±0.05 340±47 1778±444 21.18±1.89"),
        ({"method": "Clipped softmax"}, "16.29±0.07 63.2±8.8 19728±7480 37.20±2.40"),
        ({"method": "Gated attention"}, "15.55±0.05 8.7±0.6 18.9±0.9 16.02±0.07"),
    ],
    benchmark="Wikipedia",
    split="validation",
    direction="lower",
    metric="CLM perplexity",
    model="OPT-125m",
)

table(
    9, "Table 2",
    [
        {"format": "FP16/32"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "80.75±0.10 359±81 1018±471 69.24±6.93"),
        ({"method": "Clipped softmax"}, "80.89±0.13 73.7±14.9 22.9±1.6 79.77±0.25"),
        ({"method": "Gated attention"}, "81.01±0.06 79.8±0.5 19.9±0.3 79.82±0.11"),
    ],
    model="ViT-S/16",
    benchmark="ImageNet-1K",
    split="validation",
    metric="Top-1 accuracy",
    direction="higher",
)

table(
    9, "Table 3",
    [
        {"format": "FP16"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "13.19 253 2689 37.52±3.84"),
        ({"method": "Gated attention"}, "13.01 65.4 261 14.42±0.06"),
    ],
    benchmark="Wikipedia",
    split="validation",
    direction="lower",
    metric="CLM perplexity",
    model="OPT-350m",
)

table(
    9, "Table 3",
    [
        {"format": "FP16"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "12.13 428 2756 989.6±175"),
        ({"method": "Gated attention"}, "12.21 67.2 444 29.95±0.42"),
    ],
    benchmark="Wikipedia",
    split="validation",
    direction="lower",
    metric="CLM perplexity",
    model="OPT-1.3B",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 9), Table 3 (p. 9). For each model Table 2 compares floating point and static W8A8 PTQ. The middle columns are outlier diagnostics. Table 3 uses the OPT evaluation protocol. Other tables, figures and appendix results remain outside this extraction.")
