# Q333 | Memory Efficient Optimizers with 4-bit States

table(
    7, "Table 2",
    [
        {"benchmark": "GLUE","model": "RoBERTa-L","metric": "Mean Accuracy/Correlation"},
        {"benchmark": "ImageNet-1k","model": "Swin-T","metric": "Accuracy"},
        {"benchmark": "E2E-NLG","model": "GPT-2 M","metric": "BLEU"},
        {"benchmark": "SQuAD","model": "RoBERTa-L","metric": "F1"},
        {"benchmark": "WMT14 en-de","model": "Transformer","metric": "SacreBleu"},
    ],
    [
        ({"method": "32-bit AdamW"}, "88.9±0.01 81.2±0.05 67.7±0.67 94.6±0.13 26.61±0.08"),
        ({"method": "32-bit Adafactor"}, "89.1±0.00 80.0±0.03 67.2±0.81 94.6±0.14 26.52±0.02"),
        ({"method": "32-bit Adafactor‡"}, "89.3±0.00 79.5±0.05 67.2±0.63 94.7±0.10 26.45±0.16"),
        ({"method": "32-bit SM3"}, "87.5±0.00 79.0±0.03 66.9±0.58 91.7±0.29 22.72±0.09"),
        ({"method": "8-bit AdamW†"}, "89.1±0.00 81.0±0.01 67.5±0.87 94.5±0.04 26.66±0.10"),
        ({"method": "4-bit AdamW (ours)"}, "89.1±0.01 80.8±0.02 67.8±0.51 94.5±0.10 26.28±0.05"),
        ({"method": "4-bit Factor (ours)"}, "88.9±0.00 80.9±0.06 67.6±0.33 94.6±0.20 26.45±0.05"),
    ],
    direction="higher",
)

table(
    8, "Table 3",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OBQA","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "LLaMA-7B","method": "Original"}, "33.1 73.0 52.4 40.9 42.4"),
        ({"model": "LLaMA-7B","method": "32-bit AdamW","training": "Alpaca"}, "38.7 74.6 61.5 45.1 43.4"),
        ({"model": "LLaMA-7B","method": "4-bit AdamW","training": "Alpaca"}, "38.9 74.7 61.2 44.4 43.0"),
        ({"model": "LLaMA-13B","method": "Original"}, "47.4 76.2 59.8 44.5 42.0"),
        ({"model": "LLaMA-13B","method": "32-bit AdamW","training": "Alpaca"}, "46.5 78.8 63.6 48.3 45.2"),
        ({"model": "LLaMA-13B","method": "4-bit AdamW","training": "Alpaca"}, "47.4 79.0 64.1 48.0 45.2"),
        ({"model": "LLaMA-33B","method": "Original"}, "54.9 79.3 58.9 45.1 42.2"),
        ({"model": "LLaMA-33B","method": "32-bit AdamW","training": "Alpaca"}, "56.4 79.2 62.6 47.1 43.8"),
        ({"model": "LLaMA-33B","method": "4-bit AdamW","training": "Alpaca"}, "54.9 79.2 61.6 46.6 45.4"),
    ],

)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Table 2 includes reported uncertainties. Widths refer to the optimizer. Component ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
