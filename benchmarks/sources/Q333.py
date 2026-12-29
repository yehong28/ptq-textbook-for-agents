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
        ({"method": "32-bit AdamW"}, "88.9 81.2 67.7 94.6 26.61"),
        ({"method": "32-bit Adafactor"}, "89.1 80.0 67.2 94.6 26.52"),
        ({"method": "32-bit Adafactor‡"}, "89.3 79.5 67.2 94.7 26.45"),
        ({"method": "32-bit SM3"}, "87.5 79.0 66.9 91.7 22.72"),
        ({"method": "8-bit AdamW†"}, "89.1 81.0 67.5 94.5 26.66"),
        ({"method": "4-bit AdamW (ours)"}, "89.1 80.8 67.8 94.5 26.28"),
        ({"method": "4-bit Factor (ours)"}, "88.9 80.9 67.6 94.6 26.45"),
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

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Table 2 central scores exclude reported uncertainties. Widths refer to the optimizer. Component ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
