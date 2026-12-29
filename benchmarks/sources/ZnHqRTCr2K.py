# ICLR | ZnHqRTCr2K

table(
    7, "Table 2",
    [
        {"protocol": "1K","benchmark": "PG-19"},
        {"protocol": "2K","benchmark": "PG-19"},
        {"protocol": "4K","benchmark": "PG-19"},
        {"protocol": "8K","benchmark": "PG-19"},
        {"protocol": "1K","benchmark": "WikiText-103"},
        {"protocol": "2K","benchmark": "WikiText-103"},
        {"protocol": "4K","benchmark": "WikiText-103"},
        {"protocol": "8K","benchmark": "WikiText-103"},
    ],
    [
        ({"model": "GDN 1.3B","method": "FP32","effective_bits": "32.0"}, "84.78 76.12 70.64 66.84 30.84 26.38 24.85 24.19"),
        ({"model": "GDN 1.3B","method": "INT4","effective_bits": "4.50"}, "96.21 101.08 141.76 220.36 36.10 36.49 48.15 79.76"),
        ({"model": "GDN 1.3B","method": "INT4+Had","effective_bits": "4.50"}, "95.56 96.98 112.52 137.94 35.23 34.69 40.92 53.71"),
        ({"model": "GDN 1.3B","method": "Ours","effective_bits": "5.25"}, "85.91 77.90 74.11 72.28 31.38 27.23 26.27 26.85"),
        ({"model": "GLA 1.3B","method": "FP32","effective_bits": "32.0"}, "64.71 60.89 57.96 55.85 25.06 21.66 20.69 21.57"),
        ({"model": "GLA 1.3B","method": "INT4","effective_bits": "4.50"}, "93.64 104.05 125.15 158.79 30.02 32.53 41.68 66.55"),
        ({"model": "GLA 1.3B","method": "INT4+Had","effective_bits": "4.50"}, "88.28 89.00 94.07 99.13 31.22 31.21 34.18 41.69"),
        ({"model": "GLA 1.3B","method": "Ours","effective_bits": "5.31"}, "65.82 62.51 60.89 62.24 25.47 22.36 22.19 24.86"),
        ({"model": "Mamba2 1.3B","method": "FP32","effective_bits": "32.0"}, "77.88 70.40 66.40 63.99 29.43 26.20 25.32 25.19"),
        ({"model": "Mamba2 1.3B","method": "INT4","effective_bits": "4.50"}, "86.79 81.90 83.45 87.96 32.96 31.65 33.89 37.43"),
        ({"model": "Mamba2 1.3B","method": "INT4+Had","effective_bits": "4.50"}, "88.59 84.87 86.01 88.21 32.22 30.54 32.36 35.74"),
        ({"model": "Mamba2 1.3B","method": "Ours","effective_bits": "5.64"}, "80.30 73.37 70.68 69.72 30.30 27.60 27.66 28.78"),
        ({"model": "RetNet 1.3B","method": "FP32","effective_bits": "32.0"}, "66.45 62.46 61.07 60.02 25.66 22.38 22.51 24.30"),
        ({"model": "RetNet 1.3B","method": "INT4","effective_bits": "4.50"}, "190.65 255.75 533.85 3170.42 59.22 75.61 179.61 1193.21"),
        ({"model": "RetNet 1.3B","method": "INT4+Had","effective_bits": "4.50"}, "147.93 203.44 460.38 2749.92 46.25 60.32 142.60 918.77"),
        ({"model": "RetNet 1.3B","method": "Ours","effective_bits": "5.25"}, "69.66 67.88 70.22 75.96 26.68 23.76 24.97 28.80"),
    ],
    metric="Perplexity",
    direction="lower",
    notes="Bits are average storage per state element over decoding.",
)

table(
    8, "Table 3",
    [
        {"benchmark": "LAMBADA","metric": "Perplexity","direction": "lower"},
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "SciQ","metric": "Accuracy","direction": "higher"},
        {"benchmark": "COPA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HellaSwag","metric": "Length-normalized accuracy","direction": "higher"},
    ],
    [
        ({"model": "GDN 1.3B","method": "FP32"}, "12.53 46.38 90.9 73.0 55.79"),
        ({"model": "GDN 1.3B","method": "INT4"}, "17.94 39.90 90.3 74.0 55.54"),
        ({"model": "GDN 1.3B","method": "Ours"}, "12.85 46.01 91.2 73.0 55.84"),
        ({"model": "GLA 1.3B","method": "FP32"}, "15.56 46.46 80.7 70.0 48.86"),
        ({"model": "GLA 1.3B","method": "INT4"}, "22.48 38.02 79.1 69.0 48.51"),
        ({"model": "GLA 1.3B","method": "Ours"}, "15.75 46.05 80.7 70.0 48.86"),
        ({"model": "Mamba2 1.3B","method": "FP32"}, "10.82 50.18 88.9 80.0 59.36"),
        ({"model": "Mamba2 1.3B","method": "INT4"}, "12.13 47.76 89.4 81.0 59.05"),
        ({"model": "Mamba2 1.3B","method": "Ours"}, "10.89 49.85 89.5 79.0 59.27"),
        ({"model": "RetNet 1.3B","method": "FP32"}, "17.00 43.08 83.3 72.0 48.14"),
        ({"model": "RetNet 1.3B","method": "INT4"}, "19.00 42.67 81.5 73.0 46.64"),
        ({"model": "RetNet 1.3B","method": "Ours"}, "17.84 42.42 82.5 72.0 48.07"),
    ],
    shots="0",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Main language modeling and zero-shot comparisons. Recall diagnostics and storage breakdowns are omitted. Other tables, figures and appendix results remain outside this extraction.")
