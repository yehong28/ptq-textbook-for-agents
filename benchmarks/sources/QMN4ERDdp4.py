# ICLR | QMN4ERDdp4

table(
    8, "Table 3",
    [
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","model": "LLaMA-3.1-8B"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","model": "LLaMA-3.1-8B"},
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","model": "LLaMA-3.2-3B"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","model": "LLaMA-3.2-3B"},
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","model": "Mistral-7B-v0.3"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","model": "Mistral-7B-v0.3"},
    ],
    [
        ({"method": "Pre-trained","format": "16 bits"}, "70.78 6.22 64.99 3.18 70.49 13.72"),
        ({"method": "Fine-tuned","format": "16 bits"}, "71.84 59.74 66.43 44.80 71.87 54.51"),
        ({"method": "GPTQ MagR","format": "4 bits"}, "69.11 2.58 64.43 3.34 69.54 10.39"),
        ({"method": "CLoQ","format": "4 bits"}, "69.58 53.83 65.48 39.27 71.32 52.01"),
        ({"method": "SHiRA","format": "4 bits"}, "71.07 54.36 63.10 40.71 70.88 51.02"),
        ({"method": "LoCA","format": "4 bits"}, "71.45 54.36 65.59 40.33 71.55 47.99"),
        ({"method": "SSH","format": "4 bits"}, "70.75 53.98 65.83 39.80 71.57 47.99"),
        ({"method": "QWHA","format": "4 bits"}, "71.50 56.10 66.11 41.47 71.70 53.68"),
        ({"method": "GPTQ MagR","format": "3 bits"}, "67.76 2.65 61.49 2.43 67.57 1.29"),
        ({"method": "CLoQ","format": "3 bits"}, "68.71 53.75 64.35 39.20 69.91 46.25"),
        ({"method": "SHiRA","format": "3 bits"}, "69.68 45.49 62.90 35.33 69.36 46.70"),
        ({"method": "LoCA","format": "3 bits"}, "70.21 53.15 63.30 36.69 69.64 46.10"),
        ({"method": "SSH","format": "3 bits"}, "69.86 50.34 63.57 38.13 69.65 47.15"),
        ({"method": "QWHA","format": "3 bits"}, "70.50 55.34 64.80 39.58 70.22 47.84"),
        ({"method": "GPTQ MagR","format": "2 bits"}, "41.00 0.45 42.90 0.08 45.91 0.00"),
        ({"method": "CLoQ","format": "2 bits"}, "56.49 33.89 54.89 26.53 61.80 33.36"),
        ({"method": "SHiRA","format": "2 bits"}, "51.84 27.74 52.91 22.59 59.08 33.57"),
        ({"method": "LoCA","format": "2 bits"}, "56.71 33.97 53.87 23.88 62.03 33.89"),
        ({"method": "SSH","format": "2 bits"}, "56.06 30.55 54.01 25.77 62.31 32.06"),
        ({"method": "QWHA","format": "2 bits"}, "60.98 37.83 57.03 29.11 63.84 35.33"),
    ],
    unit="%",
)

table(
    9, "Table 4",
    [
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","format": "4 bits"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","format": "4 bits"},
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","format": "3 bits"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","format": "3 bits"},
        {"benchmark": "CSQA","metric": "Accuracy","direction": "higher","format": "2 bits"},
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher","format": "2 bits"},
    ],
    [
        ({"method": "WHA","training": "QA Init. ✗, Refine. ✗, Selection Random"}, "66.00 40.94 63.53 37.60 54.03 24.41"),
        ({"method": "WHA","training": "QA Init. ✓, Refine. ✓, Selection Random"}, "65.91 40.71 63.91 37.30 54.48 24.48"),
        ({"method": "WHA","training": "QA Init. ✓, Refine. ✓, Selection Magnitude"}, "66.07 41.01 64.52 36.69 56.49 28.12"),
        ({"method": "WHA","training": "QA Init. ✓, Refine. ✓, Selection LoCA"}, "65.75 40.94 63.73 36.92 53.93 21.15"),
        ({"method": "WHA","training": "QA Init. ✓, Refine. ✓, Selection SSH"}, "65.96 40.78 62.92 36.92 54.20 27.14"),
        ({"method": "WHA","training": "QA Init. ✓, Refine. ✓, Selection AdaAlloc"}, "66.11 41.47 64.80 39.58 57.03 29.11"),
        ({"method": "DCA","training": "QA Init. ✓, Refine. ✓, Selection AdaAlloc"}, "65.54 39.72 64.77 37.30 55.95 27.29"),
        ({"method": "DHA","training": "QA Init. ✓, Refine. ✓, Selection AdaAlloc"}, "65.92 40.84 64.35 38.89 56.05 27.52"),
        ({"method": "Sparse","training": "QA Init. ✓, Refine. ✓, Selection AdaAlloc"}, "65.60 40.94 63.43 37.53 55.97 26.54"),
    ],
    model="LLaMA-3.2-3B",
    unit="%",
)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 9). Bit counts are the table's model labels. Table 3 uses method labels without repeating adapter properties. Layer error and timing results are omitted. Other tables, figures and appendix results remain outside this extraction.")
