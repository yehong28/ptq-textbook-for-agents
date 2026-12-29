# ICLR | cDud0Ztrwv

table(
    6, "Table 1",
    [
        {"benchmark": "FineWeb-Edu","split": "validation","metric": "CE","direction": "lower","format": "FP"},
        {"benchmark": "FineWeb-Edu","split": "validation","metric": "CE","direction": "lower","format": "W4A16"},
        {"benchmark": "FineWeb-Edu","split": "validation","metric": "CE","direction": "lower","format": "W4A4"},
        {"benchmark": "FineWeb-Edu","split": "validation","metric": "CE","direction": "lower","format": "W4A4KV4"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "FP"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "W4A16"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "W4A4"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "W4A4KV4"},
    ],
    [
        ({"model": "Qwen3-like 0.3B","method": "AdamW"}, "2.949 2.992 3.454 3.462 26.97 28.58 47.46 47.73"),
        ({"model": "Qwen3-like 0.3B","method": "OSP"}, "2.857 3.017 3.447 3.470 24.58 28.87 46.70 47.86"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Frob"}, "2.858 2.913 3.135 3.146 24.32 25.97 33.34 33.79"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Spec"}, "2.975 3.012 3.157 3.164 27.86 29.65 34.98 35.27"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Obl"}, "2.859 2.910 3.123 3.132 23.89 25.57 32.08 32.44"),
        ({"model": "Qwen3-like 0.6B","method": "AdamW"}, "2.692 2.748 3.739 3.751 19.65 20.94 60.04 61.66"),
        ({"model": "Qwen3-like 0.6B","method": "OSP"}, "2.645 2.797 3.219 3.238 18.51 21.28 32.15 32.76"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Frob"}, "2.683 2.731 3.078 3.088 19.16 20.31 30.23 30.59"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Spec"}, "2.840 2.868 3.064 3.070 22.41 23.25 28.96 29.21"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Obl"}, "2.682 2.722 3.049 3.056 19.63 20.86 29.99 30.25"),
        ({"model": "Qwen3-like 1.7B","method": "AdamW"}, "2.412 2.500 6.562 6.552 13.94 15.71 1728.91 1666.52"),
        ({"model": "Qwen3-like 1.7B","method": "OSP"}, "2.381 2.674 3.498 3.521 13.41 17.41 40.31 41.45"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Frob"}, "2.424 2.459 3.129 3.136 13.73 14.33 30.61 30.90"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Spec"}, "2.614 2.637 2.908 2.907 16.86 17.40 23.70 23.84"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Obl"}, "2.425 2.456 3.134 3.141 13.78 14.29 31.94 32.40"),
    ],
    protocol="RTN quantization",
)

table(
    7, "Table 2",
    [
        {"benchmark": "Eight-task average","metric": "Score","direction": "higher","format": "FP"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","format": "FP"},
        {"benchmark": "Eight-task average","metric": "Score","direction": "higher","format": "W4A4"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","format": "W4A4"},
        {"benchmark": "Eight-task average","metric": "Score","direction": "higher","format": "W4A4KV4"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","format": "W4A4KV4"},
    ],
    [
        ({"model": "Qwen3-like 0.3B","method": "AdamW"}, "43.50 23.32 41.81 23.10 41.75 22.91"),
        ({"model": "Qwen3-like 0.3B","method": "OSP"}, "45.55 23.68 43.33 23.58 42.92 23.08"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Frob"}, "45.39 23.19 43.41 23.46 43.75 23.91"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Spec"}, "44.18 23.25 42.67 23.28 42.98 23.34"),
        ({"model": "Qwen3-like 0.3B","method": "QuantRet-Obl"}, "44.60 23.59 43.64 23.29 44.03 23.19"),
        ({"model": "Qwen3-like 0.6B","method": "AdamW"}, "47.66 24.42 43.39 23.12 43.43 23.14"),
        ({"model": "Qwen3-like 0.6B","method": "OSP"}, "47.84 25.25 43.96 23.16 43.90 23.16"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Frob"}, "48.49 24.58 47.28 23.89 47.11 23.68"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Spec"}, "46.54 23.06 45.18 23.04 45.69 23.16"),
        ({"model": "Qwen3-like 0.6B","method": "QuantRet-Obl"}, "49.11 23.99 47.06 25.21 47.45 25.47"),
        ({"model": "Qwen3-like 1.7B","method": "AdamW"}, "54.26 25.26 40.19 23.39 40.16 23.52"),
        ({"model": "Qwen3-like 1.7B","method": "OSP"}, "54.53 25.15 48.95 23.14 48.79 23.37"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Frob"}, "55.79 25.10 50.41 25.07 50.38 24.69"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Spec"}, "50.92 25.99 49.45 25.64 49.03 25.25"),
        ({"model": "Qwen3-like 1.7B","method": "QuantRet-Obl"}, "54.71 25.17 49.83 24.88 49.76 25.10"),
    ],
    unit="%",
    shots="0",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7). MMLU is excluded from the eight-task average. Prediction changes, component studies and additional PTQ methods are omitted. Other tables, figures and appendix results remain outside this extraction.")
