# Q369 | QTIP: Quantization with Trellises and Incoherence Processing

table(
    9, "Table 5",
    [
        {"benchmark": "Wikitext2","model": "Llama 1 7B"},
        {"benchmark": "Wikitext2","model": "Llama 1 13B"},
        {"benchmark": "Wikitext2","model": "Llama 1 30B"},
        {"benchmark": "Wikitext2","model": "Llama 1 65B"},
        {"benchmark": "C4","model": "Llama 1 7B"},
        {"benchmark": "C4","model": "Llama 1 13B"},
        {"benchmark": "C4","model": "Llama 1 30B"},
        {"benchmark": "C4","model": "Llama 1 65B"},
    ],
    [
        ({"method": "FP16","effective_bits": "16.0"}, "5.68 5.09 4.10 3.53 7.04 6.61 5.98 5.62"),
        ({"method": "GPTVQ","effective_bits": "4+0.13"}, "5.94 5.20 4.18 3.64 - - - -"),
        ({"method": "QUIP#","effective_bits": "4.00"}, "5.76 5.17 4.18 3.60 7.18 6.67 6.03 5.66"),
        ({"method": "QTIP","effective_bits": "4.00"}, "5.72 5.15 4.15 3.58 7.13 6.65 6.01 5.64"),
        ({"method": "GPTVQ","effective_bits": "3+0.13"}, "6.32 5.31 4.38 3.79 - - - -"),
        ({"method": "QUIP#","effective_bits": "3.00"}, "5.98 5.31 4.36 3.70 7.39 6.83 6.17 5.77"),
        ({"method": "QTIP","effective_bits": "3.00"}, "5.85 5.24 4.26 3.68 7.26 6.74 6.09 5.71"),
        ({"method": "GPTVQ","effective_bits": "2+0.13"}, "9.64 6.58 5.63 4.91 - - - -"),
        ({"method": "QUIP#","effective_bits": "2.00"}, "6.86 5.97 5.02 4.36 8.36 7.48 6.71 6.19"),
        ({"method": "QTIP","effective_bits": "2.00"}, "6.52 5.80 4.83 4.21 7.99 7.31 6.56 6.08"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Context 2048",
)

table(
    9, "Table 5",
    [
        {"benchmark": "Wikitext2","model": "Llama 2 7B"},
        {"benchmark": "Wikitext2","model": "Llama 2 13B"},
        {"benchmark": "Wikitext2","model": "Llama 2 70B"},
        {"benchmark": "C4","model": "Llama 2 7B"},
        {"benchmark": "C4","model": "Llama 2 13B"},
        {"benchmark": "C4","model": "Llama 2 70B"},
    ],
    [
        ({"method": "FP16","effective_bits": "16.0"}, "5.12 4.57 3.12 6.63 6.05 4.97"),
        ({"method": "AQLM","effective_bits": "4+(Y ≈0)"}, "5.21 4.65 3.19 6.75 6.14 5.03"),
        ({"method": "QUIP#","effective_bits": "4.00"}, "5.19 4.63 3.18 6.75 6.13 5.02"),
        ({"method": "QTIP","effective_bits": "4.00"}, "5.17 4.61 3.16 6.69 6.09 5.00"),
        ({"method": "AQLM","effective_bits": "3+(Y ≈0)"}, "5.38 4.78 3.36 7.01 6.33 5.17"),
        ({"method": "QUIP#","effective_bits": "3.00"}, "5.41 4.78 3.35 7.04 6.35 5.15"),
        ({"method": "QTIP","effective_bits": "3.00"}, "5.28 4.69 3.26 6.87 6.22 5.08"),
        ({"method": "AQLM","effective_bits": "2+(Y ≈0)"}, "6.14 5.33 3.83 8.09 7.19 5.62"),
        ({"method": "QUIP#","effective_bits": "2.00"}, "6.19 5.35 3.91 8.16 7.20 5.71"),
        ({"method": "QTIP","effective_bits": "2.00"}, "5.86 5.11 3.70 7.73 6.85 5.48"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Context 4096",
)

table(
    9, "Table 6",
    [
        {"benchmark": "ARCC","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARCE","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WINO","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","model": "Llama 2 70B","effective_bits": "16"}, "51.1 77.7 81.1 77.0"),
        ({"method": "FP16","model": "Llama 2 13B","effective_bits": "16"}, "45.6 73.3 73.5 69.6"),
        ({"method": "FP16","model": "Llama 2 7B","effective_bits": "16"}, "40.0 69.3 78.5 67.3"),
        ({"method": "AQLM","model": "Llama 2 70B","effective_bits": "4.14"}, "50.7 77.3 81.5 76.5"),
        ({"method": "AQLM","model": "Llama 2 13B","effective_bits": "3.94"}, "44.8 73.3 78.4 69.9"),
        ({"method": "AQLM","model": "Llama 2 7B","effective_bits": "4.04"}, "41.0 70.2 78.2 67.3"),
        ({"method": "QUIP#","model": "Llama 2 70B","effective_bits": "4"}, "50.5 77.7 81.4 77.3"),
        ({"method": "QUIP#","model": "Llama 2 13B","effective_bits": "4"}, "43.6 71.3 78.7 69.6"),
        ({"method": "QUIP#","model": "Llama 2 7B","effective_bits": "4"}, "40.4 68.6 78.5 67.4"),
        ({"method": "QTIP","model": "Llama 2 70B","effective_bits": "4"}, "50.0 77.8 81.3 76.9"),
        ({"method": "QTIP","model": "Llama 2 13B","effective_bits": "4"}, "44.8 73.6 78.9 69.9"),
        ({"method": "QTIP","model": "Llama 2 7B","effective_bits": "4"}, "40.0 68.9 78.4 67.1"),
        ({"method": "AQLM","model": "Llama 2 70B","effective_bits": "3.01"}, "50.3 78.0 80.7 75.3"),
        ({"method": "AQLM","model": "Llama 2 13B","effective_bits": "3.03"}, "42.8 72.9 78.5 68.8"),
        ({"method": "AQLM","model": "Llama 2 7B","effective_bits": "3.04"}, "38.5 66.8 77.3 65.4"),
        ({"method": "QUIP#","model": "Llama 2 70B","effective_bits": "3"}, "50.9 77.6 81.4 76.1"),
        ({"method": "QUIP#","model": "Llama 2 13B","effective_bits": "3"}, "44.0 72.5 78.4 69.1"),
        ({"method": "QUIP#","model": "Llama 2 7B","effective_bits": "3"}, "39.2 68.4 77.3 66.5"),
        ({"method": "QTIP","model": "Llama 2 70B","effective_bits": "3"}, "50.3 78.2 80.6 77.0"),
        ({"method": "QTIP","model": "Llama 2 13B","effective_bits": "3"}, "44.0 72.8 78.0 69.5"),
        ({"method": "QTIP","model": "Llama 2 7B","effective_bits": "3"}, "38.9 68.1 78.1 66.9"),
        ({"method": "AQLM","model": "Llama 2 70B","effective_bits": "2.07"}, "47.9 77.7 80.4 75.9"),
        ({"method": "AQLM","model": "Llama 2 13B","effective_bits": "1.97"}, "38.8 69.3 75.9 68.8"),
        ({"method": "AQLM","model": "Llama 2 7B","effective_bits": "2.02"}, "32.8 63.7 74.8 65.7"),
        ({"method": "QUIP#","model": "Llama 2 70B","effective_bits": "2"}, "47.6 77.1 79.5 74.6"),
        ({"method": "QUIP#","model": "Llama 2 13B","effective_bits": "2"}, "39.6 69.0 77.3 67.4"),
        ({"method": "QUIP#","model": "Llama 2 7B","effective_bits": "2"}, "35.2 65.3 75.4 64.9"),
        ({"method": "QTIP","model": "Llama 2 70B","effective_bits": "2"}, "48.0 76.3 80.2 75.1"),
        ({"method": "QTIP","model": "Llama 2 13B","effective_bits": "2"}, "41.4 70.8 77.3 67.6"),
        ({"method": "QTIP","model": "Llama 2 7B","effective_bits": "2"}, "35.7 65.6 75.9 64.7"),
    ],

)

table(
    10, "Table 7",
    [
        {"benchmark": "W2","metric": "Perplexity","direction": "lower","protocol": "Context 8192","model": "Llama 3 70B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","protocol": "Context 8192","model": "Llama 3 70B"},
        {"benchmark": "ARCC","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 70B"},
        {"benchmark": "ARCE","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 70B"},
        {"benchmark": "BOOLQ","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 70B"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 70B"},
        {"benchmark": "WINO","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 70B"},
        {"benchmark": "W2","metric": "Perplexity","direction": "lower","protocol": "Context 8192","model": "Llama 3 8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","protocol": "Context 8192","model": "Llama 3 8B"},
        {"benchmark": "ARCC","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 8B"},
        {"benchmark": "ARCE","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 8B"},
        {"benchmark": "BOOLQ","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 8B"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 8B"},
        {"benchmark": "WINO","metric": "Accuracy","direction": "higher","shots": "0","model": "Llama 3 8B"},
    ],
    [
        ({"method": "BF16","effective_bits": "16.0"}, "2.59 5.78 60.5 86.9 85.3 82.4 80.3 5.54 7.10 50.2 80.1 81.0 79.7 72.9"),
        ({"method": "QUIP#","effective_bits": "4.00"}, "2.99 5.96 35.0 67.3 84.7 71.9 76.7 5.81 7.32 50.2 79.7 81.3 79.7 73.1"),
        ({"method": "QTIP","effective_bits": "4.00"}, "2.75 5.83 56.1 83.9 85.8 81.3 80.6 5.67 7.20 50.2 79.6 79.5 79.4 73.4"),
        ({"method": "QUIP#","effective_bits": "3.00"}, "3.59 6.18 31.1 36.6 85.7 58.8 76.4 6.27 7.71 46.4 77.4 79.9 77.9 72.9"),
        ({"method": "QTIP","effective_bits": "3.00"}, "3.18 5.98 48.6 77.8 85.0 77.8 79.7 6.01 7.48 49.2 79.3 80.0 79.2 74.5"),
        ({"method": "QUIP#","effective_bits": "2.00"}, "5.77 7.46 18.3 32.2 82.1 54.7 68.9 7.84 9.06 39.2 72.9 76.6 75.6 68.2"),
        ({"method": "QTIP","effective_bits": "2.00"}, "4.97 6.80 28.0 35.2 83.6 57.1 72.6 7.33 8.62 44.2 75.2 76.7 77.6 70.7"),
    ],

)

table(
    10, "Table 8",
    [
        {"benchmark": "W2","metric": "Perplexity","direction": "lower","protocol": "Context 8192"},
        {"benchmark": "ARCC","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "ARCE","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "HSWAG","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
    ],
    [
        ({"method": "META \"FP8\" 16 ATTN. / 8 MLP","model": "Llama 3.1 405B Instruct","mixed_precision": "16 ATTN. / 8 MLP"}, "1.70 61.6 81.4 67.1 83.8"),
        ({"method": "QTIP","model": "Llama 3.1 405B Instruct","effective_bits": "4"}, "1.79 61.3 80.9 66.7 84.2"),
        ({"method": "QTIP","model": "Llama 3.1 405B Instruct","effective_bits": "3"}, "2.05 61.5 81.4 66.8 83.5"),
        ({"method": "QTIP","model": "Llama 3.1 405B Instruct","effective_bits": "2"}, "3.29 60.7 81.1 65.4 82.2"),
        ({"method": "BF16","model": "Llama 3.1 70B Instruct","effective_bits": "16"}, "3.52 56.7 75.6 61.5 82.8"),
        ({"method": "QTIP","model": "Llama 3.1 70B Instruct","effective_bits": "4"}, "3.73 56.3 75.8 61.4 83.0"),
        ({"method": "QTIP","model": "Llama 3.1 70B Instruct","effective_bits": "3"}, "4.12 55.1 75.1 60.8 82.6"),
        ({"method": "QTIP","model": "Llama 3.1 70B Instruct","effective_bits": "2"}, "5.08 54.4 72.6 59.4 82.5"),
        ({"method": "PV-TUNING","model": "Llama 3.1 70B Instruct","effective_bits": "2.01"}, "5.70 52.7 72.2 60.2 82.6"),
        ({"method": "BF16","model": "Llama 3.1 8B Instruct","effective_bits": "16"}, "6.50 51.6 77.8 57.7 80.0"),
        ({"method": "QTIP","model": "Llama 3.1 8B Instruct","effective_bits": "4"}, "6.61 50.7 78.0 57.5 80.1"),
        ({"method": "QTIP","model": "Llama 3.1 8B Instruct","effective_bits": "3"}, "6.80 50.4 77.7 56.9 79.3"),
        ({"method": "QTIP","model": "Llama 3.1 8B Instruct","effective_bits": "2"}, "7.82 45.1 75.6 54.5 79.0"),
        ({"method": "PV-TUNING","model": "Llama 3.1 8B Instruct","effective_bits": "2.07"}, "8.45 46.2 75.4 54.4 78.7"),
    ],

)

table(
    10, "Table 9",
    [
        {"benchmark": "W2","metric": "Perplexity","direction": "lower","protocol": "Context 8192"},
        {"benchmark": "ARCC","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "ARCE","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "HSWAG","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","evaluator": "LM Eval 0.4.4 standard"},
    ],
    [
        ({"method": "BF16","model": "Llama 3.2 3B Instruct","notes": "Size 6 GB"}, "9.58 43.3 74.3 52.2 75.7"),
        ({"method": "QTIP","model": "Llama 3.2 3B Instruct","notes": "Size 2.1 GB","weight_bits": "4"}, "9.77 43.5 74.3 51.9 75.1"),
        ({"method": "BF16","model": "Llama 3.2 1B Instruct","notes": "Size 2.4 GB"}, "11.57 36.0 68.5 45.2 74.2"),
        ({"method": "QTIP","model": "Llama 3.2 1B Instruct","notes": "Size 0.97 GB","weight_bits": "4"}, "11.93 34.8 68.4 44.5 73.3"),
    ],

)

coverage("Extracted Table 5 (p. 9), Table 6 (p. 9), Table 7 (p. 10), Table 8 (p. 10), Table 9 (p. 10). Table 5 resolves X and Y by context panel. W2 is the printed short label. Code design and throughput studies on earlier pages remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
