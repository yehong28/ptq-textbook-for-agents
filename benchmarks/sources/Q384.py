# Q384 | Compressing Large Language Models using Low Rank and Low Precision Decomposition

table(
    8, "Table 1",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "CALDERA (7B)","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "7.36 9.47 64.6 66.4 73.7 60.8 31.7"),
        ({"method": "CALDERA (7B)","model": "LLaMa-2 7B","effective_bits": "2.1","protocol": "Rank 64, BL = BR 4"}, "7.37 9.74 63.7 62.1 72.3 60.9 31.7"),
        ({"method": "CALDERA (7B)","model": "LLaMa-2 7B","effective_bits": "2.2","protocol": "Rank 128, BL = BR 4"}, "6.76 8.83 63.8 59.9 75.1 65.1 34.6"),
        ({"method": "CALDERA (7B)","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 256, BL = BR 4"}, "6.19 8.14 66.0 60.6 75.6 63.6 34.0"),
        ({"method": "QuIP# (7B, No FT)","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "7.73 10.0 63.1 66.8 71.7 63.2 31.7"),
        ({"method": "QuIP# (7B, No FT)","model": "LLaMa-2 7B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "8.23 10.8 61.7 57.8 69.6 61.2 29.9"),
        ({"method": "CALDERA (13B)","model": "LLaMa-2 13B","effective_bits": "2.08","protocol": "Rank 64, BL = BR 4"}, "6.04 7.98 66.9 61.0 76.0 69.5 37.2"),
        ({"method": "CALDERA (13B)","model": "LLaMa-2 13B","effective_bits": "2.16","protocol": "Rank 128, BL = BR 4"}, "5.72 7.66 67.9 58.5 76.0 68.5 38.7"),
        ({"method": "CALDERA (13B)","model": "LLaMa-2 13B","effective_bits": "2.32","protocol": "Rank 256, BL = BR 4"}, "5.41 7.21 66.9 62.1 76.2 70.3 40.4"),
        ({"method": "QuIP# (13B, No FT)","model": "LLaMa-2 13B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "6.06 8.07 63.6 54.5 74.2 68.7 36.2"),
        ({"method": "CALDERA (70B)","model": "LLaMa-2 70B","effective_bits": "2.1","protocol": "Rank 128, BL = BR 4"}, "4.11 5.95 75.5 69.3 79.8 76.9 47.7"),
        ({"method": "CALDERA (70B)","model": "LLaMa-2 70B","effective_bits": "2.2","protocol": "Rank 256, BL = BR 4"}, "3.98 5.76 77.6 71.5 79.8 79.5 47.4"),
        ({"method": "QuIP# (70B, No FT)","model": "LLaMa-2 70B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "4.16 6.01 74.2 70.0 78.8 77.9 48.6"),
        ({"method": "Unquantized (7B)","model": "LLaMa-2 7B","effective_bits": "16","protocol": "Rank 0, BL = BR —"}, "5.12 6.63 67.3 63.2 78.5 69.3 40.0"),
        ({"method": "Unquantized (13B)","model": "LLaMa-2 13B","effective_bits": "16","protocol": "Rank 0, BL = BR —"}, "4.57 6.05 69.5 61.7 78.8 73.2 45.6"),
        ({"method": "Unquantized (70B)","model": "LLaMa-2 70B","effective_bits": "16","protocol": "Rank 0, BL = BR —"}, "3.12 4.97 77.0 67.9 81.1 77.7 51.1"),
    ],
    shots="0",
)

table(
    8, "Table 2",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "9.22 10.5 68.9 63.9 72.9 69.9 36.5"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.1","protocol": "Rank 64, BL = BR 4"}, "10.6 11.8 66.9 58.5 71.8 68.2 34.3"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.2","protocol": "Rank 128, BL = BR 4"}, "9.21 10.5 67.6 69.7 74.4 71.8 36.3"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 256, BL = BR 4"}, "8.22 9.56 69.7 65.0 75.1 73.2 40.0"),
        ({"method": "QuIP# (No FT)","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "10.9 11.8 66.5 57.0 69.6 63.8 31.0"),
        ({"method": "QuIP# (No FT)","model": "LLaMa-3 8B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "13.8 15.6 63.2 52.7 67.6 57.6 28.2"),
        ({"method": "Unquantized","model": "LLaMa-3 8B","effective_bits": "16","protocol": "Rank 0, BL = BR —"}, "5.54 7.01 73.5 68.6 79.7 80.1 50.2"),
    ],
    shots="0",
)

table(
    9, "Table 3",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "CALDERA","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "6.22 8.23 64.2 63.2 76.1 63.4 34.7"),
        ({"method": "CALDERA","model": "LLaMa-2 7B","effective_bits": "2.1","protocol": "Rank 64, BL = BR 4"}, "6.30 8.32 64.6 65.7 75.4 63.3 35.4"),
        ({"method": "CALDERA","model": "LLaMa-2 7B","effective_bits": "2.2","protocol": "Rank 128, BL = BR 4"}, "6.09 8.06 65.1 61.0 76.5 65.1 35.6"),
        ({"method": "CALDERA","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 256, BL = BR 4"}, "5.84 7.75 65.7 60.6 76.5 64.6 35.9"),
        ({"method": "QuIP#*","model": "LLaMa-2 7B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "6.32 8.31 64.9 66.4 75.0 65.2 34.5"),
        ({"method": "QuIP#*","model": "LLaMa-2 7B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "6.58 8.62 64.4 53.4 75.0 64.8 34.0"),
    ],
    shots="0",
    training="RHT fine-tuning comparison, QuIP# marked with footnote 1",
)

table(
    9, "Table 4",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "7.63 8.9 70.3 70.8 75.4 72.4 39.0"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.1","protocol": "Rank 64, BL = BR 4"}, "8.06 9.34 69.5 64.3 76.0 71.5 40.0"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.2","protocol": "Rank 128, BL = BR 4"}, "7.76 9.02 69.4 63.9 76.0 73.7 41.8"),
        ({"method": "CALDERA","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 256, BL = BR 4"}, "7.34 8.68 70.3 70.4 76.5 73.6 42.3"),
        ({"method": "QuIP#*","model": "LLaMa-3 8B","effective_bits": "2.4","protocol": "Rank 64, BL = BR 16"}, "7.92 9.15 68.4 58.1 74.9 72.3 40.4"),
        ({"method": "QuIP#*","model": "LLaMa-3 8B","effective_bits": "2","protocol": "Rank 0, BL = BR —"}, "8.44 9.75 67.5 57.8 72.9 67.6 37.3"),
    ],
    shots="0",
    training="RHT fine-tuning comparison, QuIP# marked with footnote 1",
)

table(
    10, "Table 5",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "LLaMa-2 7B"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher","model": "LLaMa-2 7B"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher","model": "LLaMa-2 7B"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "LLaMa-3 8B"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher","model": "LLaMa-3 8B"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher","model": "LLaMa-3 8B"},
    ],
    [
        ({"method": "CALDERA","protocol": "Rank 64, BQ 2, BL = BR 16, RHT FT No","effective_bits": "2.4"}, "6.06 82.31 84.06 7.91 84.48 85.56"),
        ({"method": "CALDERA","protocol": "Rank 64, BQ 2, BL = BR 16, RHT FT Yes","effective_bits": "2.4"}, "5.89 85.19 85.32 7.88 86.28 88.16"),
        ({"method": "CALDERA","protocol": "Rank 64, BQ 2, BL = BR 4, RHT FT No","effective_bits": "2.4"}, "6.01 81.23 84.06 8.33 85.56 88.40"),
        ({"method": "CALDERA","protocol": "Rank 64, BQ 2, BL = BR 4, RHT FT Yes","effective_bits": "2.4"}, "5.91 85.56 83.42 7.96 87.00 88.40"),
        ({"method": "CALDERA","protocol": "Rank 128, BQ 2, BL = BR 4, RHT FT No","effective_bits": "2.5"}, "5.84 83.75 85.32 7.84 84.84 88.63"),
        ({"method": "CALDERA","protocol": "Rank 128, BQ 2, BL = BR 4, RHT FT Yes","effective_bits": "2.5"}, "5.77 84.12 85.00 7.68 86.64 88.00"),
        ({"method": "CALDERA","protocol": "Rank 256, BQ 2, BL = BR 4, RHT FT No","effective_bits": "2.7"}, "5.61 83.75 85.4 7.44 86.28 88.08"),
        ({"method": "CALDERA","protocol": "Rank 256, BQ 2, BL = BR 4, RHT FT Yes","effective_bits": "2.7"}, "5.55 86.28 84.93 7.44 85.20 89.19"),
        ({"method": "LoftQ","protocol": "Rank 64, BQ 2, BL = BR 16, RHT FT —","effective_bits": "2.4"}, "7.85 - - - - -"),
        ({"method": "LoftQ","protocol": "Rank 64, BQ 2.5, BL = BR 16, RHT FT —","effective_bits": "2.9"}, "5.78 - - - - -"),
        ({"method": "LQ-LoRA","protocol": "Rank 64, BQ 2.75, BL = BR 8, RHT FT —","effective_bits": "2.95"}, "5.67 - 72.4 - - -"),
    ],

)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8), Table 3 (p. 9), Table 4 (p. 9), Table 5 (p. 10). Rank and factor precisions distinguish configurations with equal average bits. Throughput remains untranscribed. Other tables, figures and appendix results remain outside this extraction.")
