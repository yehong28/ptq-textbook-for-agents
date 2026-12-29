# arXiv | 2502.12346

table(
    6, "Table 1",
    [
        {"benchmark": "SST-2","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WSC","metric": "F1","direction": "higher"},
        {"benchmark": "MultiRC","metric": "Score","direction": "higher"},
        {"benchmark": "COPA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ReCoRD","metric": "F1","direction": "higher"},
        {"benchmark": "SQuAD","metric": "F1","direction": "higher"},
        {"benchmark": "DROP","metric": "F1","direction": "higher"},
    ],
    [
        ({"method": "FO","format": "FP W32A32","weight_bits": "32","activation_bits": "32"}, "95.41 63.73 63.46 65.10 86.00 81.00 90.71 51.38"),
        ({"method": "MeZO","format": "FP W32A32","weight_bits": "32","activation_bits": "32"}, "94.80 54.60 58.80 62.60 82.70 70.80 72.50 46.80"),
        ({"method": "FO","format": "FP W8A8","weight_bits": "8","activation_bits": "8"}, "91.63 63.90 49.00 58.00 79.00 72.50 72.68 23.46"),
        ({"method": "QuZO","format": "FP W8A8","weight_bits": "8","activation_bits": "8"}, "91.05 55.59 65.38 57.10 80.00 76.80 76.38 30.17"),
        ({"method": "FO","format": "INT W8A8","weight_bits": "8","activation_bits": "8"}, "90.81 52.34 61.53 50.60 62.00 74.83 70.13 20.06"),
        ({"method": "SmoothQuant","format": "INT W8A8","weight_bits": "8","activation_bits": "8"}, "91.05 66.78 59.51 61.50 72.02 79.10 73.07 29.94"),
        ({"method": "LLM.int8()","format": "INT W8A8","weight_bits": "8","activation_bits": "8"}, "88.04 62.56 57.75 55.61 80.02 80.61 76.34 20.15"),
        ({"method": "QuZO","format": "INT W8A8","weight_bits": "8","activation_bits": "8"}, "92.00 61.01 63.46 60.00 81.00 79.00 77.71 30.11"),
        ({"method": "FO","format": "INT/FP W4A8","weight_bits": "4","activation_bits": "8"}, "86.35 47.29 60.57 51.90 62.04 73.21 30.01 10.06"),
        ({"method": "MinMax","format": "INT/FP W4A8","weight_bits": "4","activation_bits": "8"}, "88.1 59.91 41.28 53.21 82.51 80.97 50.07 24.71"),
        ({"method": "LLM-FP4","format": "INT/FP W4A8","weight_bits": "4","activation_bits": "8"}, "91.20 66.82 61.38 58.81 82.90 81.25 51.07 24.99"),
        ({"method": "QuZO","format": "INT/FP W4A8","weight_bits": "4","activation_bits": "8"}, "91.62 54.87 62.28 60.60 80.01 78.20 68.12 21.80"),
    ],
    model="LLaMa-2 7B",
    training="Full-parameter fine-tuning",
)

table(
    7, "Table 2",
    [
        {"benchmark": "SST-2","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MultiRC","metric": "Score","direction": "higher"},
        {"benchmark": "ReCoRD","metric": "F1","direction": "higher"},
        {"benchmark": "SQuAD","metric": "F1","direction": "higher"},
        {"benchmark": "DROP","metric": "F1","direction": "higher"},
    ],
    [
        ({"model": "LLaMa2-7B","method": "FO (LoRA)","format": "8bit","training": "INT8 gradient"}, "91.97 45.60 80.10 56.13 20.93"),
        ({"model": "LLaMa2-7B","method": "MeZO (LoRA)","format": "8bit","training": "FP32 gradient"}, "88.17 63.60 80.60 86.96 37.23"),
        ({"model": "LLaMa2-7B","method": "QuZO (LoRA)","format": "8bit","training": "INT8 gradient"}, "90.36 60.00 80.80 79.97 36.11"),
        ({"model": "OPT-1.3B","method": "FO (LoRA)","format": "8bit","training": "INT8 gradient"}, "91.97 55.30 70.50 71.92 18.35"),
        ({"model": "OPT-1.3B","method": "MeZO (LoRA)","format": "8bit","training": "FP32 gradient"}, "89.56 57.30 70.80 68.11 18.53"),
        ({"model": "OPT-1.3B","method": "QuZO (LoRA)","format": "8bit","training": "INT8 gradient"}, "88.76 55.90 70.20 66.53 23.17"),
        ({"model": "OPT-1.3B","method": "FO (LoRA)","format": "4bit","training": "INT4 gradient"}, "53.89 55.55 17.20 28.20 10.00"),
        ({"model": "OPT-1.3B","method": "MeZO (LoRA)","format": "4bit","training": "FP32 gradient"}, "90.48 54.10 69.50 70.93 20.53"),
        ({"model": "OPT-1.3B","method": "QuZO (LoRA)","format": "4bit","training": "INT4 gradient"}, "87.84 56.20 68.90 68.13 21.92"),
    ],

)

table(
    7, "Table 3",
    [
        {"benchmark": "ReCoRD","metric": "F1","direction": "higher"},
        {"benchmark": "SQuAD","metric": "F1","direction": "higher"},
        {"benchmark": "DROP","metric": "F1","direction": "higher"},
    ],
    [
        ({"method": "FO","format": "8-Bit"}, "81.70 63.23 25.90"),
        ({"method": "MeZO","format": "8-Bit"}, "82.10 63.71 25.20"),
        ({"method": "QuZO","format": "8-Bit"}, "82.20 78.19 37.61"),
        ({"method": "FO","format": "4-Bit"}, "82.00 62.27 25.31"),
        ({"method": "MeZO","format": "4-Bit"}, "82.30 62.62 25.33"),
        ({"method": "QuZO","format": "4-Bit"}, "82.10 73.79 27.32"),
    ],
    model="LLaMa2-13B",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 7). Tables 6–7 supply task metrics. MultiRC has no entry there and is labeled Score. Table 2 separates the model format from gradient precision. Memory comparisons are excluded. Other tables, figures and appendix results remain outside this extraction.")
