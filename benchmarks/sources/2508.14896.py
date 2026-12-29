# arXiv | 2508.14896

table(
    6, "Table 1",
    [
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Hellaswag","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "LLaDA-8B","method": "FP Model"}, "69.9 74.6 46.4 71.1 70.7 65.7 65.5"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "69.7 73.9 47.9 72.5 70.4 64.7 65.3"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "67.3 70.3 44.5 73.4 68.4 65.6 63.2"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "67.2 73.3 45.7 71.1 68.8 63.5 63.7"),
        ({"method": "AWQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "66.4 69.2 42.8 71.8 66.4 64.0 61.8"),
        ({"model": "LLaDA-8B-Instruct","method": "FP Model"}, "70.2 71.3 54.3 75.9 68.6 64.0 65.7"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "69.2 74.2 54.8 77.5 68.3 63.4 66.0"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "68.8 71.0 53.3 76.1 68.1 63.4 64.9"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "67.4 73.7 50.7 76.4 66.7 62.1 64.1"),
        ({"method": "AWQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "66.3 69.8 50.5 74.7 66.4 62.3 63.1"),
    ],

)

table(
    6, "Table 2",
    [
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "LLaDA-8B","method": "FP Model"}, "69.9 74.6 46.4 71.1 65.7 65.5"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "67.7 70.8 45.5 70.5 65.0 63.9"),
        ({"method": "QuaRot","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "68.6 71.1 45.2 70.8 66.1 64.4"),
        ({"method": "DuQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "67.9 70.4 45.9 71.4 66.0 64.3"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "49.4 58.8 29.2 40.9 27.1 41.1"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "63.4 68.1 43.7 69.2 61.8 59.2"),
        ({"method": "DuQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "64.9 69.3 42.8 70.0 64.0 62.2"),
        ({"model": "LLaDA-8B-Instruct","method": "FP Model"}, "70.2 71.3 54.3 75.9 64.0 67.1"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "69.6 72.1 53.5 75.9 64.0 67.0"),
        ({"method": "QuaRot","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "69.1 71.3 54.1 76.2 64.1 67.0"),
        ({"method": "DuQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "68.8 71.8 54.6 76.2 63.6 67.0"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "52.3 65.1 34.0 54.0 32.8 47.7"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "65.2 69.8 51.3 75.1 61.1 64.5"),
        ({"method": "DuQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "66.4 72.2 52.7 74.8 61.2 65.4"),
    ],

)

table(
    7, "Table 3",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "4","protocol": "Generation length 256"},
        {"benchmark": "Math","metric": "Accuracy","direction": "higher","shots": "0","protocol": "Generation length 256"},
        {"benchmark": "Math average","metric": "Accuracy","direction": "higher","protocol": "Generation length 256"},
        {"benchmark": "HumanEval","metric": "Pass@1","direction": "higher","shots": "0","protocol": "Generation length 512"},
        {"benchmark": "MBPP","metric": "Pass@1","direction": "higher","shots": "3","protocol": "Generation length 512"},
        {"benchmark": "Code average","metric": "Pass@1","direction": "higher","protocol": "Generation length 512"},
    ],
    [
        ({"model": "LLaDA-8B","method": "FP Model"}, "69.7 21.3 45.5 32.9 39.4 36.2"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "68.5 21.3 44.9 28.7 39.4 34.0"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "67.4 20.6 44.0 29.9 37.2 33.5"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "63.3 13.4 38.4 26.2 35.4 30.8"),
        ({"method": "AWQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B","group_size": "128"}, "64.3 17.0 40.6 28.1 34.2 31.1"),
        ({"model": "LLaDA-8B-Instruct","method": "FP Model"}, "78.5 33.5 56.0 37.8 37.4 37.6"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "78.8 32.4 55.6 36.6 33.8 35.2"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "78.9 33.6 56.2 37.1 35.6 36.4"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "76.4 30.0 53.2 34.2 30.0 32.1"),
        ({"method": "AWQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "LLaDA-8B-Instruct","group_size": "128"}, "76.3 30.1 53.2 34.1 31.8 33.0"),
    ],

)

table(
    7, "Table 4",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "4","protocol": "Generation length 256"},
        {"benchmark": "Math","metric": "Accuracy","direction": "higher","shots": "0","protocol": "Generation length 256"},
        {"benchmark": "Math average","metric": "Accuracy","direction": "higher","protocol": "Generation length 256"},
        {"benchmark": "HumanEval","metric": "Pass@1","direction": "higher","shots": "0","protocol": "Generation length 512"},
        {"benchmark": "MBPP","metric": "Pass@1","direction": "higher","shots": "3","protocol": "Generation length 512"},
        {"benchmark": "Code average","metric": "Pass@1","direction": "higher","protocol": "Generation length 512"},
    ],
    [
        ({"model": "LLaDA-8B","method": "FP Model"}, "69.7 21.3 45.5 32.9 39.4 36.2"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "69.4 20.2 44.8 27.4 40.2 33.8"),
        ({"method": "QuaRot","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "69.9 20.7 45.3 31.7 40.6 36.2"),
        ({"method": "DuQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B"}, "70.7 20.7 45.7 33.5 38.8 36.2"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "0.3 2.0 1.2 0.0 0.0 0.0"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "62.9 15.2 39.1 23.8 34.6 29.2"),
        ({"method": "DuQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B"}, "64.4 14.8 39.6 25.6 33.6 29.6"),
        ({"model": "LLaDA-8B-Instruct","method": "FP Model"}, "78.5 33.5 56.0 37.8 37.4 37.6"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "78.2 33.3 55.7 37.2 37.1 38.6"),
        ({"method": "QuaRot","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "78.9 33.1 56.0 35.4 36.6 36.0"),
        ({"method": "DuQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "LLaDA-8B-Instruct"}, "78.1 33.3 55.7 37.2 37.4 37.3"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "2.7 2.4 2.6 0.0 0.6 0.3"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "75.1 29.9 52.5 32.3 32.8 32.6"),
        ({"method": "DuQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaDA-8B-Instruct"}, "77.3 30.7 54.0 34.8 29.2 32.0"),
    ],

)

table(
    8, "Table 5",
    [
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Dream-7B","method": "FP Model"}, "68.4 74.4 59.0 83.1 71.2"),
        ({"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "Dream-7B","group_size": "128"}, "68.2 73.9 58.1 82.1 70.6"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "Dream-7B","group_size": "128"}, "65.2 69.6 55.8 82.0 68.2"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Dream-7B","group_size": "128"}, "63.3 69.6 49.9 73.4 64.1"),
        ({"method": "AWQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Dream-7B","group_size": "128"}, "62.8 67.7 50.6 74.5 63.9"),
    ],

)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 7), Table 5 (p. 8). Question answering and mathematics use accuracy, and code generation uses Pass@1. The authors’ task-group averages are preserved. Relative Drop columns are excluded. Other tables, figures and appendix results remain outside this extraction.")
