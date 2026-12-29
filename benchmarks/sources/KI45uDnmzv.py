# KI45uDnmzv  Published as a conference paper at ICLR 2025

table(8, "Table 1", [
    {"model":"Vim-T"},
    {"model":"Vim-T †"},
    {"model":"Vim-S"},
    {"model":"Vim-S †"},
    {"model":"Vim-B"},
    {"model":"Mamba-2d S"},
    {"model":"Mamba-2d B"},
    {"model":"Mamba-3d","benchmark":"UCF-101"},
], [
    ({"method":"FP16"}, "76.1 78.3 80.5 81.6 80.3 81.7 83.0 89.6"),
    ({"weight_bits":"8","activation_bits":"8","method":"RTN"}, "37.4 32.4 68.8 68.8 52.2 80.3 82.2 87.9"),
    ({"weight_bits":"8","activation_bits":"8","method":"GPTQ+RTN"}, "37.7 32.5 68.9 70.5 52.2 80.4 82.2 87.8"),
    ({"weight_bits":"8","activation_bits":"8","method":"SmoothQuant"}, "37.7 32.3 68.7 72.9 52.1 80.3 82.2 87.9"),
    ({"weight_bits":"8","activation_bits":"8","method":"QuaRot"}, "59.3 57.4 73.8 75.5 73.8 80.8 82.3 88.0"),
    ({"weight_bits":"8","activation_bits":"8","method":"MambaQuant (Ours)"}, "75.6 77.8 80.3 81.4 80.1 81.2 82.8 89.0"),
    ({"weight_bits":"4","activation_bits":"8","method":"RTN"}, "26.3 25.0 66.1 70.0 46.2 40.6 78.8 86.1"),
    ({"weight_bits":"4","activation_bits":"8","method":"GPTQ+RTN"}, "30.4 27.9 66.5 70.6 47.7 60.3 78.9 86.8"),
    ({"weight_bits":"4","activation_bits":"8","method":"SmoothQuant"}, "27.0 26.0 66.4 70.2 46.7 59.7 80.2 86.9"),
    ({"weight_bits":"4","activation_bits":"8","method":"QuaRot"}, "52.7 48.5 72 74.0 72.8 80.1 82.0 86.9"),
    ({"weight_bits":"4","activation_bits":"8","method":"MambaQuant (Ours)"}, "72.1 73.7 79.4 80.4 79.8 80.4 81.9 88.4"),
],
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    notes="† marks fine-tuned Vim. The Vim-B FP16 baseline uses official weights.")

table(9, "Table 2", [
    {"model":"Mamba-370m"},
    {"model":"Mamba-790m"},
    {"model":"Mamba-1.4b"},
    {"model":"Mamba-2.8b"},
], [
    ({"method":"FP16"}, "50.9 54.8 58.6 62.2"),
    ({"weight_bits":"8","activation_bits":"8","method":"RTN"}, "45.7 44.9 53.9 58.4"),
    ({"weight_bits":"8","activation_bits":"8","method":"GPTQ+RTN"}, "46.2 48.6 55.0 58.9"),
    ({"weight_bits":"8","activation_bits":"8","method":"SmoothQuant"}, "45.2 41.7 54.2 58.7"),
    ({"weight_bits":"8","activation_bits":"8","method":"QuaRot"}, "48.8 51.6 56.9 59.3"),
    ({"weight_bits":"8","activation_bits":"8","method":"MambaQuant (Ours)"}, "50.0 53.8 58.3 62.1"),
    ({"weight_bits":"4","activation_bits":"8","method":"RTN"}, "36.2 35.4 51.6 54.8"),
    ({"weight_bits":"4","activation_bits":"8","method":"GPTQ+RTN"}, "36.7 36.0 51.1 53.6"),
    ({"weight_bits":"4","activation_bits":"8","method":"SmoothQuant"}, "36.8 39.3 52.0 54.9"),
    ({"weight_bits":"4","activation_bits":"8","method":"QuaRot"}, "43.4 40.0 53.8 58.5"),
    ({"weight_bits":"4","activation_bits":"8","method":"MambaQuant (Ours)"}, "43.9 45.8 54.3 58.5"),
],
    benchmark="ARC-E, ARC-C, PIQA, Winogrande and HellaSwag",
    metric="Average accuracy",
    unit="%",
    direction="higher")

coverage("Tables 1 and 2 include vision accuracies and language averages across precision settings. Ablations are omitted.")
