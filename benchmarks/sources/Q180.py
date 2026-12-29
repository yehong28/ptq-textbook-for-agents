# Q180  FAIR-Calib: Frontier-Aware Instability-Reweighted Calibration for Post-Training Quantization of Diffusion Large Language Models

table(7, "Table 1", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA-MC2","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Ten tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLaDA-Base","method":"FP"}, "74.84 63.73 73.64 75.08 47.44 72.90 45.30 65.80 33.54 68.92 62.12"),
    ({"model":"LLaDA-Base","weight_bits":"4","activation_bits":"4","method":"RTN"}, "69.26 64.01 61.80 64.31 34.47 60.41 38.80 51.05 12.20 35.03 49.13"),
    ({"model":"LLaDA-Base","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "73.61 65.69 72.22 72.35 46.16 69.96 43.35 62.04 25.00 57.39 58.78"),
    ({"model":"LLaDA-Base","weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "74.16 62.51 72.16 73.23 46.84 71.15 42.90 63.80 29.70 57.24 59.37"),
    ({"model":"LLaDA-Base","weight_bits":"4","activation_bits":"4","method":"FAIR-Calib"}, "74.92 62.69 72.93 74.45 48.38 71.27 43.91 64.11 33.54 64.75 61.09"),
    ({"model":"LLaDA-Instruct","method":"FP"}, "82.86 88.38 77.35 94.00 88.47 76.89 48.47 64.36 46.95 70.36 73.81"),
    ({"model":"LLaDA-Instruct","weight_bits":"4","activation_bits":"4","method":"RTN"}, "77.26 84.68 70.09 88.71 79.66 65.93 45.17 57.27 37.80 61.71 66.83"),
    ({"model":"LLaDA-Instruct","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "81.23 87.98 75.06 93.30 85.42 73.27 47.77 61.99 40.24 67.10 71.34"),
    ({"model":"LLaDA-Instruct","weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "81.83 87.98 75.53 92.55 87.31 74.15 46.39 62.58 39.02 66.45 71.38"),
    ({"model":"LLaDA-Instruct","weight_bits":"4","activation_bits":"4","method":"FAIR-Calib"}, "82.10 88.29 76.01 92.77 87.46 74.50 47.44 62.58 43.29 69.60 72.40"),
    ({"model":"LLaDA-1.5","method":"FP"}, "82.97 88.47 77.27 93.12 87.12 76.91 48.76 64.51 46.95 69.22 73.53"),
    ({"model":"LLaDA-1.5","weight_bits":"4","activation_bits":"4","method":"RTN"}, "76.28 85.99 70.09 88.71 82.37 66.53 46.39 57.78 38.41 61.49 67.40"),
    ({"model":"LLaDA-1.5","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "80.74 87.07 75.53 91.89 85.82 73.96 47.46 61.97 42.07 63.99 71.05"),
    ({"model":"LLaDA-1.5","weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "81.28 86.92 76.01 92.95 85.12 73.97 46.48 62.96 46.34 67.40 71.94"),
    ({"model":"LLaDA-1.5","weight_bits":"4","activation_bits":"4","method":"FAIR-Calib"}, "82.70 87.89 76.01 94.00 86.10 74.29 48.01 63.12 46.95 68.46 72.75"),
])

table(7, "Table 2", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA-MC2","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Ten tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Dream-Base","method":"FP"}, "75.41 84.46 73.32 83.84 59.13 73.65 44.17 71.36 58.54 76.19 70.01"),
    ({"model":"Dream-Base","weight_bits":"4","activation_bits":"4","method":"RTN"}, "61.70 59.63 55.64 51.60 34.30 55.20 41.42 36.94 6.71 16.83 42.00"),
    ({"model":"Dream-Base","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "72.52 74.77 63.46 75.72 48.72 66.92 40.40 59.74 23.17 49.51 57.49"),
    ({"model":"Dream-Base","weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "71.65 79.14 65.98 77.19 50.51 69.54 43.23 64.96 38.41 60.20 62.08"),
    ({"model":"Dream-Base","weight_bits":"4","activation_bits":"4","method":"FAIR-Calib"}, "73.07 80.31 69.53 80.51 53.92 70.60 43.40 66.91 41.46 66.64 64.64"),
    ({"model":"Dream-Instruct","method":"FP"}, "75.79 85.66 72.69 84.68 61.43 73.89 47.12 69.79 57.93 81.10 71.01"),
    ({"model":"Dream-Instruct","weight_bits":"4","activation_bits":"4","method":"RTN"}, "63.33 59.94 56.04 59.51 40.53 56.54 41.12 41.28 13.05 26.29 45.76"),
    ({"model":"Dream-Instruct","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "71.11 76.91 64.96 78.20 52.30 67.28 39.92 64.17 32.32 64.25 61.14"),
    ({"model":"Dream-Instruct","weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "71.82 79.66 66.38 80.89 55.29 69.82 44.27 64.18 41.46 66.03 63.98"),
    ({"model":"Dream-Instruct","weight_bits":"4","activation_bits":"4","method":"FAIR-Calib"}, "73.12 81.77 70.80 83.46 58.02 70.98 46.99 64.04 44.51 72.86 66.66"),
])

coverage("Both main W4A4 tables include all baselines, tasks and means. Probing and component ablations are excluded.")
