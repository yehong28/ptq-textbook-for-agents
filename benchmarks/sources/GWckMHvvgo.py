# GWckMHvvgo  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"OpenBookQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","split":"Complete evaluation split"},
    {"benchmark":"HumanEval","metric":"Pass@1","direction":"higher","unit":"%","split":"Complete evaluation split"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Baseline FP16","weight_bits":"16","activation_bits":"16"}, "84.91 87.22 81.49 34.20 61.57 93.10 64.63 72.45"),
    ({"method":"AWQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "79.93 89.57 76.98 30.80 54.81 93.48 23.17 64.11"),
    ({"method":"AWQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "75.49 88.17 73.78 30.20 50.28 93.33 18.90 61.45"),
    ({"method":"AWQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "83.33 87.37 80.74 29.80 53.40 92.95 53.05 68.66"),
    ({"method":"GPTQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "79.42 89.14 76.86 30.80 54.20 94.16 20.73 63.62"),
    ({"method":"GPTQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "75.18 86.61 73.82 28.80 49.82 92.87 17.07 60.60"),
    ({"method":"GPTQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "82.97 86.85 80.62 32.80 53.07 93.48 58.54 69.76"),
    ({"method":"SQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "79.92 89.33 76.92 30.80 54.71 94.16 21.95 63.97"),
    ({"method":"SQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "75.71 88.90 73.88 29.00 49.48 92.80 20.73 61.50"),
    ({"method":"SQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "83.61 87.61 80.51 32.60 53.94 93.33 54.27 69.41"),
    ({"method":"FP16 + Absmax","calibration":"Absmax","weight_bits":"16","activation_bits":"8"}, "79.93 89.48 77.13 31.40 55.41 93.86 21.34 64.08"),
    ({"method":"FP16 + EBSS","calibration":"EBSS","weight_bits":"16","activation_bits":"8"}, "76.15 88.17 74.08 28.40 50.15 93.78 18.90 61.38"),
    ({"method":"FP16 + CR (Ours)","calibration":"CR (Ours)","weight_bits":"16","activation_bits":"8"}, "83.60 86.73 80.87 30.80 54.34 93.40 54.27 69.14"),
],
    model="Qwen3.5-35B-A3B")

table(8, "Table 2", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","split":"1024 samples"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","split":"1024 samples"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","split":"1024 samples"},
    {"benchmark":"OpenBookQA","metric":"Accuracy","unit":"%","direction":"higher","split":"500 samples"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher","split":"1024 samples"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","split":"256 samples"},
    {"benchmark":"HumanEval","metric":"Pass@1","direction":"higher","unit":"%","split":"164 samples"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Baseline FP16","weight_bits":"16","activation_bits":"16"}, "77.05 84.67 69.24 36.40 53.12 55.86 37.20 59.08"),
    ({"method":"AWQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "73.24 83.40 67.77 35.80 49.22 13.67 8.54 47.38"),
    ({"method":"AWQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "71.58 79.98 64.84 32.60 44.24 14.06 6.71 44.86"),
    ({"method":"AWQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "75.00 82.52 69.14 35.20 49.90 31.64 32.32 53.67"),
    ({"method":"GPTQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "73.54 83.01 67.38 35.40 50.00 10.94 8.54 46.97"),
    ({"method":"GPTQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "73.14 81.45 64.84 32.20 43.46 13.28 6.10 44.92"),
    ({"method":"GPTQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "75.78 81.25 68.46 36.20 49.02 36.33 29.88 53.85"),
    ({"method":"SQ + Absmax","calibration":"Absmax","weight_bits":"4","activation_bits":"8"}, "73.93 83.30 68.55 34.60 50.29 17.58 7.93 48.03"),
    ({"method":"SQ + EBSS","calibration":"EBSS","weight_bits":"4","activation_bits":"8"}, "74.41 81.25 63.67 31.60 44.14 16.02 6.71 45.40"),
    ({"method":"SQ + CR (Ours)","calibration":"CR (Ours)","weight_bits":"4","activation_bits":"8"}, "75.68 83.01 70.12 35.40 48.54 37.11 32.32 54.60"),
    ({"method":"FP16 + Absmax","calibration":"Absmax","weight_bits":"16","activation_bits":"8"}, "73.93 83.50 68.16 35.80 51.95 17.19 10.37 48.70"),
    ({"method":"FP16 + EBSS","calibration":"EBSS","weight_bits":"16","activation_bits":"8"}, "74.61 81.15 65.04 31.40 45.12 14.45 7.32 45.58"),
    ({"method":"FP16 + CR (Ours)","calibration":"CR (Ours)","weight_bits":"16","activation_bits":"8"}, "77.44 82.23 69.04 36.20 49.80 43.36 33.54 55.94"),
],
    model="Gemma-4-26B-A4B")

coverage("Tables 1–2 cover all weight configurations, activation calibrations and references. The Gemma sample counts are retained by task. Figure and appendix results are excluded.")
