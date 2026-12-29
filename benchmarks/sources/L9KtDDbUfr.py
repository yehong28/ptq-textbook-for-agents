# L9KtDDbUfr  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"MMLU-Pro","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench v6","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"MBPP+","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"HumanEval+","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Mean over 16 samples per problem"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Mean over 16 samples per problem"},
    {"benchmark":"GPQA","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 10 samples"},
    {"benchmark":"Seven tasks","metric":"Unweighted mean score","direction":"higher","unit":"%"},
    {"benchmark":"Seven tasks","metric":"Recovery vs. BF16","direction":"higher","unit":"%"},
], [
    ({"method":"BF16"}, "73.77 43.27 74.21 83.53 71.46 63.12 58.13 66.78 100.00"),
    ({"method":"RTN","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "69.94 32.99 68.45 79.12 57.08 47.29 52.12 58.14 87.06"),
    ({"method":"MR-GPTQ","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "70.20 38.58 71.92 80.59 64.17 53.54 54.20 61.89 92.67"),
    ({"method":"QAD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "70.37 36.42 70.97 81.09 64.38 54.17 54.34 61.68 92.36"),
    ({"method":"OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "68.74 34.86 71.03 79.96 64.58 57.08 54.19 61.49 92.08"),
    ({"method":"G-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "67.95 37.46 71.56 83.80 67.08 58.75 54.65 63.04 94.40"),
    ({"method":"Direct-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "69.53 34.93 69.31 80.79 67.29 54.79 53.99 61.52 92.12"),
    ({"method":"DQ-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "69.82 37.77 73.08 82.77 70.83 60.63 56.36 64.47 96.54"),
],
    model="Qwen3-8B",
    notes="Temperature 0.6, top-p 0.95.")

table(7, "Table 2", [
    {"benchmark":"MMLU-Pro","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench v6","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"MBPP+","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"HumanEval+","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 4 samples"},
    {"benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Mean over 16 samples per problem"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Mean over 16 samples per problem"},
    {"benchmark":"GPQA","metric":"Pass@1","unit":"%","direction":"higher","protocol":"Mean over 10 samples"},
    {"benchmark":"Seven tasks","metric":"Unweighted mean score","direction":"higher","unit":"%"},
    {"benchmark":"Seven tasks","metric":"Recovery vs. BF16","direction":"higher","unit":"%"},
], [
    ({"method":"BF16"}, "77.48 48.10 76.65 85.98 75.00 69.79 62.98 70.85 100.00"),
    ({"method":"RTN","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.82 42.44 75.73 83.69 71.88 58.13 59.39 66.58 93.97"),
    ({"method":"MR-GPTQ","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.73 46.18 76.06 84.76 72.50 60.83 60.20 67.89 95.82"),
    ({"method":"QAD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.88 43.46 75.53 85.06 71.04 61.04 60.96 67.43 95.16"),
    ({"method":"OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.13 44.05 76.26 85.21 74.17 59.79 61.31 67.85 95.77"),
    ({"method":"G-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.14 46.28 75.53 84.76 72.71 66.88 60.05 68.62 96.85"),
    ({"method":"Direct-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "71.90 43.70 73.68 86.74 73.80 65.20 59.20 67.74 95.61"),
    ({"method":"DQ-OPD","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "75.87 46.28 76.32 85.67 75.42 68.96 62.47 70.14 99.00"),
],
    model="Qwen3-30B-A3B",
    notes="Temperature 0.6, top-p 0.95.")

coverage("Tables 1 and 2 include BF16, all seven quantization methods, task scores, means and recovery rates for both model scales. Plotted comparisons are excluded.")
