# 2610.09346  Preprint. Work in progress.

table(4, "Table 1", [
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Redux","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16 (Think)","format":"BF16"}, "89.9 73.9 93.4 72.5 33.2 40.1 67.17"),
    ({"method":"W3-Stg1","weight_bits":"3"}, "84.2 65.3 64.8 57.3 22.3 18.2 52.02"),
    ({"method":"W3-KD","weight_bits":"3"}, "85.4 66.0 67.4 58.3 26.7 18.2 53.67"),
    ({"method":"W3-ReasoningQAT","weight_bits":"3"}, "86.0 65.8 71.6 60.3 24.4 18.2 54.38"),
    ({"method":"W3-OnlineQAT","weight_bits":"3"}, "86.3 68.0 73.2 59.5 27.4 29.3 57.28"),
    ({"method":"W2-Stg1","weight_bits":"2"}, "24.40 17.20 21.80 33.20 0.50 11.60 18.12"),
    ({"method":"W2-KD","weight_bits":"2"}, "55.00 38.40 31.40 41.30 4.10 14.10 30.72"),
    ({"method":"W2-ReasoningQAT","weight_bits":"2"}, "56.60 43.80 37.80 33.80 5.30 15.20 32.08"),
    ({"method":"W2-OnlineQAT","weight_bits":"2"}, "59.82 46.33 36.00 32.49 4.83 15.66 32.52"),
],
    model="Qwen3-1.7B",
    notes="One model and no replication over multiple training seeds. The average is unweighted.")

coverage("Table 1 includes both weight precisions, all stages and controls, and the thinking-mode BF16 reference. No appendix scores are included.")
