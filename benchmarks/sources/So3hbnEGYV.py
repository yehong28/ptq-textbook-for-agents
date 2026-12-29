# So3hbnEGYV  Under review as a conference paper at ICLR 2026

table(5, "Table 1", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"AWQ"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"GPTQ"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"8","activation_bits":"8","method":"SQ"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"AWQ"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"GPTQ"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"8","activation_bits":"8","method":"SQ"},
    {"benchmark":"AIME","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"AWQ"},
    {"benchmark":"AIME","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"4","activation_bits":"16","method":"GPTQ"},
    {"benchmark":"AIME","metric":"Accuracy","unit":"%","direction":"higher","weight_bits":"8","activation_bits":"8","method":"SQ"},
], [
    ({"model":"Llama-3.1-8B-Inst."}, "79.53 78.85 80.14 46.44 46.04 50.26 1.11 5.56 6.67"),
    ({"model":"Llama-3.2-3B-Inst."}, "74.45 71.57 77.71 40.76 42.66 45.74 0 2.22 4.44"),
    ({"model":"Llama-3.2-1B-Inst."}, "39.12 39.58 45.19 16.2 15.78 20.96 0 0 0"),
    ({"model":"Qwen2.5-7B-Inst."}, "86.5 85.14 86.73 69.84 69.6 72.04 10 8.89 8.89"),
    ({"model":"Qwen2.5-3B-Inst."}, "79.68 79.76 81.27 56 55.02 63.52 3.33 3.33 2.22"),
    ({"model":"Qwen2.5-1.5B-Inst."}, "61.11 59.89 68.46 25.6 31.2 43.52 1.11 0 2.22"),
    ({"model":"Qwen2.5-0.5B-Inst."}, "27.07 26.61 41.55 8.02 7.24 24 0 0 0"),
])

table(5, "Table 1", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Llama-3.1-8B-Inst."}, "79.98 50.72 10"),
    ({"model":"Llama-3.2-3B-Inst."}, "77.26 45.82 4.44"),
    ({"model":"Llama-3.2-1B-Inst."}, "45.56 20.58 3.33"),
    ({"model":"Qwen2.5-7B-Inst."}, "87.04 72.48 11.11"),
    ({"model":"Qwen2.5-3B-Inst."}, "81.35 63.3 4.44"),
    ({"model":"Qwen2.5-1.5B-Inst."}, "68.23 43.74 2.22"),
    ({"model":"Qwen2.5-0.5B-Inst."}, "43.37 23.98 0"),
],
    method="Van. (full precision)")

table(9, "Table 2", [
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.2-3B-Inst","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"AWQ","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-3B-Inst.","weight_bits":"4","activation_bits":"16","method":"GPTQ","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"training":"ALL-S"}, "74.3 36.8 60.57 73.01 33 59.9 68.84 38.4 64.8 75.21 40.6 63.63"),
    ({"training":"CE-S"}, "73.19 35.4 60.42 73.31 31.6 59.98 70.28 35.6 65 75.28 34.6 63.61"),
    ({"training":"ME-S"}, "73.62 32 60.45 72.4 30.4 59.86 69.6 34.8 65.01 76.27 32.6 63.81"),
    ({"training":"EE-S"}, "73.39 31.2 60.47 72.63 31.2 59.95 69.29 34.8 64.95 76.12 34 63.84"),
    ({"training":"Rand-NS"}, "73.84 30.9 60.51 72.71 31.2 59.97 70.05 32.5 64.92 74.13 34.4 63.71"),
    ({"training":"ALL-NS"}, "70.74 27.8 60.25 69.45 15 59.94 66.79 29.4 65.01 71.04 22.4 64.1"),
])

coverage("Tables 1 and 2 include absolute accuracy and six training subsets. MATH and MATH500 are kept separate. Parenthesized relative changes, the summary average and appendix results are omitted.")
