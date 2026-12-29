# ISqx8giekS  Published as a conference paper at ICLR 2025

table(9, "Table 2", [
    {"benchmark":"ARC Easy","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC Chg.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LAMBADA Std.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LAMBADA OpenAI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU STEM","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Human.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Social","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Other","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Reported zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"GPTQ","effective_bits":"4.00"}, "84.60 63.99 74.38 80.52 76.31 77.23 89.31 85.23 78.95"),
    ({"method":"LeanQuant aff","effective_bits":"4.00"}, "85.14 63.99 74.99 81.14 76.56 77.32 89.21 85.87 79.28"),
    ({"method":"LeanQuant nu","effective_bits":"4.05"}, "87.67 64.59 76.63 81.51 76.50 78.00 89.35 85.68 79.99"),
],
    model="Mistral-Large-Instruct-2407",
    shots="0")

table(9, "Table 3", [
    {"benchmark":"ARC Easy","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC Chg.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LAMBADA Std.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LAMBADA OpenAI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU STEM","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Human.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Social","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU Other","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Reported zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"GPTQ","effective_bits":"4.25","group_size":"128"}, "88.21 65.10 73.41 76.96 82.34 82.64 90.45 87.51 80.83"),
    ({"method":"LeanQuant aff","effective_bits":"4.25","group_size":"128"}, "88.26 64.76 73.32 77.08 82.68 83.21 90.58 87.71 80.95"),
    ({"method":"LeanQuant nu","effective_bits":"4.05"}, "88.22 63.65 74.56 78.52 82.52 83.40 90.51 87.64 81.13"),
],
    model="Llama-3.1-405B-Instruct",
    shots="0")

coverage("Tables 2 and 3 include all large-model accuracy panels. Table 1 has detached and interleaved rows and was not imported. Memory and calibration studies and appendix tables are excluded.")
