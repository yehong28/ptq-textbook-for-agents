# 2109.12948  Understanding and Overcoming the Challenges of

table(9, "Table 6", [
    {"benchmark":"CoLA","metric":"Matthews correlation","direction":"higher"},
    {"benchmark":"SST-2","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MRPC","metric":"Combined score","direction":"higher"},
    {"benchmark":"STS-B","metric":"Combined score","direction":"higher"},
    {"benchmark":"QQP","metric":"Combined score","direction":"higher"},
    {"benchmark":"MNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"RTE","metric":"Accuracy","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"FP32 baseline"}, "57.27 93.12 88.36 89.09 89.72 84.91 91.58 70.40 83.06"),
    ({"method":"Our W8A8 PTQ","weight_bits":"8","activation_bits":"8"}, "54.74 92.55 88.53 81.02 83.81 50.31 52.32 64.98 71.03"),
    ({"method":"Our W8A{8,16} MP-PTQ","weight_bits":"8","activation_bits":"{8,16}"}, "58.63 92.66 88.74 88.00 89.40 82.67 90.41 68.95 82.43"),
    ({"method":"Our W8A8 PEG-PTQ","weight_bits":"8","activation_bits":"8"}, "59.43 92.66 88.53 87.92 89.42 81.25 91.07 69.31 82.45"),
    ({"method":"Our W8A8 QAT","weight_bits":"8","activation_bits":"8"}, "61.27 93.00 88.80 88.95 89.44 83.74 90.48 70.40 83.26"),
    ({"method":"Q-BERT W8A8 QATψ","weight_bits":"8","activation_bits":"8"}, "– 92.88 – – – 83.87 – – –"),
],
    model="BERT-base",
    split="development")

table(9, "Table 6", [
    {"benchmark":"CoLA","metric":"Matthews correlation","direction":"higher"},
    {"benchmark":"SST-2","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MRPC","metric":"F1","direction":"higher"},
    {"benchmark":"STS-B","metric":"Pearson correlation","direction":"higher"},
    {"benchmark":"QQP","metric":"F1","direction":"higher"},
    {"benchmark":"MNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"RTE","metric":"Accuracy","direction":"higher"},
    {"benchmark":"GLUE","metric":"Macro-average without MNLI","direction":"higher"},
], [
    ({"method":"Q8BERT W8A8 PTQ*†","weight_bits":"8","activation_bits":"8"}, "56.74 91.04 87.88 87.66 84.98 – 89.34 63.32 80.13"),
    ({"method":"Q8BERT W8A8 QAT*","weight_bits":"8","activation_bits":"8"}, "58.48 92.24 89.56 89.04 87.96 – 90.62 68.78 82.38"),
],
    model="BERT-base",
    split="development")

table(9, "Table 7", [
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"FP32 baseline"}, "83.06"),
    ({"method":"W6A32 PTQ","weight_bits":"6","activation_bits":"32"}, "81.41"),
    ({"method":"W4A32 PTQ","weight_bits":"4","activation_bits":"32"}, "72.31"),
    ({"method":"W4A32 AdaRound (PTQ)","weight_bits":"4","activation_bits":"32"}, "81.46"),
    ({"method":"W4A32 QAT","weight_bits":"4","activation_bits":"32"}, "82.95"),
    ({"method":"W4A8 QAT","weight_bits":"4","activation_bits":"8"}, "82.64"),
    ({"method":"W4A8, 2-bit embd. QAT","weight_bits":"4","activation_bits":"8"}, "82.29"),
],
    model="BERT-base",
    split="development")

coverage("Tables 6–7 include GLUE task and average results, distinguishing Q8BERT footnote metrics. Memory reduction and the earlier diagnostic panels are omitted.")
