# FvwT42QPDE  Under review as a conference paper at ICLR 2027

table(4, "Table 1", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "80.2 80.0 62.0 58.4 76.8 7.14"),
    ({"method":"NF4"}, "75.6 76.0 60.5 56.4 76.0 7.54"),
    ({"method":"GPTQ"}, "85.4 79.2 59.5 58.2 76.4 7.44"),
],
    model="Llama-3.1-8B",
    notes="MATH uses 200 examples and a 1024-token generation budget.")

table(8, "Table 2", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16"}, "82.2 78.8 60.6"),
    ({"method":"NF4 (4-bit)"}, "82.0 74.4 58.8"),
],
    model="Llama-3.1-8B",
    notes="MATH uses 500 examples and a 512-token generation budget. HESS-6 and REST-6 retain six of 32 layers in FP16.")

table(8, "Table 2", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"HESS-6"}, "81.4 73.4 58.8"),
    ({"method":"REST-6"}, "81.2 77.4 57.0"),
],
    model="Llama-3.1-8B",
    notes="MATH uses 500 examples and a 512-token generation budget. HESS-6 and REST-6 retain six of 32 layers in FP16.")

table(8, "Table 2", [
    {"benchmark":"GSM8K","metric":"NF4 damage recovery","unit":"%","direction":"higher"},
    {"benchmark":"ARC","metric":"NF4 damage recovery","unit":"%","direction":"higher"},
    {"benchmark":"MATH","metric":"NF4 damage recovery","unit":"%","direction":"higher"},
], [
    ({"method":"HESS-6"}, "14.3 7.7 38.3"),
    ({"method":"REST-6"}, "60.7 53.8 44.7"),
],
    model="Llama-3.1-8B",
    notes="MATH uses 500 examples and a 512-token generation budget. HESS-6 and REST-6 retain six of 32 layers in FP16.")

coverage("Tables 1 and 2 cover the quantizer comparison, matched precision budgets and recovery of flipped examples. Within-run deltas and plots are excluded.")
