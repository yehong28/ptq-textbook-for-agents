# Q159  INT vs. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats

table(8, "Table 4", [
    {"benchmark":"OLMo2-Mix-1124","metric":"Training loss","direction":"lower","notes":"EMA coefficient 0.9"},
    {"benchmark":"Arc E","metric":"acc_norm","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"Arc C","metric":"acc_norm","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"HellaSwag","metric":"acc_norm","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"OpenbookQA","metric":"acc_norm","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"PIQA","metric":"acc_norm","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"WinoGrande","metric":"acc","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","evaluator":"lm eval","shots":"5"},
], [
    ({"model":"Llama3-style 1B","training":"100B tokens","method":"BF16","format":"BF16"}, "2.6727 37.80 69.40 60.20 38.40 74.43 61.09 56.89"),
    ({"model":"Llama3-style 1B","training":"100B tokens","method":"MXFP8","format":"MXFP8"}, "2.6767 37.03 69.82 60.28 38.00 74.37 61.64 56.86"),
    ({"model":"Llama3-style 1B","training":"100B tokens","method":"MXINT8","format":"MXINT8"}, "2.6758 37.95 69.45 60.02 38.80 74.54 61.38 57.02"),
    ({"model":"Llama3-style 3B","training":"200B tokens","method":"BF16","format":"BF16"}, "2.4794 46.50 75.42 72.28 45.00 78.07 69.45 64.45"),
    ({"model":"Llama3-style 3B","training":"200B tokens","method":"MXFP8","format":"MXFP8"}, "2.4821 46.70 74.12 72.08 44.60 77.56 69.25 64.05"),
    ({"model":"Llama3-style 3B","training":"200B tokens","method":"MXINT8","format":"MXINT8"}, "2.4812 46.10 75.58 72.00 44.80 77.78 69.55 64.30"),
],
    protocol="Arc E and Arc C in the printed order")

coverage("Table 4 includes training loss and all five-shot scores for both model sizes. The inference win counts, hardware tables and appendix comparisons are outside this extraction.")
