# IzDTEuEZo8  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"HelS","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"WinG","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"ARC-C, HelS, PIQA, WinG","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LCB","metric":"Agent score","direction":"higher"},
    {"benchmark":"BFCL","metric":"Agent score","direction":"higher"},
    {"benchmark":"IFEval","metric":"Agent score","direction":"higher"},
], [
    ({"method":"BF16","weight_bits":"16"}, "55.20 83.49 82.75 74.27 73.93 81.42 75.99 85.40"),
    ({"method":"RTN","weight_bits":"2"}, "49.23 79.44 79.87 69.85 69.60 20.38 53.91 77.82"),
    ({"method":"GPTQ","weight_bits":"2"}, "52.78 79.17 80.20 69.76 70.48 20.38 55.87 78.18"),
    ({"method":"UniSVQ","weight_bits":"2"}, "56.83 78.31 80.58 71.59 71.83 31.28 72.32 80.41"),
    ({"method":"QuIP#","weight_bits":"2"}, "56.66 77.25 80.20 72.77 71.72 47.77 67.31 81.70"),
    ({"method":"QTIP","weight_bits":"2"}, "51.71 79.36 81.12 72.69 71.22 26.45 61.77 80.78"),
    ({"method":"AQLM","weight_bits":"2"}, "54.95 79.59 81.50 73.32 72.34 52.32 75.14 81.52"),
    ({"method":"E8-PTQ","weight_bits":"2"}, "56.74 79.38 80.47 72.61 72.30 55.73 76.14 81.89"),
    ({"method":"PV-Tuning","weight_bits":"2"}, "56.57 80.89 82.15 73.48 73.27 75.73 74.83 81.89"),
    ({"method":"LC-QAT","weight_bits":"2"}, "56.57 81.28 80.74 73.88 73.12 78.58 75.22 80.96"),
    ({"method":"E8-QAT","weight_bits":"2"}, "57.85 82.29 81.56 74.03 73.93 80.09 74.16 82.99"),
],
    model="Qwen3.6-35B-A3B")

table(7, "Table 2", [
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"HelS","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"WinG","metric":"Accuracy","unit":"%","direction":"higher","evaluator":"lm-eval"},
    {"benchmark":"ARC-C, HelS, PIQA, WinG","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","weight_bits":"16"}, "55.55 79.55 81.28 73.80 72.54"),
    ({"method":"RTN","weight_bits":"2"}, "25.34 26.54 51.90 51.70 38.87"),
    ({"method":"GPTQ","weight_bits":"2"}, "24.40 26.38 50.98 50.04 37.95"),
    ({"method":"UniSVQ","weight_bits":"2"}, "39.51 63.55 72.63 66.46 60.54"),
    ({"method":"E8-PTQ","weight_bits":"2"}, "43.94 66.16 74.76 68.90 63.44"),
    ({"method":"LC-QAT","weight_bits":"2"}, "40.10 67.71 73.29 67.40 62.12"),
    ({"method":"E8-QAT","weight_bits":"2"}, "44.62 70.03 76.17 69.61 65.11"),
],
    model="Llama-3.1-8B")

coverage("Tables 1 and 2 include all base and agent columns as printed. Serving measurements and appendix tasks are outside this extraction.")
