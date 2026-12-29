# 2402.14866  APTQ: Attention-aware Post-Training Mixed-Precision

table(5, "Table 1", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"model":"LLaMa-7B","method":"Baseline","effective_bits":"16"}, "5.22 5.68"),
    ({"model":"LLaMa-7B","method":"GPTQ [6]","effective_bits":"4.0"}, "5.62 8.14"),
    ({"model":"LLaMa-7B","method":"OWQ [10]","effective_bits":"4.01"}, "5.56 7.15"),
    ({"model":"LLaMa-7B","method":"LLM-QAT [12]","effective_bits":"4.0"}, "7.40 10.90"),
    ({"model":"LLaMa-7B","method":"PB-LLM-20% [16]","effective_bits":"3.4"}, "20.61 17.19"),
    ({"model":"LLaMa-7B","method":"APTQ","effective_bits":"4.0"}, "5.23 6.45"),
    ({"model":"LLaMa-7B","method":"APTQ-75%","effective_bits":"3.5"}, "5.54 6.54"),
    ({"model":"LLaMa-7B","method":"APTQ-50%","effective_bits":"3.0"}, "6.24 6.76"),
],
    notes="Headers follow the printed table. Figure 2 also labels the first-column values as C4.")

table(6, "Table 2", [
    {"model":"LLaMa-7B","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-7B","benchmark":"Hellaswag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-7B","benchmark":"Arc-E","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-7B","benchmark":"Arc-C","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-7B","benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-7B","benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"Hellaswag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"Arc-E","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"Arc-C","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMa-13B","benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","effective_bits":"16"}, "79.2 76.2 72.8 44.7 69.9 68.56 80.3 79.0 74.8 47.9 72.7 70.94"),
    ({"method":"RTN [12]","effective_bits":"4.0"}, "77.3 72.7 68.8 43.1 66.9 65.76 79.1 76.8 72.6 46.5 70.5 69.10"),
    ({"method":"SmoothQuant [18]","effective_bits":"4.0"}, "76.4 68.1 67.3 39.6 66.0 63.48 77.9 74.2 76.3 45.5 69.7 68.72"),
    ({"method":"FPQ [11]","effective_bits":"4.0"}, "77.8 75.0 72.4 41.7 69.0 66.60 79.4 77.7 72.8 47.3 71.5 69.74"),
    ({"method":"LLM-QAT [12]","effective_bits":"4.0"}, "78.3 74.0 70.0 41.7 69.0 66.60 79.4 77.7 72.8 47.3 71.5 69.74"),
    ({"method":"GPTQ [6]","effective_bits":"4.0"}, "76.0 69.4 66.9 43.0 66.7 64.40 79.8 77.7 73.2 45.9 72.6 69.84"),
    ({"method":"PB-LLM 30% [16]","effective_bits":"4.1"}, "78 74.3 69.0 42.3 69.7 66.66 - - - - - -"),
    ({"method":"PB-LLM 10% [16]","effective_bits":"2.7"}, "67.8 68.1 58.7 39.6 67.4 60.32 - - - - - -"),
    ({"method":"APTQ","effective_bits":"4.0"}, "78.6 75.7 72.4 44.4 69.3 68.08 79.9 78.8 73.9 47.0 72.1 70.34"),
    ({"method":"APTQ-90%","effective_bits":"3.8"}, "78.8 75.9 73.6 43.5 69.4 68.24 79.4 78.8 73.8 47.8 72.6 70.48"),
    ({"method":"APTQ-80%","effective_bits":"3.6"}, "78.0 75.3 70.2 43.7 69.5 67.34 79.5 78.2 72.8 46.5 72.6 69.92"),
    ({"method":"APTQ-75%","effective_bits":"3.5"}, "77.5 74.5 68.7 44.2 70.2 67.02 79.3 77.6 71.8 46.1 73.2 69.60"),
    ({"method":"APTQ-70%","effective_bits":"3.4"}, "77.6 73.4 66.9 41.3 68.9 65.62 78.3 77.5 71.4 46.3 72.5 69.20"),
    ({"method":"APTQ-60%","effective_bits":"3.2"}, "76.8 72.1 63.1 39.3 69.5 64.16 78.6 74.2 69.5 44.2 69.5 67.20"),
    ({"method":"APTQ-50%","effective_bits":"3.0"}, "74.5 68.3 57.9 36.4 65.3 60.48 74.4 71.2 64.1 41.0 68.0 63.74"),
])

coverage("Tables 1–2 include perplexity and zero-shot comparison results as printed. The perplexity plot and manual allocation ablation are excluded.")
