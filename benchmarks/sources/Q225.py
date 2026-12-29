# Q225  Model-Preserving Adaptive Rounding

table(7, "Table 1", [
    {"model":"Llama 3.1 70B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama 3.2 3B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.2 3B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.2 3B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.2 3B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16","weight_bits":"16","format":"BF16"}, "0 3.52 6.46 67.67 0 9.58 10.62 63.79"),
    ({"method":"LDLQ","weight_bits":"2","format":"QTIP"}, "0.497 6.02 7.82 65.45 0.455 15.30 14.69 55.68"),
    ({"method":"LDLQ","weight_bits":"3","format":"QTIP"}, "0.138 4.26 6.74 67.58 0.085 10.69 11.44 62.46"),
    ({"method":"LDLQ","weight_bits":"4","format":"QTIP"}, "0.045 3.74 6.54 67.58 0.021 9.78 10.79 63.70"),
    ({"method":"GUIDEDQUANT","weight_bits":"2","format":"QTIP"}, "0.383 5.59 7.51 65.44 0.342 13.56 13.96 57.72"),
    ({"method":"GUIDEDQUANT","weight_bits":"3","format":"QTIP"}, "0.111 4.10 6.68 67.33 0.070 10.48 11.19 63.48"),
    ({"method":"GUIDEDQUANT","weight_bits":"4","format":"QTIP"}, "0.035 3.72 6.53 67.80 0.019 9.84 10.80 64.10"),
    ({"method":"YAQA-A","weight_bits":"2","format":"QTIP"}, "0.378 5.56 7.51 65.92 0.333 13.75 13.56 58.29"),
    ({"method":"YAQA-A","weight_bits":"3","format":"QTIP"}, "0.110 4.10 6.68 67.69 0.059 10.37 11.14 62.51"),
    ({"method":"YAQA-A","weight_bits":"4","format":"QTIP"}, "0.036 3.73 6.52 67.50 0.015 9.78 10.76 63.28"),
    ({"method":"YAQA-B","weight_bits":"2","format":"QTIP"}, "0.335 5.30 7.34 66.19 0.288 13.18 13.10 59.11"),
    ({"method":"YAQA-B","weight_bits":"3","format":"QTIP"}, "0.094 4.01 6.64 67.24 0.047 10.15 11.09 62.74"),
    ({"method":"YAQA-B","weight_bits":"4","format":"QTIP"}, "0.030 3.69 6.51 67.73 0.014 9.80 10.75 63.31"),
],
    training="No fine-tuning",
    notes="Incoherence processing. W2 is the printed corpus label.")

table(7, "Table 1", [
    {"model":"Llama 3.1 8B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama 3.2 1B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.2 1B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.2 1B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.2 1B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16","weight_bits":"16","format":"BF16"}, "0 6.50 8.02 69.82 0 11.57 13.20 54.79"),
    ({"method":"LDLQ","weight_bits":"2","format":"QTIP"}, "0.356 9.39 10.70 62.51 0.527 19.86 19.66 49.60"),
    ({"method":"LDLQ","weight_bits":"3","format":"QTIP"}, "0.069 7.05 8.50 69.29 0.109 12.95 14.44 52.89"),
    ({"method":"LDLQ","weight_bits":"4","format":"QTIP"}, "0.019 6.63 8.15 69.41 0.032 12.05 13.63 53.47"),
    ({"method":"GUIDEDQUANT","weight_bits":"2","format":"QTIP"}, "0.317 9.03 10.42 63.12 0.473 18.95 19.54 48.76"),
    ({"method":"GUIDEDQUANT","weight_bits":"3","format":"QTIP"}, "0.062 6.98 8.44 68.53 0.095 12.82 14.33 53.48"),
    ({"method":"GUIDEDQUANT","weight_bits":"4","format":"QTIP"}, "0.018 6.65 8.14 69.05 0.027 11.93 13.54 54.18"),
    ({"method":"YAQA-A","weight_bits":"2","format":"QTIP"}, "0.284 8.79 10.09 64.06 0.371 17.22 17.64 50.02"),
    ({"method":"YAQA-A","weight_bits":"3","format":"QTIP"}, "0.050 6.89 8.38 69.09 0.072 12.56 14.02 53.86"),
    ({"method":"YAQA-A","weight_bits":"4","format":"QTIP"}, "0.015 6.62 8.13 69.62 0.021 11.83 13.44 54.17"),
    ({"method":"YAQA-B","weight_bits":"2","format":"QTIP"}, "0.241 8.39 9.83 64.32 0.334 16.66 17.36 50.90"),
    ({"method":"YAQA-B","weight_bits":"3","format":"QTIP"}, "0.044 6.85 8.34 69.31 0.065 12.51 13.97 53.41"),
    ({"method":"YAQA-B","weight_bits":"4","format":"QTIP"}, "0.013 6.61 8.12 69.78 0.019 11.83 13.41 53.84"),
],
    training="No fine-tuning",
    notes="Incoherence processing. W2 is the printed corpus label.")

table(8, "Table 4", [
    {"model":"Llama 3.1 70B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 70B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.1 8B Instruct","benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16","weight_bits":"16","format":"BF16"}, "0 3.52 6.46 67.67 0 6.50 8.02 69.82"),
    ({"method":"LDLQ","weight_bits":"2","format":"QTIP"}, "0.302 5.01 7.16 66.11 0.185 7.82 9.20 65.44"),
    ({"method":"LDLQ","weight_bits":"3","format":"QTIP"}, "0.101 3.96 6.64 67.46 0.048 6.80 8.31 68.42"),
    ({"method":"LDLQ","weight_bits":"4","format":"QTIP"}, "0.036 3.71 6.54 67.64 0.016 6.61 8.13 69.47"),
    ({"method":"YAQA-A","weight_bits":"2","format":"QTIP"}, "0.279 4.92 7.10 66.26 0.163 7.63 9.06 67.54"),
    ({"method":"YAQA-A","weight_bits":"3","format":"QTIP"}, "0.098 3.88 6.63 66.94 0.042 6.78 8.28 69.23"),
    ({"method":"YAQA-A","weight_bits":"4","format":"QTIP"}, "0.032 3.68 6.52 67.59 0.014 6.58 8.10 69.50"),
    ({"method":"YAQA-B","weight_bits":"2","format":"QTIP"}, "0.266 4.82 7.07 66.99 0.147 7.60 8.96 66.38"),
    ({"method":"YAQA-B","weight_bits":"3","format":"QTIP"}, "0.091 3.87 6.61 67.42 0.038 6.74 8.27 68.88"),
    ({"method":"YAQA-B","weight_bits":"4","format":"QTIP"}, "0.029 3.67 6.52 67.69 0.012 6.56 8.11 70.12"),
],
    training="Recovery fine-tuning",
    notes="Incoherence processing. W2 is the printed corpus label.")

table(8, "Table 2", [
    {"benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16"}, "0 6.50 8.02 69.82 51.37 78.03 82.05 57.74 79.92"),
    ({"method":"LDLQ","format":"INT4"}, "0.038 6.76 8.26 67.99 50.00 76.94 77.01 56.83 79.16"),
    ({"method":"DiscQuant","format":"INT4"}, "0.061 6.83 8.37 67.68 50.34 77.44 74.12 56.55 79.92"),
    ({"method":"YAQA-A","format":"INT4"}, "0.028 6.71 8.21 69.11 50.68 78.11 79.65 57.13 79.98"),
    ({"method":"YAQA-B","format":"INT4"}, "0.029 6.72 8.23 68.92 49.49 77.31 81.01 56.98 79.82"),
],
    model="Llama 3.1 8B Instruct",
    training="No fine-tuning")

table(8, "Table 3", [
    {"benchmark":"W2","metric":"KL divergence","direction":"lower"},
    {"benchmark":"W2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Five zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16","training":"NONE","weight_bits":"16"}, "0 7.85 8.61 70.22 54.01 78.79 87.25 54.27 76.77"),
    ({"method":"GOOGLE QAT","training":"QAT","weight_bits":"4.5"}, "0.089 7.56 8.52 70.83 54.52 79.76 86.82 54.77 78.29"),
    ({"method":"YAQA-A","training":"PTQ","weight_bits":"4"}, "0.058 7.96 8.69 70.12 53.90 78.83 87.09 53.68 77.09"),
    ({"method":"YAQA-B","training":"PTQ","weight_bits":"4"}, "0.056 7.94 8.67 69.90 54.10 78.66 86.91 54.13 75.68"),
],
    model="Gemma 3 12B Instruct")

coverage("Tables 1–4 include all reported KL, perplexity and zero-shot scores. Appendix task breakdowns are omitted.")
