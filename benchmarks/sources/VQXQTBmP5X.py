# VQXQTBmP5X  Under review as a conference paper at ICLR 2027

table(9, "Table 1", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Wino.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LAMBADA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Llama-3.2-3B","method":"FP (BF16)","weight_bits":"16"}, "13.47 11.86 73.67 77.42 69.93 71.68 46.08 43.60 73.06 70.13 53.95 64.39"),
    ({"model":"Llama-3.2-3B","method":"PTQ (RTN)","weight_bits":"4"}, "20.67 18.21 66.81 74.70 62.35 62.25 37.37 36.40 68.10 57.89 42.10 56.44"),
    ({"model":"Llama-3.2-3B","method":"QAT","weight_bits":"4"}, "15.06 13.71 70.41 77.15 65.67 69.11 42.32 38.00 72.05 64.84 49.49 61.00"),
    ({"model":"Llama-3.2-3B","method":"QAR-γ","weight_bits":"4"}, "15.04 13.75 70.43 76.99 65.04 69.28 42.15 37.60 72.17 64.84 49.49 60.89"),
    ({"model":"Llama-3.2-3B","method":"PTQ (RTN)","weight_bits":"8"}, "13.27 11.93 73.57 77.31 69.22 71.38 46.25 43.20 72.87 69.98 54.26 64.23"),
    ({"model":"Llama-3.2-3B","method":"QAT","weight_bits":"8"}, "12.33 11.20 73.85 77.48 69.14 72.18 46.16 42.60 73.58 69.78 54.72 64.39"),
    ({"model":"Llama-3.2-3B","method":"QAR-γ","weight_bits":"8"}, "12.32 11.48 73.91 77.58 69.46 72.52 46.42 42.20 73.27 69.55 54.71 64.40"),
    ({"model":"Llama-2-7B","method":"FP (BF16)","weight_bits":"16"}, "8.19 7.22 75.97 78.73 69.06 74.87 46.16 43.80 77.86 73.47 40.69 64.51"),
    ({"model":"Llama-2-7B","method":"PTQ (RTN)","weight_bits":"4"}, "20.61 18.94 59.94 74.16 65.67 68.01 42.49 40.00 69.20 61.21 29.96 56.74"),
    ({"model":"Llama-2-7B","method":"QAT","weight_bits":"4"}, "10.07 9.01 74.37 76.39 66.61 70.37 44.62 42.00 71.71 61.40 32.50 60.00"),
    ({"model":"Llama-2-7B","method":"QAR-γ","weight_bits":"4"}, "9.28 8.42 74.49 77.97 68.90 70.20 44.03 42.00 71.77 66.76 34.88 61.22"),
    ({"model":"Llama-2-7B","method":"PTQ (RTN)","weight_bits":"8"}, "8.19 7.23 75.96 78.84 68.35 74.58 45.56 44.00 77.68 73.90 40.61 64.39"),
    ({"model":"Llama-2-7B","method":"QAT","weight_bits":"8"}, "7.79 7.07 77.25 79.16 69.06 75.25 46.33 44.80 78.84 72.64 41.03 64.93"),
    ({"model":"Llama-2-7B","method":"QAR-γ","weight_bits":"8"}, "7.77 7.05 76.98 78.67 70.01 74.45 45.82 44.40 78.32 73.34 41.06 64.78"),
],
    notes="PTQ (RTN) initializes QAT and QAR-γ.")

coverage("Table 1 covers both models, reference and quantized variants, two perplexities and the nine tasks with their reported mean. Table 2 CUDA memory and the supplementary experiments are excluded.")
