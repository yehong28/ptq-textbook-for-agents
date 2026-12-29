# Q239  DLLMQuant: A Post-Training Quantization Framework Tailored for Diffusion-Based Large Language Models

table(7, "Table 1", [
    {"benchmark":"Truth.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Arc.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Hella.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Wino.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"C-EVAL","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Hum.","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLADA-8B","method":"FP"}, "47.49 44.03 54.06 74.9 74.65 65.85 69.54 32.92 67.48 59.87"),
    ({"model":"LLADA-8B","weight_bits":"4","activation_bits":"4","method":"RTN"}, "40.45 41.83 45.40 64.72 67.95 49.26 57.95 14.02 16.56 44.23"),
    ({"model":"LLADA-8B","weight_bits":"4","activation_bits":"4","method":"AWQ"}, "40.87 42.92 46.14 66.88 69.43 51.22 58.43 20.10 36.88 48.09"),
    ({"model":"LLADA-8B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant+"}, "41.53 43.44 46.51 67.87 70.12 51.72 59.38 22.13 40.66 49.26"),
    ({"model":"LLADA-8B","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "42.53 44.20 49.76 69.85 70.75 55.96 56.32 25.33 44.57 51.03"),
    ({"model":"LLADA-8B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant++"}, "43.53 44.18 51.00 71.85 73.94 57.77 61.22 28.92 56.25 54.29"),
    ({"model":"LLADA-1.5-8B","method":"FP"}, "47.2 88.5 74.7 74.8 74.86 66.0 70.05 49.4 83.3 69.86"),
    ({"model":"LLADA-1.5-8B","weight_bits":"4","activation_bits":"4","method":"RTN"}, "39.51 81.77 56.82 65.27 66.91 48.88 58.96 23.44 36.56 53.12"),
    ({"model":"LLADA-1.5-8B","weight_bits":"4","activation_bits":"4","method":"AWQ"}, "40.96 82.22 66.84 67.93 69.32 51.12 60.03 30.07 57.95 58.49"),
    ({"model":"LLADA-1.5-8B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant+"}, "42.14 83.38 70.09 68.69 70.22 51.63 61.28 32.44 59.55 59.94"),
    ({"model":"LLADA-1.5-8B","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "43.21 84.23 65.34 69.55 70.17 56.23 57.66 37.33 65.86 61.06"),
    ({"model":"LLADA-1.5-8B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant++"}, "43.87 84.18 69.20 71.74 73.58 57.27 60.04 44.58 74.33 64.31"),
    ({"model":"DREAM-7B","method":"FP"}, "49.76 59.80 73.30 74.50 75.66 69.5 64.89 57.9 77.2 66.94"),
    ({"model":"DREAM-7B","weight_bits":"4","activation_bits":"4","method":"RTN"}, "41.25 54.34 58.32 64.52 66.26 51.51 49.89 28.90 30.82 49.53"),
    ({"model":"DREAM-7B","weight_bits":"4","activation_bits":"4","method":"AWQ"}, "43.66 57.82 65.57 67.13 68.96 55.5 53.27 33.14 48.98 54.89"),
    ({"model":"DREAM-7B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant+"}, "44.14 58.38 66.93 68.66 69.53 57.63 54.21 35.12 51.14 56.19"),
    ({"model":"DREAM-7B","weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "47.58 58.18 67.13 70.05 70.36 69.5 53.19 34.48 59.20 58.85"),
    ({"model":"DREAM-7B","weight_bits":"4","activation_bits":"4","method":"DLLMQuant++"}, "47.86 59.43 70.14 71.54 72.09 69.5 55.89 44.50 66.17 61.90"),
],
    notes="DLLMQuant+ uses AWQ. DLLMQuant++ uses QuaRot.")

coverage("Table 1 includes every task and architecture. Component and speed tables are omitted.")
