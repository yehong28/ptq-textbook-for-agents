# Q187  ReSpinQuant: Efficient Layer-Wise LLM Quantization via Subspace Residual Rotation Approximation

table(7, "Table 1", [
    {"model":"LLaMA-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 7B","benchmark":"0-shot9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 13B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 13B","benchmark":"0-shot9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3 8B","benchmark":"0-shot9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 1B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 1B","benchmark":"0-shot9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 3B","benchmark":"0-shot9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","weight_bits":"16","activation_bits":"16"}, "5.47 65.08 4.88 67.77 6.13 68.05 9.76 55.75 7.81 63.44"),
    ({"weight_bits":"4","activation_bits":"4","method":"RTN"}, "1753.70 33.69 3575.44 31.24 219.82 36.74 330.79 33.52 266.80 35.15"),
    ({"weight_bits":"4","activation_bits":"4","method":"GPTQ"}, "9787.38 34.89 2841.03 31.46 187.49 35.74 223.08 33.81 168.41 36.51"),
    ({"weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "6.12 62.03 5.37 65.25 7.82 62.90 14.59 46.81 9.99 57.22"),
    ({"weight_bits":"4","activation_bits":"4","method":"SpinQuant"}, "5.98 61.60 5.30 65.58 7.50 64.53 13.52 48.35 9.46 56.78"),
    ({"weight_bits":"4","activation_bits":"4","method":"OSTQuant"}, "5.95 62.32 5.28 65.41 7.42 64.35 13.23 48.80 9.27 58.67"),
    ({"weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "6.08 61.97 5.32 65.04 7.73 62.72 13.63 48.20 9.57 58.06"),
    ({"weight_bits":"4","activation_bits":"4","method":"ReSpinQuant"}, "5.74 62.49 5.13 65.82 7.24 64.65 13.03 49.57 9.06 58.84"),
    ({"weight_bits":"3","activation_bits":"3","method":"RTN"}, "19519 32.56 14960 32.59 77055 32.71 115358 31.62 22132 31.28"),
    ({"weight_bits":"3","activation_bits":"3","method":"GPTQ"}, "99691 33.78 6837 31.84 44824 32.31 56762 31.13 10753 31.48"),
    ({"weight_bits":"3","activation_bits":"3","method":"QuaRot"}, "19.26 40.94 12.78 43.67 98.04 33.95 812.46 32.07 172.33 32.94"),
    ({"weight_bits":"3","activation_bits":"3","method":"SpinQuant"}, "9.69 49.15 7.36 55.10 15.07 48.77 69.70 35.02 21.05 42.16"),
    ({"weight_bits":"3","activation_bits":"3","method":"OSTQuant"}, "9.53 48.44 7.10 56.36 14.29 47.34 59.71 35.71 21.27 41.16"),
    ({"weight_bits":"3","activation_bits":"3","method":"FlatQuant"}, "13.32 45.43 9.27 50.95 133.52 33.81 543.66 32.41 84.47 34.13"),
    ({"weight_bits":"3","activation_bits":"3","method":"ReSpinQuant"}, "8.57 50.14 6.91 56.58 13.09 50.74 49.90 36.65 18.61 43.63"),
])

coverage("Table 1 includes every model, the FP16 baseline, both quantized settings and the reported nine-task averages. Efficiency tables, rank ablations and appendix results remain outside this extraction.")
