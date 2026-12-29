# Q227  FPTQuant: Function-Preserving Transforms for LLM Quantization

table(8, "Table 2", [
    {"model":"Llama-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-2 7B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-3.2 3B instruct","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-3.2 3B instruct","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-3 8B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Ministral 8B instruct","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Ministral 8B instruct","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen-2.5 32B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen-2.5 32B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"weight_bits":"16","activation_bits":"16","kv_bits":"16","method":"FP16"}, "5.47 69.79 10.48 65.63 5.75 73.33 6.45 74.37 4.67 75.29"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"RTN"}, "73.0 47.75 40.6 47.27 77.7 45.00 5.5e3 31.02 6.83 70.28"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"RTN-opt"}, "7.11 56.93 11.20 61.09 7.32 67.35 10.13 51.97 5.72 75.15"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"QuaRot-opt"}, "6.22 63.43 10.89 63.12 7.04 67.60 6.76 73.41 5.28 76.24"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"SpinQuant"}, "5.97 66.01 11.03 63.28 6.54 71.60 6.86 72.48 5.28 75.51"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"OSTQuant"}, "6.49 61.85 11.05 62.48 6.56 71.46 6.82 72.87 5.28 75.96"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"FlatQuant"}, "6.46 62.07 10.67 65.04 6.20 72.11 6.69 73.41 5.05 76.22"),
    ({"weight_bits":"4","activation_bits":"8","kv_bits":"8","method":"FPTQuant"}, "5.85 65.96 10.65 64.00 6.27 72.72 6.72 73.59 5.12 77.51"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"RTN"}, "2.4e3 39.13 2.2e3 29.17 1.6e5 37.67 1.7e5 29.33 1.8e6 29.83"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"RTN-opt"}, "2.2e3 29.54 59.06 31.16 543 30.04 776 29.63 26.42 36.92"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"QuaRot-opt"}, "1218 30.21 12.81 54.38 19.72 42.76 8.34 64.68 7.51 68.01"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"SpinQuant"}, "940 30.17 12.71 54.88 11.04 54.58 8.69 60.60 7.59 69.12"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"OSTQuant"}, "519 30.75 13.41 52.43 9.66 56.69 10.00 50.88 8.39 66.84"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"FlatQuant"}, "106 29.90 11.38 61.00 9.55 61.43 8.44 63.51 6.57 73.05"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"FPTQuant"}, "603 29.76 11.71 59.46 9.74 52.96 8.49 63.69 6.24 72.92"),
],
    protocol="Static quantization")

table(9, "Table 4", [
    {"model":"Llama-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-2 7B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-2 13B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-2 13B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-3 8B","benchmark":"Six commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16"}, "5.47 69.79 4.88 72.55 6.14 73.33"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"SmoothQuant*"}, "83.1 - 35.9 - 210 -"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"QuaRot*"}, "8.56 57.73 6.10 66.25 10.60 61.34"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"SpinQuant*"}, "6.14 63.52 5.44 68.56 7.96 66.98"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"OSTQuant"}, "6.38 65.88 5.34 69.87 7.98 68.32"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"FlatQuant*"}, "5.79 67.96 5.12 71.42 6.98 71.23"),
    ({"weight_bits":"4","activation_bits":"4","kv_bits":"4","method":"FPTQuant"}, "5.97 66.06 5.37 69.81 7.67 68.41"),
],
    protocol="Dynamic quantization",
    notes="* denotes baselines from the FlatQuant experiments.")

coverage("Tables 2 and 4 cover static and dynamic quantization. The initial comparison, transform ablations and appendix are omitted.")
