# Q165  GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE LLMs

table(6, "Table 1", [
    {"model":"DeepSeekV2-Lite","benchmark":"WikiText2","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"DeepSeekV2-Lite","benchmark":"C4","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"DeepSeekV2-Lite","benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen1.5-MoE-A2.7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Qwen1.5-MoE-A2.7B","benchmark":"C4","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Qwen1.5-MoE-A2.7B","benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3-30B-A3B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Qwen3-30B-A3B","benchmark":"C4","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Qwen3-30B-A3B","benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Mixtral-8×7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Mixtral-8×7B","benchmark":"C4","metric":"Perplexity","direction":"lower","split":"test"},
    {"model":"Mixtral-8×7B","benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP","effective_bits":"16.0"}, "6.31 9.32 64.24 7.22 10.01 62.32 8.71 14.06 71.57 3.84 7.40 70.97"),
    ({"effective_bits":"2.5","method":"Uniform","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "8.14 13.59 59.81 10.36 20.67 44.12 10.29 17.45 65.58 6.10 10.35 65.49"),
    ({"effective_bits":"2.5","method":"PMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "6.95 10.74 59.60 9.01 13.57 54.57 10.94 17.01 61.96 5.10 9.21 64.34"),
    ({"effective_bits":"2.5","method":"GEMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "6.65 10.51 60.73 8.02 12.25 58.38 9.39 15.19 65.69 5.03 9.02 65.13"),
    ({"effective_bits":"2.0","method":"Uniform","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "9.57 16.90 50.06 14.25 34.59 41.06 10.97 19.05 61.28 6.29 11.73 55.72"),
    ({"effective_bits":"2.0","method":"PMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "7.99 12.55 52.52 10.47 16.29 52.41 13.91 19.84 51.39 6.10 11.36 60.38"),
    ({"effective_bits":"2.0","method":"GEMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "7.27 11.93 53.80 8.79 14.44 54.87 10.34 16.77 60.53 6.03 10.89 59.98"),
    ({"effective_bits":"1.5","method":"Uniform","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "15.37 32.04 45.07 50.73 169.65 35.96 21.09 47.80 49.42 10.67 25.39 47.45"),
    ({"effective_bits":"1.5","method":"PMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "11.05 18.31 46.91 14.10 23.88 47.58 20.85 34.59 42.08 8.47 20.77 51.78"),
    ({"effective_bits":"1.5","method":"GEMQ","calibration":"128 WikiText2 training sequences of 2048 tokens","group_size":"128","protocol":"Bits per expert"}, "9.15 16.64 47.27 12.69 21.63 50.55 12.16 20.46 52.45 7.93 16.20 52.00"),
])

table(6, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Baseline-specific task set","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"SpQR","weight_bits":"2.5","activation_bits":"16","protocol":"SpQR comparison","notes":"Gap to FP -8.52%"}, "5.40 9.35 64.92"),
    ({"method":"GEMQ","weight_bits":"2.5","activation_bits":"16","protocol":"SpQR comparison","notes":"Gap to FP -8.23%"}, "5.03 9.02 65.13"),
    ({"method":"SpQR","weight_bits":"1.5","activation_bits":"16","protocol":"SpQR comparison","notes":"Gap to FP -55.09%"}, "Inf Inf 31.87"),
    ({"method":"GEMQ","weight_bits":"1.5","activation_bits":"16","protocol":"SpQR comparison","notes":"Gap to FP -26.73%"}, "7.93 16.20 52.00"),
    ({"method":"MoEQuant","weight_bits":"3","activation_bits":"16","protocol":"MoEQuant comparison","notes":"Gap to FP -13.29%"}, "4.90 8.24 57.24"),
    ({"method":"GEMQ","weight_bits":"3","activation_bits":"16","protocol":"MoEQuant comparison","notes":"Gap to FP -6.90%"}, "4.37 8.06 59.49"),
    ({"method":"EAQuant","weight_bits":"3","activation_bits":"4","protocol":"EAQuant comparison","notes":"Gap to FP -7.0%"}, "5.27 8.23 71.23"),
    ({"method":"GEMQ","weight_bits":"3","activation_bits":"16","protocol":"EAQuant comparison","notes":"Gap to FP -2.0%"}, "4.37 8.06 76.10"),
    ({"method":"GEMQ","weight_bits":"2.5","activation_bits":"16","protocol":"EAQuant comparison","notes":"Gap to FP -6.6%"}, "5.03 9.02 72.52"),
],
    model="Mixtral-8×7B")

table(6, "Table 3", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","split":"test"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","split":"test"},
    {"benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP"}, "3.84 7.40 70.97 57.77"),
    ({"effective_bits":"2.5","calibration":"C4","method":"PMQ"}, "5.10 9.21 64.34 33.06"),
    ({"effective_bits":"2.5","calibration":"C4","method":"GEMQ"}, "5.03 9.02 65.13 31.77"),
    ({"effective_bits":"2.5","calibration":"M+C4","method":"PMQ"}, "5.20 9.25 65.23 41.93"),
    ({"effective_bits":"2.5","calibration":"M+C4","method":"GEMQ"}, "5.18 9.17 66.47 42.30"),
    ({"effective_bits":"2.0","calibration":"C4","method":"PMQ"}, "6.10 11.36 60.38 19.48"),
    ({"effective_bits":"2.0","calibration":"C4","method":"GEMQ"}, "6.03 10.89 59.98 12.89"),
    ({"effective_bits":"2.0","calibration":"M+C4","method":"PMQ"}, "6.16 11.25 60.20 23.84"),
    ({"effective_bits":"2.0","calibration":"M+C4","method":"GEMQ"}, "6.03 10.77 61.07 23.12"),
],
    model="Mixtral-8×7B",
    notes="M denotes MATH.")

coverage("Tables 1–3 include MoE budgets, comparison-specific task sets and calibration sensitivity. Later resource and routing tables, appendix and plots are outside this extraction.")
