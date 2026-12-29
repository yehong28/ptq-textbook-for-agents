# Q254  STLA: Spatiotemporal Lookahead Alignment for Post-Training Quantization

table(8, "Table 2", [
    {"model":"OPT-125M","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-125M","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA2-7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA3-8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA3-8B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "27.65 26.56 14.62 16.07 10.86 12.71 5.47 7.26 6.14 9.45"),
    ({"weight_bits":"3","group_size":"256","method":"GPTQ","calibration":"C4"}, "43.89 37.61 16.72 17.87 12.68 14.78 6.54 8.42 8.23 12.80"),
    ({"weight_bits":"3","group_size":"256","method":"AWQ","calibration":"C4"}, "40.62 35.63 16.17 18.04 11.31 13.29 6.44 8.49 8.59 13.42"),
    ({"weight_bits":"3","group_size":"256","method":"GPTAQ","calibration":"C4"}, "42.52 36.17 16.57 17.88 12.90 14.94 6.24 8.22 8.00 12.58"),
    ({"weight_bits":"3","group_size":"256","method":"STLA","calibration":"C4"}, "31.01 29.26 15.24 17.12 11.06 13.17 6.09 7.99 7.82 11.88"),
])

table(8, "Table 3", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16"}, "78.78 73.82 45.05 76.15 69.38 41.76 64.16"),
    ({"weight_bits":"3","group_size":"256","method":"GPTQ","calibration":"C4"}, "76.50 67.80 41.55 70.24 68.43 34.08 59.77"),
    ({"weight_bits":"3","group_size":"256","method":"AWQ","calibration":"C4"}, "76.22 68.39 40.78 70.60 65.04 34.16 59.20"),
    ({"weight_bits":"3","group_size":"256","method":"GPTAQ","calibration":"C4"}, "77.48 69.23 41.81 71.76 68.67 34.66 60.60"),
    ({"weight_bits":"3","group_size":"256","method":"STLA","calibration":"C4"}, "77.64 70.96 42.32 72.61 69.22 38.52 61.88"),
],
    model="LLaMA2-7B",
    shots="0")

table(9, "Table 4", [
    {"model":"OPT-125M","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-125M","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA2-7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "27.65 26.56 14.62 16.07 10.86 12.71 5.47 7.26"),
    ({"weight_bits":"2","group_size":"256","method":"GPTQ","calibration":"C4"}, "282.64 161.18 57.17 59.00 36.55 48.81 30.10 41.03"),
    ({"weight_bits":"2","group_size":"256","method":"AWQ","calibration":"C4"}, "819.27 502.98 139.34 117.01 21.73 24.45 2.29E5 1.73E5"),
    ({"weight_bits":"2","group_size":"256","method":"GPTAQ","calibration":"C4"}, "189.80 108.10 43.76 41.74 28.44 29.49 18.86 16.27"),
    ({"weight_bits":"2","group_size":"256","method":"STLA","calibration":"C4"}, "62.33 50.69 25.31 26.89 15.41 17.75 10.02 12.31"),
])

table(9, "Table 5", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16"}, "78.78 73.82 45.05 76.15 69.38 41.76 64.16"),
    ({"weight_bits":"2","group_size":"256","method":"GPTQ","calibration":"C4"}, "60.77 39.27 24.06 39.31 52.64 22.94 39.83"),
    ({"weight_bits":"2","group_size":"256","method":"AWQ","calibration":"C4"}, "50.11 26.47 27.30 26.11 49.09 25.51 34.10"),
    ({"weight_bits":"2","group_size":"256","method":"GPTAQ","calibration":"C4"}, "65.13 44.70 26.71 46.65 57.06 22.39 43.77"),
    ({"weight_bits":"2","group_size":"256","method":"STLA","calibration":"C4"}, "74.27 55.89 31.66 57.64 62.19 27.66 51.55"),
],
    model="LLaMA2-7B",
    shots="0")

table(9, "Table 6", [
    {"weight_bits":"3","activation_bits":"4","model":"LLaMA3-8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","activation_bits":"4","model":"LLaMA3-8B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","activation_bits":"4","model":"LLaMA2-7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","activation_bits":"4","model":"LLaMA2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"2","activation_bits":"4","model":"LLaMA3-8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"2","activation_bits":"4","model":"LLaMA3-8B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"2","activation_bits":"4","model":"LLaMA2-7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"2","activation_bits":"4","model":"LLaMA2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"QuaRot+GPTQ"}, "10.82 16.62 7.10 9.58 49.44 60.86 42.21 46.86"),
    ({"method":"QuaRot+GPTAQ"}, "9.72 15.00 6.55 8.77 33.14 37.34 16.90 18.71"),
    ({"method":"QuaRot+STLA"}, "9.27 14.35 6.38 8.51 25.72 29.91 11.42 13.62"),
    ({"method":"SpinQuant+GPTQ"}, "9.61 13.38 6.91 8.62 40.71 46.89 45.60 41.64"),
    ({"method":"SpinQuant+GPTAQ"}, "9.30 12.87 6.51 8.13 27.18 29.19 19.43 19.15"),
    ({"method":"SpinQuant+STLA"}, "8.91 12.44 6.33 7.94 21.20 22.79 11.69 12.76"),
])

coverage("Tables 2–6 include weight-only and activation quantization, all baseline rows and both rotation variants. Table 1 and the appendix are excluded.")
