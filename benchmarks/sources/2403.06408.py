# 2403.06408  What Makes Quantization for Large Language Models Hard?

table(6, "Table 1", [
    {"model":"Bloom-560M"},
    {"model":"Bloom-1.1B"},
    {"model":"Bloom-3B"},
    {"model":"Bloom-7.1B"},
    {"model":"OPT-350M"},
    {"model":"OPT-1.3B"},
    {"model":"OPT-6.7B"},
    {"model":"OPT-13B"},
    {"model":"OPT-30B"},
    {"model":"OPT-66B"},
    {"model":"Llama-7B"},
    {"model":"Llama-13B"},
    {"model":"Llama-30B"},
    {"model":"Llama-65B"},
], [
    ({"method":"full","weight_bits":"16","activation_bits":"16","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "19.36 24.33 11.83 10.32 15.89 11.35 8.84 8.32 7.93 7.14 19.7 13.3 10.3 10.18"),
    ({"method":"Uniform","weight_bits":"4","activation_bits":"16","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "24.19 29.97 13.41 11.45 15.95 11.34 8.86 8.30 7.93 8.65 25.05 14.98 11.78 11.42"),
    ({"method":"Non uniform","weight_bits":"4","activation_bits":"16","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "22.02 27.67 12.87 10.98 15.89 11.35 8.84 8.30 7.93 7.14 20.92 15.55 11.03 11.29"),
    ({"method":"Uniform","weight_bits":"8","activation_bits":"8","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "26.14 36.88 14.98 15.64 18.28 12.2 18.83 3300 1328 2254 100.81 52.41 57.91 26.88"),
    ({"method":"Non uniform","weight_bits":"8","activation_bits":"8","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "19.78 24.42 11.90 10.36 15.95 11.51 8.86 8.34 7.93 7.38 22.28 16.14 12.62 15.13"),
    ({"method":"Uniform","weight_bits":"4","activation_bits":"8","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "33.31 44.56 17.28 17.52 18.33 12.16 18.58 3352 1262 2379 453.05 75.81 711 1095"),
    ({"method":"Non uniform","weight_bits":"4","activation_bits":"8","benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "22.67 27.72 12.91 11.03 15.92 11.49 8.86 8.32 7.93 7.38 21.02 15.58 11.07 12.01"),
    ({"method":"full","weight_bits":"16","activation_bits":"16","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "27.83 22.98 18.08 15.83 22.94 16.20 12.91 12.38 11.78 9.57 7.67 7.14 6.50 6.12"),
    ({"method":"Uniform","weight_bits":"4","activation_bits":"16","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "34.22 27.41 20.56 17.52 22.98 16.20 12.95 12.38 11.78 10.25 9.12 7.94 7.09 6.83"),
    ({"method":"Non uniform","weight_bits":"4","activation_bits":"16","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "31.84 25.39 19.55 16.75 22.98 16.20 12.91 12.38 11.78 10.21 8.23 7.56 6.79 6.34"),
    ({"method":"Uniform","weight_bits":"8","activation_bits":"8","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "34.84 35.81 21.59 20.64 26.88 17.94 98.88 6116 2790 4931 20.05 18.00 19.36 18.22"),
    ({"method":"Non uniform","weight_bits":"8","activation_bits":"8","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "28.33 23.08 18.14 15.89 22.98 16.42 12.95 12.40 11.78 10.21 7.68 7.16 6.52 6.13"),
    ({"method":"Uniform","weight_bits":"4","activation_bits":"8","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "43.44 45.19 25.09 22.8 26.92 17.86 100.81 6116 2812 5191 39.09 28.94 30.39 28.05"),
    ({"method":"Non uniform","weight_bits":"4","activation_bits":"8","benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"First 2000 test samples"}, "32.53 25.48 19.62 16.81 22.98 16.42 12.95 12.38 11.78 10.34 8.26 7.58 6.81 6.38"),
    ({"method":"full","weight_bits":"16","activation_bits":"16","benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"}, "64.59 69.40. 73.98 77.39 67.57 75.35 81.25 80.71 81.99 83.01 88.58 89.42 90.31 90.82"),
    ({"method":"Uniform","weight_bits":"4","activation_bits":"16","benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"}, "58.08 65.00 72.85 76.69 63.50 59.01 75.19 77.28 69.89 41.01 85.77 87.06 88.09 88.77"),
    ({"method":"Non uniform","weight_bits":"4","activation_bits":"16","benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"}, "61.88 68.27 71.68 76.96 64.37 70.79 79.22 79.44 80.55 81.63 87.08 88.64 89.98 90.29"),
    ({"method":"Uniform","weight_bits":"8","activation_bits":"8","benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"}, "59.77 61.90 68.62 66.87 64.61 72.91 41.75 5.38 3.37 0.84 86.03 84.10 65.00 80.45"),
    ({"method":"Non uniform","weight_bits":"8","activation_bits":"8","benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"}, "64.70 68.99 73.77 77.39 67.65 74.76 80.94 80.47 81.84 82.49 88.52 89.46 90.37 90.32"),
])

table(6, "Table 2", [
    {"benchmark":"Wikitext-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Full Precision","weight_bits":"16","activation_bits":"16"}, "19.70 7.67"),
    ({"method":"Non-uniform (Ours)","weight_bits":"4","activation_bits":"16"}, "20.92 8.23"),
    ({"method":"RTN (alias of Uniform Quant.)","weight_bits":"4","activation_bits":"16"}, "25.05 9.12"),
    ({"method":"GPTQ (Frantar et al. 2022)","weight_bits":"4","activation_bits":"16"}, "21.09 8.48"),
    ({"method":"AWQ (Lin et al. 2023)","weight_bits":"4","activation_bits":"16"}, "20.77 8.03"),
],
    model="LLaMA-7b")

table(7, "Table 3", [
    {"benchmark":"MMLU","metric":"Humanities accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"STEM accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Social Sciences accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Other accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full Prec."}, "34.80 35.12 30.29 38.07 37.95"),
    ({"method":"Uniform"}, "31.63 34.13 27.55 33.38 33.92"),
    ({"method":"Non-uniform"}, "34.43 33.29 31.48 38.40 35.83"),
],
    model="LLaMA-7B",
    shots="4")

coverage("Tables 1–3 include all model-size, dataset and MMLU comparisons. The restricted perplexity sample size in Table 1 is retained. Figures are excluded.")
