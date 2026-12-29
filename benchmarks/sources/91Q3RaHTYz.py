# 91Q3RaHTYz  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"ScienceQA-IMG","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Redux","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Reported task average","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "88.89 86.07 77.11 81.70 94.62 93.00 28.02 78.49"),
    ({"method":"RTN","weight_bits":"3"}, "83.74 81.50 69.26 74.86 85.44 67.40 12.09 67.76"),
    ({"method":"RTN","weight_bits":"2"}, "24.49 38.30 24.23 17.74 1.29 1.60 0.00 15.38"),
    ({"method":"GPTQ","weight_bits":"3"}, "84.48 79.98 70.91 71.90 88.93 69.40 10.99 68.08"),
    ({"method":"GPTQ","weight_bits":"2"}, "— — — — — — — —"),
    ({"method":"AWQ","weight_bits":"3"}, "84.98 83.19 72.88 70.79 87.72 80.00 18.68 71.18"),
    ({"method":"AWQ","weight_bits":"2"}, "69.61 58.38 42.49 39.74 22.44 12.40 1.65 35.24"),
    ({"method":"OmniQuant","weight_bits":"3"}, "85.32 81.66 70.35 75.05 89.61 77.80 13.19 70.43"),
    ({"method":"OmniQuant","weight_bits":"2"}, "22.56 36.13 14.37 19.96 5.38 4.00 0.00 14.63"),
    ({"method":"LLM-QAT","weight_bits":"3"}, "82.15 81.56 69.58 68.58 86.13 66.40 13.74 66.88"),
    ({"method":"LLM-QAT","weight_bits":"2"}, "21.42 9.36 8.12 13.31 1.82 3.20 0.00 8.18"),
    ({"method":"BitDistiller","weight_bits":"3"}, "84.63 82.64 72.40 60.63 92.19 80.20 19.23 70.27"),
    ({"method":"BitDistiller","weight_bits":"2"}, "74.37 68.12 64.09 44.36 78.39 49.40 9.89 55.52"),
    ({"method":"OPQ","weight_bits":"3"}, "84.78 83.90 73.28 75.42 92.27 85.20 20.33 73.60"),
    ({"method":"OPQ","weight_bits":"2"}, "75.81 78.89 65.16 71.90 83.62 55.40 12.09 63.27"),
],
    model="Qwen3.5-4B")

table(8, "Table 1", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Redux","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Reported task average","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "85.36 75.39 84.47 92.95 84.20 23.08 74.24"),
    ({"method":"RTN","weight_bits":"3"}, "72.85 60.46 69.50 79.91 67.60 12.64 60.49"),
    ({"method":"RTN","weight_bits":"2"}, "9.47 9.05 8.13 1.97 0.60 0.00 4.87"),
    ({"method":"GPTQ","weight_bits":"3"}, "67.14 64.16 77.63 88.86 72.20 12.09 63.68"),
    ({"method":"GPTQ","weight_bits":"2"}, "— — — — — — —"),
    ({"method":"AWQ","weight_bits":"3"}, "81.94 67.09 79.30 90.83 73.60 15.38 68.02"),
    ({"method":"AWQ","weight_bits":"2"}, "16.65 26.63 20.89 1.90 1.40 0.00 11.24"),
    ({"method":"OmniQuant","weight_bits":"3"}, "77.42 67.89 70.43 85.29 71.80 19.23 65.34"),
    ({"method":"OmniQuant","weight_bits":"2"}, "0.92 1.02 4.99 0.61 0.60 0.00 1.36"),
    ({"method":"LLM-QAT","weight_bits":"3"}, "79.38 67.56 68.95 85.67 66.40 16.48 64.07"),
    ({"method":"LLM-QAT","weight_bits":"2"}, "1.20 0.96 9.06 0.08 0.80 0.00 2.02"),
    ({"method":"BitDistiller","weight_bits":"3"}, "81.10 70.30 75.40 90.70 75.40 19.78 68.78"),
    ({"method":"BitDistiller","weight_bits":"2"}, "63.22 30.93 49.17 76.50 48.00 11.54 46.56"),
    ({"method":"OPQ","weight_bits":"3"}, "82.48 71.54 82.26 91.43 76.40 20.33 70.74"),
    ({"method":"OPQ","weight_bits":"2"}, "64.36 55.46 75.05 80.52 48.80 12.09 56.05"),
],
    model="Qwen3-8B")

table(8, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"model":"Qwen3.5-4B","method":"BF16"}, "9.586"),
    ({"model":"Qwen3.5-4B","method":"RTN","weight_bits":"3"}, "12.220"),
    ({"model":"Qwen3.5-4B","method":"GPTQ","weight_bits":"3"}, "10.701"),
    ({"model":"Qwen3.5-4B","method":"AWQ","weight_bits":"3"}, "10.955"),
    ({"model":"Qwen3.5-4B","method":"OmniQuant","weight_bits":"3"}, "11.373"),
    ({"model":"Qwen3.5-4B","method":"LLM-QAT","weight_bits":"3"}, "11.175"),
    ({"model":"Qwen3.5-4B","method":"BitDistiller","weight_bits":"3"}, "10.842"),
    ({"model":"Qwen3.5-4B","method":"OPQ","weight_bits":"3"}, "10.570"),
])

coverage("Tables 1–2 include both deployment precisions and WikiText-2. The unavailable visual column on Qwen3-8B and component ablations are omitted.")
