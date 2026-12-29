# 2408.08554  ABQ-LLM: Arbitrary-Bit Quantized Inference Acceleration for Large Language

table(6, "Table 2", [
    {"model":"LLaMA-7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-13B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-13B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-13B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-13B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"SmoothQuant","format":"W6A6","weight_bits":"6","activation_bits":"6"}, "6.03 7.47 5.42 6.97 6.20 7.76 5.18 7.67"),
    ({"method":"OmniQuant","format":"W6A6","weight_bits":"6","activation_bits":"6"}, "5.96 7.43 5.28 6.84 5.87 7.48 5.14 6.74"),
    ({"method":"I-LLM","format":"W6A6","weight_bits":"6","activation_bits":"6"}, "5.84 7.32 5.23 6.79 5.68 7.27 5.10 6.74"),
    ({"method":"ABQ-LLM","format":"W6A6","weight_bits":"6","activation_bits":"6"}, "5.81 7.27 5.21 6.77 5.63 7.21 5.00 6.64"),
    ({"method":"SmoothQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "22.25 32.22 40.05 47.18 83.12 77.27 35.88 43.19"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "11.26 14.51 10.87 13.78 14.26 18.02 12.30 14.55"),
    ({"method":"AffineQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "10.28 13.64 10.32 13.44 12.69 15.76 11.45 13.97"),
    ({"method":"I-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "9.10 12.33 7.99 10.96 10.55 12.92 9.76 12.57"),
    ({"method":"ABQ-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "8.63 12.10 7.69 10.90 9.31 12.85 8.62 11.47"),
    ({"method":"OmniQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "15.70 26.44 13.50 19.01 37.95 103.39 21.74 31.72"),
    ({"method":"AffineQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "9.76 15.52 9.21 12.55 1483 4688 12.30 29.32"),
    ({"method":"I-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "14.08 18.89 11.80 16.19 123.93 200.54 25.74 40.59"),
    ({"method":"ABQ-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "11.35 15.41 9.20 12.48 13.47 17.82 13.24 18.07"),
    ({"method":"ABQ-LLM","format":"W2*A8","weight_bits":"2","activation_bits":"8","mixed_precision":"Bit balance strategy"}, "7.59 10.00 6.49 8.53 7.85 10.33 6.65 10.01"),
])

table(7, "Table 3", [
    {"benchmark":"PiQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Winogrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"LLaMA-13B","method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "69.69 47.30 33.10 62.84 58.96 55.80 54.37"),
    ({"model":"LLaMA-13B","method":"AffineQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "66.32 43.90 29.61 64.10 56.88 54.70 52.58"),
    ({"model":"LLaMA-13B","method":"I-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "67.95 48.15 34.47 62.29 63.13 59.98 55.99"),
    ({"model":"LLaMA-13B","method":"ABQ-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "71.82 47.60 35.67 63.52 64.31 57.54 56.74"),
    ({"model":"LLaMA-13B","method":"OmniQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "66.76 45.62 30.20 61.13 52.93 55.72 52.06"),
    ({"model":"LLaMA-13B","method":"AffineQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "71.00 46.70 32.33 62.23 58.62 63.53 55.73"),
    ({"model":"LLaMA-13B","method":"I-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "67.46 43.73 29.69 62.41 53.37 55.09 51.95"),
    ({"model":"LLaMA-13B","method":"ABQ-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "72.03 46.72 31.74 65.17 58.71 62.50 56.15"),
    ({"model":"LLaMA-13B","method":"ABQ-LLM","format":"W2*A8","weight_bits":"2","activation_bits":"8","mixed_precision":"Bit balance strategy"}, "74.91 54.92 38.65 68.53 68.21 66.54 61.96"),
    ({"model":"LLaMA-2-13B","method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "67.08 45.66 32.25 63.73 58.39 54.61 53.62"),
    ({"model":"LLaMA-2-13B","method":"AffineQuant","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "67.68 46.63 32.85 65.90 60.62 54.14 54.63"),
    ({"model":"LLaMA-2-13B","method":"I-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "68.00 45.74 30.97 64.55 60.62 54.22 54.01"),
    ({"model":"LLaMA-2-13B","method":"ABQ-LLM","format":"W4A4","weight_bits":"4","activation_bits":"4"}, "69.04 47.01 33.53 64.74 62.70 54.38 55.23"),
    ({"model":"LLaMA-2-13B","method":"OmniQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "62.67 38.80 28.41 62.11 49.04 51.69 48.78"),
    ({"model":"LLaMA-2-13B","method":"AffineQuant","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "61.31 38.51 26.96 62.04 41.92 50.74 46.91"),
    ({"model":"LLaMA-2-13B","method":"I-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "61.86 38.67 26.45 62.17 43.30 51.85 47.38"),
    ({"model":"LLaMA-2-13B","method":"ABQ-LLM","format":"W2A8","weight_bits":"2","activation_bits":"8"}, "64.30 40.19 29.78 63.18 49.58 52.17 49.87"),
    ({"model":"LLaMA-2-13B","method":"ABQ-LLM","format":"W2*A8","weight_bits":"2","activation_bits":"8","mixed_precision":"Bit balance strategy"}, "73.50 49.79 35.15 70.15 67.45 58.87 59.15"),
])

coverage("Tables 2–3 include all perplexities and zero-shot data, preserving the starred bit-balance setting. Latency, other ablations and appendix results are omitted.")
