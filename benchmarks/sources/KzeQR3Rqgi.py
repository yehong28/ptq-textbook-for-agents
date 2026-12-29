# KzeQR3Rqgi  000

table(6, "Table 2", [
    {"model":"LLaMA-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 7B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 7B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-2 70B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 70B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 70B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3 8B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3 8B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full precision †","format":"FP16"}, "5.47 64.09 41.83 3.53 70.54 65.44 6.13 67.16 62.13"),
    ({"method":"SmoothQuant †","weight_bits":"4","activation_bits":"4"}, "1.51e4 35.44 26.04 – – – 4.71e5 36.34 25.17"),
    ({"method":"SmoothQuant, g128 †","weight_bits":"4","activation_bits":"4","group_size":"128"}, "7.49 57.15 30.40 – – – 17.26 48.97 29.30"),
    ({"method":"QuaRot †","weight_bits":"4","activation_bits":"4"}, "6.15 59.53 33.58 – – – 8.41 59.12 47.29"),
    ({"method":"SpinQuant †","weight_bits":"4","activation_bits":"4"}, "6.00 61.00 34.80 – – – 8.26 61.75 49.93"),
    ({"method":"SERQ","weight_bits":"4","activation_bits":"4","effective_bits":"4.24"}, "5.939 62.52 37.49 3.638 69.59 63.72 7.708 62.98 54.69"),
    ({"method":"ResCom","weight_bits":"4","activation_bits":"4","effective_bits":"4.30"}, "5.847 62.30 38.25 3.597 70.00 64.16 7.147 64.89 57.58"),
],
    notes="† denotes published SERQ values. ResCom factor cost is nominal.")

table(6, "Table 2", [
    {"model":"LLaMA-2 13B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 13B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 13B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-3.2 1B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 1B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 1B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-3.2 3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 3B","benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 3B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full precision †","format":"FP16"}, "4.88 66.53 52.04 9.75 54.82 36.76 7.81 62.66 54.06"),
    ({"method":"SmoothQuant †","weight_bits":"4","activation_bits":"4"}, "1.32e4 34.53 23.85 1.53e5 35.59 24.37 3.73e4 35.72 23.41"),
    ({"method":"SmoothQuant, g128 †","weight_bits":"4","activation_bits":"4","group_size":"128"}, "6.31 61.28 39.83 69.22 40.04 24.43 53.33 44.17 27.31"),
    ({"method":"QuaRot †","weight_bits":"4","activation_bits":"4"}, "5.41 62.55 47.25 13.17 50.03 26.64 9.73 55.76 44.75"),
    ({"method":"SpinQuant †","weight_bits":"4","activation_bits":"4"}, "5.20 64.80 47.80 13.47 48.95 26.38 10.15 56.88 42.42"),
    ({"method":"SERQ","weight_bits":"4","activation_bits":"4","effective_bits":"4.24"}, "5.227 66.08 49.20 12.461 50.93 31.05 9.177 58.98 47.96"),
    ({"method":"ResCom","weight_bits":"4","activation_bits":"4","effective_bits":"4.30"}, "5.148 66.22 49.35 12.071 51.02 31.21 8.964 60.14 49.29"),
],
    notes="† denotes published SERQ values. ResCom factor cost is nominal.")

table(7, "Table 3", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16","model":"Mistral-7B-v0.3"}, "5.522 8.480 68.77 59.66"),
    ({"method":"Direct rounding","model":"Mistral-7B-v0.3","weight_bits":"4","activation_bits":"4"}, "5.77e3 3.69e3 35.32 24.43"),
    ({"method":"SERQ","model":"Mistral-7B-v0.3","weight_bits":"4","activation_bits":"4"}, "5.663 8.244 67.10 56.12"),
    ({"method":"ResCom","model":"Mistral-7B-v0.3","weight_bits":"4","activation_bits":"4"}, "5.617 8.188 67.13 56.73"),
    ({"method":"BF16","model":"Gemma-3-1B-PT"}, "14.088 19.980 56.69 24.81"),
    ({"method":"Direct rounding","model":"Gemma-3-1B-PT","weight_bits":"4","activation_bits":"4"}, "1.68e4 1.36e4 35.50 23.99"),
    ({"method":"SERQ","model":"Gemma-3-1B-PT","weight_bits":"4","activation_bits":"4"}, "17.332 23.895 53.02 24.60"),
    ({"method":"ResCom","model":"Gemma-3-1B-PT","weight_bits":"4","activation_bits":"4"}, "17.268 21.850 53.17 24.80"),
    ({"method":"BF16","model":"Gemma-3-4B-PT"}, "10.695 16.755 66.63 57.83"),
    ({"method":"Direct rounding","model":"Gemma-3-4B-PT","weight_bits":"4","activation_bits":"4"}, "8.47e4 6.40e4 35.22 24.75"),
    ({"method":"SERQ","model":"Gemma-3-4B-PT","weight_bits":"4","activation_bits":"4"}, "12.522 17.347 62.12 50.55"),
    ({"method":"ResCom","model":"Gemma-3-4B-PT","weight_bits":"4","activation_bits":"4"}, "12.191 16.557 62.96 52.17"),
])

table(8, "Table 5", [
    {"benchmark":"GSM8K","metric":"Strict","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"GSM8K","metric":"Flexible","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"QMSum","benchmark_version":"LongBench","protocol":"7500-token budget","metric":"Score","direction":"higher"},
    {"benchmark":"SAMSum","benchmark_version":"LongBench","protocol":"7500-token budget","metric":"Score","direction":"higher"},
    {"benchmark":"RepoBench-P","benchmark_version":"LongBench","protocol":"7500-token budget","metric":"Score","direction":"higher"},
], [
    ({"method":"Full precision †","model":"Llama-3-8B","format":"FP16"}, "48.07 47.69 23.43 46.26 66.56"),
    ({"method":"L²QER †","model":"Llama-3-8B","weight_bits":"4","activation_bits":"4"}, "7.96 7.66 0.09 1.98 5.65"),
    ({"method":"SERQ","model":"Llama-3-8B","weight_bits":"4","activation_bits":"4"}, "24.56 23.96 21.12 42.31 61.03"),
    ({"method":"ResCom","model":"Llama-3-8B","weight_bits":"4","activation_bits":"4"}, "36.54 36.16 22.96 44.40 65.04"),
    ({"method":"Full precision †","model":"Llama-3.2-3B","format":"FP16"}, "26.08 25.93 23.94 42.98 64.42"),
    ({"method":"L²QER †","model":"Llama-3.2-3B","weight_bits":"4","activation_bits":"4"}, "3.56 2.73 14.92 33.87 41.99"),
    ({"method":"SERQ","model":"Llama-3.2-3B","weight_bits":"4","activation_bits":"4"}, "13.80 13.42 20.67 41.03 62.39"),
    ({"method":"ResCom","model":"Llama-3.2-3B","weight_bits":"4","activation_bits":"4"}, "17.21 16.91 21.72 41.17 62.64"),
    ({"method":"SERQ","model":"Gemma-3-1B-PT","weight_bits":"4","activation_bits":"4"}, "2.12 1.36 14.15 6.30 42.78"),
    ({"method":"ResCom","model":"Gemma-3-1B-PT","weight_bits":"4","activation_bits":"4"}, "1.82 0.99 15.10 7.33 43.92"),
    ({"method":"SERQ","model":"Gemma-3-4B-PT","weight_bits":"4","activation_bits":"4"}, "16.22 16.00 16.25 16.73 53.36"),
    ({"method":"ResCom","model":"Gemma-3-4B-PT","weight_bits":"4","activation_bits":"4"}, "23.05 22.82 20.75 8.17 59.36"),
],
    notes="† denotes published SERQ values.")

coverage("Tables 2, 3(a) and 5 cover published and paired quality results, cross-family controls, reasoning and long-context tasks. Table 3(b), transfer, stability and rank ablations are excluded.")
