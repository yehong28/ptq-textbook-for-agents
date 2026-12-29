# 2402.12065  WKVQuant: Quantizing Weight and Key/Value Cache for Large Language

table(7, "Table 2", [
    {"benchmark":"Longtext","metric":"Average score","direction":"higher"},
    {"benchmark":"Zero-shot commonsense tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16","format":"FP16","model":"LLaMA-2-7B"}, "34.69 58.30 5.47 37.91 7.26"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-2-7B"}, "34.71 57.74 5.62 241.52 7.46"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-2-7B"}, "11.16 45.44 14.34 10304.68 20.18"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-7B"}, "31.34 56.75 6.09 64.39 8.98"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-7B"}, "34.48 58.38 5.64 38.85 7.49"),
    ({"method":"FP16","format":"FP16","model":"LLaMA-2-13B"}, "34.12 61.32 4.88 50.93 6.72"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-2-13B"}, "34.06 60.55 4.99 50.25 6.84"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-2-13B"}, "16.35 47.46 12.39 263.60 17.51"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-13B"}, "31.72 59.82 5.18 55.95 7.30"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-13B"}, "32.52 60.34 5.00 52.36 6.89"),
    ({"method":"FP16","format":"FP16","model":"LLaMA-7B"}, "34.80 57.68 5.67 41.15 7.34"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-7B"}, "33.54 57.30 5.83 43.70 7.51"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-7B"}, "7.83 46.53 11.58 231.46 16.19"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-7B"}, "28.80 56.84 6.25 51.96 8.17"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-7B"}, "33.86 57.91 5.80 44.02 7.54"),
    ({"method":"FP16","format":"FP16","model":"LLaMA-13B"}, "36.02 60.60 5.09 28.09 6.79"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-13B"}, "35.14 60.10 5.19 29.25 6.90"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-13B"}, "11.55 43.56 11.18 115.38 16.37"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-13B"}, "28.79 58.92 5.64 32.78 7.86"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-13B"}, "35.50 60.44 5.21 27.74 6.93"),
])

table(7, "Table 3", [
    {"benchmark":"Qasper"},
    {"benchmark":"2WikiMultihopQA"},
    {"benchmark":"HotpotQA"},
    {"benchmark":"TriviaQA"},
    {"benchmark":"LCC"},
    {"benchmark":"Longtext average"},
], [
    ({"method":"FP16","format":"FP16","model":"LLaMA-2-7B"}, "7.81 7.53 8.44 84.21 65.49 34.69"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-2-7B"}, "7.68 9.35 8.55 84.88 63.12 34.71"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-2-7B"}, "4.47 5.51 3.94 18.55 23.35 11.16"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-7B"}, "6.18 8.69 7.07 77.81 56.96 31.34"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-2-7B"}, "7.57 9.64 8.31 84.11 62.79 34.48"),
    ({"method":"FP16","format":"FP16","model":"LLaMA-7B"}, "7.19 9.60 9.70 83.49 64.04 34.80"),
    ({"method":"GPTQ","format":"W4","weight_bits":"4","model":"LLaMA-7B"}, "6.31 9.91 9.36 79.51 62.61 33.54"),
    ({"method":"OmniQuant","format":"W4A4","weight_bits":"4","activation_bits":"4","model":"LLaMA-7B"}, "2.77 4.57 3.54 13.19 15.11 7.83"),
    ({"method":"OmniQuant†","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-7B"}, "4.53 8.01 7.51 66.23 57.74 28.80"),
    ({"method":"WKVQuant","format":"W4KV4","weight_bits":"4","kv_bits":"4","model":"LLaMA-7B"}, "6.75 10.23 9.18 81.21 61.93 33.86"),
],
    metric="Longtext score",
    direction="higher")

coverage("Tables 2–3 include all quality columns as printed. The text lists more long-context datasets than the table, so reported averages are retained without reconstruction. Ablations and memory are omitted.")
