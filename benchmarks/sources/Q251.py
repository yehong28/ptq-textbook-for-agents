# Q251  PatternKV: Flattening KV Representation Expands Quantization Headroom

table(7, "Table 1", [
    {"split":"MQA"},
    {"split":"SQA"},
    {"split":"Summ."},
    {"split":"Few-shot"},
    {"split":"Synth."},
    {"split":"Code"},
    {"split":"Avg"},
], [
    ({"model":"Llama3.1-8B-Instruct","method":"FP16","kv_bits":"16"}, "36.63 46.56 25.54 61.16 59.99 59.42 46.59"),
    ({"model":"Llama3.1-8B-Instruct","method":"KIVI","kv_bits":"2"}, "34.86 43.96 24.98 60.35 54.43 55.53 44.33"),
    ({"model":"Llama3.1-8B-Instruct","method":"ZipCache","kv_bits":"2"}, "32.65 40.52 24.02 59.86 47.44 60.91 42.49"),
    ({"model":"Llama3.1-8B-Instruct","method":"SKVQ","kv_bits":"2"}, "34.81 42.59 24.83 59.74 52.81 61.45 44.25"),
    ({"model":"Llama3.1-8B-Instruct","method":"OTT","kv_bits":"2"}, "34.34 43.41 25.19 59.64 55.45 62.48 44.84"),
    ({"model":"Llama3.1-8B-Instruct","method":"PatternKV","kv_bits":"2"}, "35.49 45.08 25.12 60.58 57.89 56.55 45.33"),
    ({"model":"Llama3.1-70B-Instruct","method":"FP16","kv_bits":"16"}, "52.68 49.56 25.67 66.18 72.67 46.80 51.81"),
    ({"model":"Llama3.1-70B-Instruct","method":"KIVI","kv_bits":"2"}, "52.41 48.92 25.45 65.73 72.58 46.62 51.48"),
    ({"model":"Llama3.1-70B-Instruct","method":"ZipCache","kv_bits":"2"}, "36.98 45.44 23.28 58.57 67.92 58.37 46.55"),
    ({"model":"Llama3.1-70B-Instruct","method":"SKVQ","kv_bits":"2"}, "- - - - - - -"),
    ({"model":"Llama3.1-70B-Instruct","method":"OTT","kv_bits":"2"}, "40.72 47.36 24.74 60.05 68.50 59.97 48.43"),
    ({"model":"Llama3.1-70B-Instruct","method":"PatternKV","kv_bits":"2"}, "52.45 49.19 25.21 65.76 72.67 47.65 51.61"),
    ({"model":"Qwen2.5-7B-Instruct","method":"FP16","kv_bits":"16"}, "38.03 45.40 23.37 59.85 58.83 62.84 46.13"),
    ({"model":"Qwen2.5-7B-Instruct","method":"KIVI","kv_bits":"2"}, "35.77 42.73 22.80 58.13 51.50 56.25 43.08"),
    ({"model":"Qwen2.5-7B-Instruct","method":"PatternKV","kv_bits":"2"}, "36.36 43.93 22.77 59.21 55.17 56.67 44.18"),
],
    benchmark="LongBench",
    metric="Score",
    direction="higher")

table(8, "Table 2", [
    {"benchmark":"AIME 25","metric":"Avg@8"},
    {"benchmark":"AIME 25","metric":"Maj@8"},
    {"benchmark":"AIME 24","metric":"Avg@8"},
    {"benchmark":"AIME 24","metric":"Maj@8"},
    {"benchmark":"AMC 24","metric":"Avg@8"},
    {"benchmark":"AMC 24","metric":"Maj@8"},
    {"benchmark":"AMC 23","metric":"Avg@8"},
    {"benchmark":"AMC 23","metric":"Maj@8"},
], [
    ({"model":"Llama-8B","method":"FP16","kv_bits":"16"}, "32.33 37.93 37.93 61.55 53.06 60.22 85.58 90.13"),
    ({"model":"Llama-8B","method":"KIVI","kv_bits":"2"}, "12.50 17.33 10.83 14.0 30.52 46.05 62.19 78.0"),
    ({"model":"Llama-8B","method":"PatternKV","kv_bits":"2"}, "17.50 27.17 16.25 21.33 34.44 42.11 63.44 83.13"),
    ({"model":"Qwen-7B","method":"FP16","kv_bits":"16"}, "38.39 52.14 51.67 71.67 60.51 63.18 90.06 94.87"),
    ({"model":"Qwen-7B","method":"KIVI","kv_bits":"2"}, "27.92 35.0 43.75 59.33 56.11 64.0 83.33 90.0"),
    ({"model":"Qwen-7B","method":"PatternKV","kv_bits":"2"}, "30.42 41.33 42.92 53.67 57.22 65.89 84.06 90.26"),
    ({"model":"Qwen-14B","method":"FP16","kv_bits":"16"}, "45.83 63.17 64.58 75.83 65.00 67.56 92.50 95.0"),
    ({"model":"Qwen-14B","method":"KIVI","kv_bits":"2"}, "37.08 50.5 45.00 60.83 57.22 64.67 85.62 92.5"),
    ({"model":"Qwen-14B","method":"PatternKV","kv_bits":"2"}, "35.42 46.67 47.92 68.16 62.22 67.78 88.12 92.5"),
],
    direction="higher")

coverage("Tables 1 and 2 include the LongBench and long-CoT comparisons, separating Avg@8 from Maj@8. Ablations and the four-bit appendix are excluded.")
