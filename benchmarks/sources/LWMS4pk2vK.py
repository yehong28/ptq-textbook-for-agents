# LWMS4pk2vK  Published as a conference paper at ICLR 2025

table(7, "Table 1", [
    {"benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Hella","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Wino","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"Llama2-7B","method":"Baseline"}, "5.47 7.26 44.20 76.00 78.07 76.30 46.42 69.30 65.05"),
    ({"model":"Llama2-7B","method":"J-LRD","protocol":"Palu, 50% compression"}, "5.62 7.75 45.40 75.57 77.48 75.97 45.31 69.22 64.82"),
    ({"model":"Llama2-7B","method":"G-LRD","protocol":"Palu, 50% compression"}, "6.01 9.82 43.60 73.39 76.33 73.02 42.57 66.77 62.61"),
    ({"model":"Llama2-7B","method":"M-LRD","protocol":"Palu, 50% compression"}, "6.75 12.01 39.60 65.35 74.76 67.17 35.24 64.64 57.79"),
    ({"model":"Llama3-8B-Inst","method":"Baseline"}, "8.28 13.01 43.20 75.80 78.62 81.61 56.83 71.90 67.99"),
    ({"model":"Llama3-8B-Inst","method":"J-LRD","protocol":"Palu, 50% compression"}, "9.12 15.90 43.40 73.20 76.50 79.63 51.96 72.45 66.19"),
    ({"model":"Llama3-8B-Inst","method":"G-LRD","protocol":"Palu, 50% compression"}, "10.11 17.87 42.60 70.36 76.06 76.30 48.99 72.38 64.45"),
    ({"model":"Llama3-8B-Inst","method":"M-LRD","protocol":"Palu, 50% compression"}, "12.38 23.02 38.80 63.04 73.67 69.78 42.58 62.51 58.40"),
])

table(8, "Table 2", [
    {"metric":"Perplexity","direction":"lower"},
    {"metric":"KV-Cache size","direction":"lower","unit":"GB"},
], [
    ({"method":"Baseline","kv_bits":"16"}, "5.12 64.0"),
    ({"method":"Palu-30%","kv_bits":"16"}, "5.25 44.8"),
    ({"method":"Palu-50%","kv_bits":"16"}, "5.63 32.0"),
    ({"method":"Atom","kv_bits":"3"}, "6.15 12.6"),
    ({"method":"KVQuant","kv_bits":"3"}, "5.35 12.0"),
    ({"method":"Palu-30%","kv_bits":"3"}, "5.33 8.4"),
    ({"method":"Palu-50%","kv_bits":"3"}, "5.77 6.0"),
    ({"method":"Atom","kv_bits":"2"}, "117.88 8.6"),
    ({"method":"KVQuant","kv_bits":"2"}, "6.95 8.0"),
    ({"method":"Palu-30%","kv_bits":"2"}, "5.76 5.6"),
    ({"method":"Palu-50%","kv_bits":"2"}, "6.41 4.0"),
],
    benchmark="WikiText-2",
    model="Llama2-7B",
    protocol="Perplexity sequence length 4096")

table(8, "Table 3", [
    {"metric":"Multi-QA","direction":"higher"},
    {"metric":"Single-QA","direction":"higher"},
    {"metric":"Summarization","direction":"higher"},
    {"metric":"Few-Shot","direction":"higher"},
    {"metric":"Code","direction":"higher"},
    {"metric":"Synthetic","direction":"higher"},
    {"metric":"Avg.","direction":"higher"},
], [
    ({"model":"Mistral-7B-v0.2","method":"Baseline","effective_bits":"16"}, "29.63 36.43 28.10 66.71 54.16 44.87 42.54"),
    ({"model":"Mistral-7B-v0.2","method":"Palu-30%","effective_bits":"16"}, "29.83 36.52 27.48 65.70 55.16 37.92 41.55"),
    ({"model":"Mistral-7B-v0.2","method":"Palu-50%","effective_bits":"16"}, "26.92 35.33 26.01 64.04 44.54 16.88 36.23"),
    ({"model":"Mistral-7B-v0.2","method":"KIVI-2","effective_bits":"3.16"}, "28.81 35.07 27.60 66.45 54.47 40.28 41.45"),
    ({"model":"Mistral-7B-v0.2","method":"Palu-30% (3 bits)","effective_bits":"3.13"}, "29.48 36.40 27.20 65.73 53.19 34.74 40.77"),
    ({"model":"Mistral-7B-v0.2","method":"Palu-50% (3 bits)","effective_bits":"3.13"}, "26.73 32.72 25.73 63.25 44.43 18.57 35.71"),
    ({"model":"LongChat-7B-v1.5","method":"Baseline","effective_bits":"16"}, "23.95 31.12 26.74 63.80 56.91 15.25 36.32"),
    ({"model":"LongChat-7B-v1.5","method":"Palu-30%","effective_bits":"16"}, "22.42 29.43 25.52 62.87 58.99 14.25 35.45"),
    ({"model":"LongChat-7B-v1.5","method":"Palu-50%","effective_bits":"16"}, "22.61 25.33 22.73 60.12 43.52 6.84 30.82"),
    ({"model":"LongChat-7B-v1.5","method":"KIVI-2","effective_bits":"3.16"}, "23.24 30.19 26.47 63.54 53.51 16.13 35.60"),
    ({"model":"LongChat-7B-v1.5","method":"Palu-30% (3 bits)","effective_bits":"3.13"}, "23.12 29.21 25.04 61.99 54.38 11.25 34.33"),
    ({"model":"LongChat-7B-v1.5","method":"Palu-50% (3 bits)","effective_bits":"3.13"}, "18.56 24.14 22.35 58.76 40.50 6.02 29.03"),
],
    benchmark="LongBench",
    protocol="Average KV bits include parameter overhead at 10K context")

coverage("Tables 1–3 include decomposition, quantized cache and LongBench quality results. Compression ratios, hardware speedups and ablations are excluded.")
