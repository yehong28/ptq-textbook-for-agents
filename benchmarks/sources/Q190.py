# Q190  LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment

table(7, "Table 1", [
    {"model":"Llama-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-3 8B","benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-2 7B","benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-2 13B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Llama-2 13B","benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","effective_bits":"16"}, "6.10 72.97 5.47 68.88 4.88 71.87"),
    ({"method":"GPTQ","effective_bits":"2"}, "1480 36.01 52.2 38.79 23.6 44.34"),
    ({"method":"EFFICIENTQAT","effective_bits":"2"}, "9.80 63.49 7.17 62.93 6.08 68.06"),
    ({"method":"BILLM","effective_bits":"1.1"}, "59.37 37.73 29.00 40.81 21.53 49.12"),
    ({"method":"ARB-LLM","effective_bits":"1.1"}, "27.63 52.75 15.88 52.32 12.13 57.98"),
    ({"method":"ONEBIT","effective_bits":"1.0"}, "13.09 52.23 8.36 54.72 7.41 58.47"),
    ({"method":"LITTLEBIT","effective_bits":"1.0"}, "16.30 47.11 9.08 52.81 8.18 51.49"),
    ({"method":"LITTLEBIT-2 (OURS)","effective_bits":"1.0"}, "11.53 57.33 8.27 55.79 7.37 60.53"),
    ({"method":"STBLLM","effective_bits":"0.55"}, "241.96 36.76 32.93 43.40 27.05 45.62"),
    ({"method":"LITTLEBIT","effective_bits":"0.55"}, "18.47 44.59 10.47 48.49 9.24 51.76"),
    ({"method":"LITTLEBIT-2 (OURS)","effective_bits":"0.55"}, "14.01 51.33 9.65 50.97 8.56 55.64"),
    ({"method":"LITTLEBIT","effective_bits":"0.1"}, "26.11 41.80 15.92 41.33 15.09 40.99"),
    ({"method":"LITTLEBIT-2 (OURS)","effective_bits":"0.1"}, "23.74 41.64 14.70 42.06 13.94 42.18"),
])

table(7, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16 (Ref)","effective_bits":"16.0"}, "4.58 79.48"),
    ({"method":"FP (TINY-RANK)","effective_bits":"0.1"}, "37.53 39.15"),
    ({"method":"LITTLEBIT","effective_bits":"0.1"}, "17.72 45.52"),
    ({"method":"LITTLEBIT-2 (OURS)","effective_bits":"0.1"}, "16.38 47.06"),
],
    model="Gemma-3 27B")

coverage("Tables 1–2 cover perplexity and average accuracy, including tiny-rank and reference baselines. Table 1 memory columns, ablations and appendices are omitted.")
