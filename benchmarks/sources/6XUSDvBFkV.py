# 6XUSDvBFkV  Published as a conference paper at ICLR 2025

table(8, "Table 3", [
    {"model":"OPT 1.3B"},
    {"model":"OPT 2.7B"},
    {"model":"OPT 6.7B"},
    {"model":"OPT 30B"},
    {"model":"Mistral 7B"},
], [
    ({"method":"BiLLM","effective_bits":"0.80","protocol":"(6:8)"}, "51.62 23.03 15.82 15.82 72.29"),
    ({"method":"BiLLM","effective_bits":"0.70","protocol":"(5:8)"}, "69.15 30.62 20.58 20.58 82.84"),
    ({"method":"BiLLM","effective_bits":"0.55","protocol":"(4:8)"}, "106.99 55.28 79.68 79.68 189.73"),
    ({"method":"STBLLM","effective_bits":"0.80","protocol":"(6:8)"}, "29.84 17.02 12.79 12.80 27.31"),
    ({"method":"STBLLM","effective_bits":"0.70","protocol":"(5:8)"}, "33.01 20.82 14.38 14.38 25.64"),
    ({"method":"STBLLM","effective_bits":"0.55","protocol":"(4:8)"}, "45.11 30.34 18.80 18.80 70.14"),
],
    benchmark="Wikitext2",
    metric="Perplexity",
    direction="lower")

table(8, "Table 4", [
    {"benchmark":"Winogrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Hellaswag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Boolq","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"RTE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Seven zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FullPrecision","model":"LLaMA-1-13B"}, "72.77 33.20 59.94 77.89 77.40 46.50 70.40 62.59"),
    ({"method":"BiLLM(6:8)","model":"LLaMA-1-13B"}, "58.80 30.60 46.25 62.96 49.96 23.97 53.42 46.57"),
    ({"method":"BiLLM(4:8)","model":"LLaMA-1-13B"}, "52.09 28.00 30.82 61.25 32.66 21.25 53.07 39.88"),
    ({"method":"STBLLM(6:8)","model":"LLaMA-1-13B"}, "65.98 36.20 63.67 65.38 68.86 34.04 56.68 55.83"),
    ({"method":"STBLLM(4:8)","model":"LLaMA-1-13B"}, "63.06 34.80 52.65 62.48 56.90 28.33 52.71 50.13"),
    ({"method":"FullPrecision","model":"LLaMA-2-13B"}, "72.22 35.20 60.06 80.52 79.42 48.46 65.34 63.03"),
    ({"method":"BiLLM(6:8)","model":"LLaMA-2-13B"}, "56.43 30.60 35.53 62.48 41.29 24.74 53.43 43.50"),
    ({"method":"BiLLM(4:8)","model":"LLaMA-2-13B"}, "50.59 24.00 28.96 62.08 30.51 22.35 53.07 38.79"),
    ({"method":"STBLLM(6:8)","model":"LLaMA-2-13B"}, "63.93 37.00 57.76 71.53 60.56 31.99 54.15 53.85"),
    ({"method":"STBLLM(4:8)","model":"LLaMA-2-13B"}, "55.88 29.40 44.03 64.31 48.86 26.54 52.71 45.96"),
    ({"method":"FullPrecision","model":"LLaMA-1-30B"}, "75.69 36.00 63.35 82.69 80.30 52.82 66.79 65.38"),
    ({"method":"BiLLM(6:8)","model":"LLaMA-1-30B"}, "66.54 36.40 58.18 66.15 62.37 31.91 46.93 50.32"),
    ({"method":"BiLLM(4:8)","model":"LLaMA-1-30B"}, "54.93 29.40 38.85 62.17 43.6 24.74 52.35 43.72"),
    ({"method":"STBLLM(6:8)","model":"LLaMA-1-30B"}, "71.59 41.00 69.85 77.37 71.55 41.3 48.01 60.10"),
    ({"method":"STBLLM(4:8)","model":"LLaMA-1-30B"}, "64.01 34.60 56.46 63.06 60.86 31.48 51.99 51.78"),
],
    shots="0")

coverage("Tables 3 and 4 include the OPT and Mistral perplexities and the seven-task LLaMA results. The interleaved LLaMA perplexity panel, structural budget table and ablations are omitted.")
