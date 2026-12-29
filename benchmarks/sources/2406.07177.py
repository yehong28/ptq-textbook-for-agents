# 2406.07177  TernaryLLM: Ternarized Large Language Model

table(7, "Table 1", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Wino","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"LLaMA-3","weight_bits":"16","format":"Per-channel"}, "6.1 9.2 10.6 79.9 80.1 50.4 60.2 72.8 68.6"),
    ({"method":"RTN","weight_bits":"2","group_size":"128"}, "1.9E3 2.5E4 1.8E4 53.1 24.8 22.1 26.9 53.1 36.0"),
    ({"method":"RTN","weight_bits":"2","format":"Per-channel"}, "2.7E6 7.4E6 3.1E6 53.1 24.7 21.9 25.6 51.1 35.3"),
    ({"method":"GPTQ","weight_bits":"2","group_size":"128"}, "2.1E2 4.1E4 9.1E2 53.9 28.8 19.9 27.7 50.5 36.2"),
    ({"method":"GPTQ","weight_bits":"2","format":"Per-channel"}, "5.7E4 1.0E5 2.7E5 52.8 25.0 20.5 26.6 49.6 34.9"),
    ({"method":"AWQ","weight_bits":"2","format":"Per-channel"}, "8.2E5 8.1E5 9.0E5 55.2 25.2 21.3 25.4 50.4 35.5"),
    ({"method":"QuIP","weight_bits":"2","format":"Per-channel"}, "85.1 1.3E2 1.8E2 52.9 29.0 21.3 29.2 51.7 36.8"),
    ({"method":"DB-LLM","weight_bits":"2","group_size":"128"}, "13.6 19.2 23.8 68.9 59.1 28.2 42.1 60.4 51.8"),
    ({"method":"PB-LLM","weight_bits":"2","group_size":"128"}, "24.7 79.2 65.6 57.0 37.8 17.2 29.8 52.5 38.8"),
    ({"method":"PB-LLM","weight_bits":"1.7","group_size":"128"}, "41.8 2.6E2 1.2E2 52.5 31.7 17.5 27.7 50.4 36.0"),
    ({"method":"Our","weight_bits":"1.58","format":"Per-channel"}, "11.2 13.4 16.3 73.7 61.2 36.4 63.9 65.0 60.0"),
],
    model="LLaMA-3-8B")

table(7, "Table 2", [
    {"model":"OPT-125M","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-125M","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-1.3B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-2.7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-2.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"model":"OPT-6.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP","weight_bits":"16","format":"Per-channel"}, "27.65 24.60 14.63 14.72 12.47 13.16 10.86 11.74"),
    ({"method":"RTN","weight_bits":"2","group_size":"64","notes":"RTN row 1. Both rows print group size 64."}, "7.0e3 3.9e3 1.0e4 7.3e3 19.3e4 1.2e5 7.6e3 6.3e3"),
    ({"method":"RTN","weight_bits":"2","group_size":"64","notes":"RTN row 2. Both rows print group size 64."}, "7.0e3 5.0e3 1.0e4 7.7e3 19.3e4 3.8e4 7.6e3 5.2e3"),
    ({"method":"GPTQ","weight_bits":"2","group_size":"64"}, "204.40 133.51 49.58 31.31 29.37 23.23 16.81 16.24"),
    ({"method":"GPTQ","weight_bits":"2","group_size":"128"}, "597.66 597.66 115.16 60.88 61.59 33.83 20.18 18.55"),
    ({"method":"AWQ","weight_bits":"2","group_size":"64"}, "124.18 90.19 29.78 27.34 20.64 20.01 14.63 15.20"),
    ({"method":"AWQ","weight_bits":"2","group_size":"128"}, "251.84 168.35 47.97 38.38 28.50 26.41 16.20 16.48"),
    ({"method":"OmniQuant","weight_bits":"2","group_size":"128"}, "75.43 80.10 23.95 27.33 18.13 21.11 14.43 16.67"),
    ({"method":"OmniQuant","weight_bits":"2","format":"Per-channel"}, "5.18e4 4.39e4 48.22 68.10 31.04 43.47 22.77 35.19"),
    ({"method":"Our","weight_bits":"1.58","format":"Per-channel"}, "39.92 32.57 18.51 18.01 17.98 17.49 13.81 14.51"),
])

table(8, "Table 3", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"WikiText2 and C4","metric":"Average perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Wino","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"LLaMA-2-7B","method":"Baseline","weight_bits":"16","format":"Per-channel"}, "5.47 6.97 6.22 76.99 53.58 40.53 72.96 67.25 62.26"),
    ({"model":"LLaMA-2-7B","method":"GPTQ","weight_bits":"2","group_size":"64"}, "8.97 13.25 11.11 68.39 42.13 31.91 54.64 58.64 51.14"),
    ({"model":"LLaMA-2-7B","method":"AWQ","weight_bits":"2","group_size":"64"}, "2.06e5 1.54e5 1.8e5 50.00 26.52 26.79 26.14 49.64 35.82"),
    ({"model":"LLaMA-2-7B","method":"OmniQuant","weight_bits":"2","group_size":"64"}, "9.64 12.73 11.19 68.72 39.77 30.89 53.44 56.12 49.79"),
    ({"model":"LLaMA-2-7B","method":"PB-LLM","weight_bits":"2","group_size":"64"}, "20.37 44.88 32.63 55.22 29.88 22.01 30.49 50.36 37.59"),
    ({"model":"LLaMA-2-7B","method":"DB-LLM","weight_bits":"2","group_size":"64"}, "7.23 9.62 8.43 73.18 45.20 33.53 61.98 61.72 55.12"),
    ({"model":"LLaMA-2-7B","method":"Our","weight_bits":"1.58","format":"Per-channel"}, "7.46 9.16 8.31 72.47 46.46 33.44 63.84 60.93 55.42"),
    ({"model":"LLaMA-2-7B","method":"Our","weight_bits":"1.58","group_size":"64"}, "7.7 9.45 8.57 72.68 48.06 34.89 63.94 61.72 56.25"),
    ({"model":"LLaMA-1-7B","method":"Baseline","weight_bits":"16","format":"Per-channel"}, "5.68 7.08 6.38 77.37 52.53 41.38 72.99 66.85 62.22"),
    ({"model":"LLaMA-1-7B","method":"GPTQ","weight_bits":"2","group_size":"64"}, "22.10 17.71 19.91 59.36 32.11 25.09 35.14 49.01 40.14"),
    ({"model":"LLaMA-1-7B","method":"AWQ","weight_bits":"2","group_size":"64"}, "2.5e5 2.8e5 5.3e5 50.05 25.76 29.44 25.93 49.96 36.23"),
    ({"model":"LLaMA-1-7B","method":"OmniQuant","weight_bits":"2","group_size":"64"}, "8.91 11.79 10.4 68.66 44.49 29.69 54.32 55.56 50.54"),
    ({"model":"LLaMA-1-7B","method":"PB-LLM","weight_bits":"2","group_size":"64"}, "20.61 47.09 33.85 55.39 34.22 24.23 31.99 52.88 39.74"),
    ({"model":"LLaMA-1-7B","method":"DB-LLM","weight_bits":"2","group_size":"64"}, "7.59 9.74 8.67 72.14 44.70 33.62 60.71 61.01 54.44"),
    ({"model":"LLaMA-1-7B","method":"Our","weight_bits":"1.58","format":"Per-channel"}, "7.82 9.52 8.67 72.74 46.89 34.98 62.40 59.35 55.27"),
    ({"model":"LLaMA-1-7B","method":"Our","weight_bits":"1.58","group_size":"64"}, "7.48 9.38 8.58 73.06 45.49 35.15 63.78 62.58 56.01"),
])

coverage("Tables 1–3 include weight-only results, perplexity averages and zero-shot tasks. Table 2 repeats the RTN group label, so source order is retained. Distillation ablations are excluded.")
