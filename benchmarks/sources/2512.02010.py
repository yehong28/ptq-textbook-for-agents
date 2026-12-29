# arXiv | 2512.02010

table(
    6, "Table 3",
    [
        {"model": "Llama 3 1B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 70B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 1.7B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 32B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16"}, "11.98 7.54 2.86 21.06 12.22 9.34"),
        ({"method": "MXFP4","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "17.67 9.66 5.53 26.95 14.08 11.92"),
        ({"method": "NVFP4 (M=6)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "14.27 8.43 4.00 23.06 12.68 9.85"),
        ({"method": "NVFP4 (M=4)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "14.75 8.63 4.48 24.43 12.98 10.57"),
    ],

)

table(
    6, "Table 4",
    [
        {"model": "Llama 3 1B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 70B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 1.7B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 32B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 1B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 8B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 70B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 1.7B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 8B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 32B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16"}, "11.98 7.54 2.86 21.06 12.22 9.34 28.54 18.08 12.52 58.76 36.35 26.12"),
        ({"method": "RTN"}, "14.27 8.43 4.00 23.06 12.68 9.85 36.19 20.83 14.16 65.54 37.91 27.54"),
        ({"method": "RTN + 4/6 (MSE)"}, "13.84 8.30 3.83 23.60 12.56 9.84 35.09 20.48 13.95 66.32 37.32 27.67"),
        ({"method": "RTN + 4/6 (L1)"}, "13.94 8.33 3.86 23.45 12.63 9.82 35.32 20.56 13.94 66.41 37.53 27.56"),
        ({"method": "RTN + 4/6 (Abs-Max)"}, "14.06 8.36 4.39 23.32 12.86 9.97 35.43 20.68 14.31 65.39 37.93 28.21"),
    ],

)

table(
    8, "Table 5",
    [
        {"model": "Llama 3 1B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 70B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 1.7B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 8B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 32B","benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 1B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 8B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Llama 3 70B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 1.7B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 8B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
        {"model": "Qwen 3 32B","benchmark": "C4","metric": "Word perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16"}, "11.98 7.54 2.86 21.06 12.22 9.34 28.54 18.08 12.52 58.76 36.35 26.12"),
        ({"method": "RTN"}, "14.27 8.43 4.00 23.06 12.68 9.85 36.19 20.83 14.16 65.54 37.91 27.54"),
        ({"method": "RTN + 4/6"}, "13.84 8.30 3.83 23.60 12.56 9.84 35.09 20.48 13.95 66.32 37.32 27.67"),
        ({"method": "GPTQ"}, "13.73 8.33 - 21.48 12.50 9.67 35.65 20.98 - 63.33 37.14 27.17"),
        ({"method": "GPTQ + 4/6"}, "13.67 8.30 - 22.70 12.65 9.66 35.55 20.89 - 63.81 37.25 27.09"),
        ({"method": "AWQ"}, "14.04 8.33 3.86 22.20 12.68 9.69 35.56 20.69 13.58 62.50 37.51 27.09"),
        ({"method": "AWQ + 4/6"}, "13.67 8.24 3.71 21.67 12.57 9.64 34.55 20.34 13.41 61.78 37.14 26.95"),
        ({"method": "SmoothQuant"}, "14.17 8.38 3.86 21.99 12.64 9.65 35.61 20.80 - 62.33 37.67 -"),
        ({"method": "SmoothQuant + 4/6"}, "14.03 8.32 3.80 21.97 12.62 9.63 35.20 20.61 - 62.19 37.62 -"),
    ],

)

table(
    9, "Table 6",
    [
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","model": "Llama-3.2-1B"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","model": "Llama-3.1-8B"},
        {"benchmark": "Arc-E","metric": "Accuracy","direction": "higher","model": "Llama-3.2-1B"},
        {"benchmark": "Arc-E","metric": "Accuracy","direction": "higher","model": "Llama-3.1-8B"},
        {"benchmark": "Arc-C","metric": "Accuracy","direction": "higher","model": "Llama-3.2-1B"},
        {"benchmark": "Arc-C","metric": "Accuracy","direction": "higher","model": "Llama-3.1-8B"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","model": "Llama-3.2-1B"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","model": "Llama-3.1-8B"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","model": "Llama-3.2-1B"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","model": "Llama-3.1-8B"},
    ],
    [
        ({"method": "BF16"}, "63.7 83.2 61.8 82.5 37.0 55.0 64.3 79.3 56.7 75.0"),
        ({"method": "RTN"}, "58.6 80.2 57.3 77.5 34.3 52.5 60.0 77.7 52.3 72.0"),
        ({"method": "RTN + 4/6"}, "57.7 80.9 56.9 80.2 33.0 52.6 60.0 78.0 51.9 72.2"),
        ({"method": "GPTQ"}, "61.1 80.3 57.3 78.3 33.1 53.9 60.6 77.0 53.0 72.4"),
        ({"method": "GPTQ + 4/6"}, "60.2 81.4 57.5 78.7 33.8 53.0 60.7 77.4 53.1 72.6"),
        ({"method": "AWQ"}, "59.8 81.3 58.0 78.4 34.2 51.7 60.9 77.5 53.2 72.2"),
        ({"method": "AWQ + 4/6"}, "61.0 80.4 58.8 80.2 35.5 53.6 61.2 78.2 54.1 73.1"),
        ({"method": "SmoothQuant"}, "61.1 81.1 57.4 77.6 35.5 52.7 60.7 77.6 53.7 72.3"),
        ({"method": "SmoothQuant + 4/6"}, "61.6 80.4 58.0 78.6 35.6 52.2 61.6 80.4 54.2 72.9"),
    ],

)

table(
    9, "Table 7",
    [
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","model": "Qwen3-1.7B"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","model": "Qwen3-8B"},
        {"benchmark": "Arc-E","metric": "Accuracy","direction": "higher","model": "Qwen3-1.7B"},
        {"benchmark": "Arc-E","metric": "Accuracy","direction": "higher","model": "Qwen3-8B"},
        {"benchmark": "Arc-C","metric": "Accuracy","direction": "higher","model": "Qwen3-1.7B"},
        {"benchmark": "Arc-C","metric": "Accuracy","direction": "higher","model": "Qwen3-8B"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","model": "Qwen3-1.7B"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","model": "Qwen3-8B"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","model": "Qwen3-1.7B"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","model": "Qwen3-8B"},
    ],
    [
        ({"method": "BF16"}, "77.6 86.6 70.2 80.9 43.0 56.7 60.4 74.9 62.8 74.8"),
        ({"method": "RTN"}, "73.1 85.5 59.9 78.6 35.3 54.1 58.0 73.2 56.6 72.3"),
        ({"method": "RTN + 4/6"}, "76.3 85.8 66.3 78.5 38.7 53.7 58.0 73.7 59.8 72.9"),
        ({"method": "GPTQ"}, "74.6 86.4 60.9 79.8 36.3 54.3 57.2 73.2 57.3 73.4"),
        ({"method": "GPTQ + 4/6"}, "73.8 86.5 59.8 80.8 37.3 54.9 57.1 73.2 57.0 73.9"),
        ({"method": "AWQ"}, "72.8 86.5 58.0 78.4 36.3 55.2 57.8 73.6 56.2 73.4"),
        ({"method": "AWQ + 4/6"}, "75.9 86.5 63.8 78.1 39.2 55.8 57.9 73.6 59.2 73.5"),
        ({"method": "SmoothQuant"}, "74.8 86.4 61.2 78.1 37.2 55.2 57.8 73.3 57.8 73.2"),
        ({"method": "SmoothQuant + 4/6"}, "74.5 85.9 61.7 78.4 40.4 54.8 57.9 73.5 58.6 73.2"),
    ],

)

coverage("Extracted Table 3 (p. 6), Table 4 (p. 6), Table 5 (p. 8), Table 6 (p. 9), Table 7 (p. 9). Perplexity is word-level. Table 4 varies scale selection. Tables 5–7 separately retain each PTQ method with and without 4/6. The illustrative blocks and training curves are omitted. Other tables, figures and appendix results remain outside this extraction.")
