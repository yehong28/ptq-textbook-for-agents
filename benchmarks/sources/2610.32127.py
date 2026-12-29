# arXiv | 2610.32127

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama3.2-1B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama3.2-1B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama3.2-3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama3.2-3B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama3-8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama2-13B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama2-13B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama2-70B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama2-70B"},
    ],
    [
        ({"method": "BF16"}, "9.75 12.77 7.82 10.47 6.14 8.93 4.89 6.47 3.32 5.52"),
        ({"method": "GPTQ","weight_bits": "4","activation_bits": "16","format": "Scalar","group_size": "128"}, "10.63 13.86 8.22 11.08 6.54 9.41 4.99 6.57 3.43 5.58"),
        ({"method": "GPTQ + CD","weight_bits": "4","activation_bits": "16","format": "Scalar","group_size": "128"}, "10.57 13.83 8.24 11.10 6.55 9.42 4.98 6.57 3.43 5.58"),
        ({"method": "QuantEase","weight_bits": "4","activation_bits": "16","format": "Scalar","group_size": "128"}, "10.47 13.80 8.18 11.03 6.50 9.37 4.98 6.57 3.42 5.58"),
        ({"method": "OJBKQ","weight_bits": "4","activation_bits": "16","format": "Scalar","group_size": "128"}, "10.43 13.68 8.15 10.99 6.48 9.35 4.97 6.56 3.42 5.58"),
        ({"method": "MPQ","weight_bits": "4","activation_bits": "16","format": "Scalar","group_size": "128"}, "10.38 13.63 8.12 10.94 6.46 9.33 4.96 6.55 3.41 5.57"),
        ({"method": "GPTQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"}, "15.45 19.25 10.56 13.76 8.29 11.61 5.46 7.09 3.93 5.89"),
        ({"method": "GPTQ + CD","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"}, "15.58 18.94 10.51 13.82 8.43 11.63 5.46 7.09 3.92 5.90"),
        ({"method": "QuantEase","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"}, "14.86 18.51 10.05 13.36 8.10 11.24 5.39 6.95 3.88 5.88"),
        ({"method": "OJBKQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"}, "14.26 18.00 9.93 13.22 7.95 11.08 5.40 6.98 3.87 5.86"),
        ({"method": "MPQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"}, "13.65 17.42 9.65 12.87 7.81 10.88 5.30 6.89 3.78 5.80"),
        ({"method": "LDLQ","weight_bits": "2","activation_bits": "16","format": "E8P12"}, "42.80 43.47 18.54 21.15 15.01 18.17 6.63 8.17 4.58 6.36"),
        ({"method": "LDLQ + CD","weight_bits": "2","activation_bits": "16","format": "E8P12"}, "41.79 42.69 18.00 20.66 12.76 15.96 6.61 8.13 4.59 6.36"),
        ({"method": "QuantEase","weight_bits": "2","activation_bits": "16","format": "E8P12"}, "47.31 46.24 18.84 21.17 14.78 17.77 6.67 8.19 4.70 6.46"),
        ({"method": "OJBKQ","weight_bits": "2","activation_bits": "16","format": "E8P12"}, "39.28 39.72 17.55 19.94 13.84 16.57 6.55 8.11 4.58 6.36"),
        ({"method": "MPQ","weight_bits": "2","activation_bits": "16","format": "E8P12"}, "31.67 31.48 15.38 18.10 11.63 14.77 6.27 7.76 4.49 6.30"),
    ],
    calibration="128 C4 training sequences of length 2048",
)

table(
    9, "Table 2",
    [
        {"method": "BF16"},
        {"method": "GPTQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"},
        {"method": "GPTQ+CD","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"},
        {"method": "QuantEase","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"},
        {"method": "OJBKQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"},
        {"method": "MPQ","weight_bits": "3","activation_bits": "16","format": "Scalar","group_size": "128"},
        {"method": "LDLQ","weight_bits": "2","activation_bits": "16","format": "E8P12"},
        {"method": "LDLQ+CD","weight_bits": "2","activation_bits": "16","format": "E8P12"},
        {"method": "QuantEase","weight_bits": "2","activation_bits": "16","format": "E8P12"},
        {"method": "OJBKQ","weight_bits": "2","activation_bits": "16","format": "E8P12"},
        {"method": "MPQ","weight_bits": "2","activation_bits": "16","format": "E8P12"},
    ],
    [
        ({"model": "Mistral-7B"}, "74.3 71.2 71.2 72.1 71.9 71.9 66.8 67.5 66.1 67.5 67.9"),
        ({"model": "Qwen3-8B"}, "73.5 69.3 70.1 70.4 71.0 71.8 68.1 67.2 63.5 66.5 68.4"),
        ({"model": "Llama3-8B"}, "73.0 67.9 67.7 68.1 68.5 68.6 57.4 59.3 55.3 59.2 59.7"),
        ({"model": "Llama2-13B"}, "71.6 69.1 69.4 69.9 70.0 70.1 65.5 65.5 65.8 66.0 66.9"),
        ({"model": "Llama2-70B"}, "76.7 75.3 74.9 75.0 75.2 75.3 73.7 73.5 74.2 74.2 74.6"),
    ],
    benchmark="ARC-Challenge, ARC-Easy, HellaSwag, PIQA and Winogrande",
    metric="Average zero-shot accuracy",
    direction="higher",
    shots="0",
    unit="%",
    evaluator="lm-eval harness",
    calibration="128 C4 training sequences of length 2048",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 9). Main perplexity and accuracy panels. Timing and per-task appendix results are omitted. Other tables, figures and appendix results remain outside this extraction.")
