# Q342 | Token-Scaled Logit Distillation for Ternary Weight Generative Language Models

table(
    8, "Table 1",
    [
        {"model": "GPT-2 0.1B"},
        {"model": "GPT-2 0.3B"},
        {"model": "GPT-2 0.8B"},
        {"model": "GPT-2 1.5B"},
        {"model": "OPT 0.1B"},
        {"model": "OPT 1.3B"},
        {"model": "OPT 2.7B"},
        {"model": "OPT 6.7B"},
    ],
    [
        ({"method": "FP16 baseline","weight_bits": "16","activation_bits": "16","protocol": "FP16"}, "20.91 18.21 15.20 14.26 18.17 13.75 11.43 10.21"),
        ({"method": "OPTQ [14]","weight_bits": "4","activation_bits": "16","protocol": "PTQ channel-wise"}, "22.41 19.35 17.26 15.86 19.75 14.30 11.82 11.73"),
        ({"method": "Logit [24]","weight_bits": "4","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "20.98 18.54 16.79 15.42 17.60 13.73 11.82 11.20"),
        ({"method": "Logit+GT","weight_bits": "4","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "21.51 18.58 15.49 14.89 19.63 15.03 12.58 11.78"),
        ({"method": "TSLD","weight_bits": "4","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "19.95 17.53 15.32 14.50 17.45 13.90 11.59 11.00"),
        ({"method": "L2L+Logit [25]","weight_bits": "2","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "23.79 21.21 17.80 15.82 20.47 17.62 14.67 11.75"),
        ({"method": "Logit [24]","weight_bits": "2","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "22.84 19.87 16.46 15.27 18.86 14.80 12.26 11.33"),
        ({"method": "Logit+GT","weight_bits": "2","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "23.80 20.20 17.77 16.52 21.62 16.41 13.20 12.41"),
        ({"method": "TSLD","weight_bits": "2","activation_bits": "16","protocol": "QAT-KD tensor-wise"}, "21.74 18.57 16.14 15.02 18.58 14.60 11.97 11.17"),
    ],
    metric="Perplexity",
    direction="lower",
    benchmark="PTB",
)

table(
    8, "Table 2",
    [
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Perplexity","direction": "lower"},
        {"benchmark": "OpenbookQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OpenbookQA","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC_easy","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC_easy","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC_challenge","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC_challenge","metric": "Perplexity","direction": "lower"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "OPT-2.7B FP16"}, "76.71 10.91 49.60 26.16 66.12 7.41 37.20 8.96 20.39 2.07"),
        ({"method": "Logit [24]"}, "74.32 11.69 45.40 29.41 58.92 9.05 31.91 12.38 20.02 2.03"),
        ({"method": "GT+Logit"}, "74.97 12.10 46.20 31.08 58.84 8.66 32.16 12.04 19.56 2.12"),
        ({"method": "TSLD"}, "75.62 11.35 46.81 28.93 59.39 8.12 33.45 11.05 20.24 2.03"),
    ],
    model="OPT-2.7B",
    protocol="Table 2 top, tensor-wise comparison",
)

table(
    8, "Table 2",
    [
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower","model": "GPT-Neo-1.3B"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "OPT-6.7B"},
        {"benchmark": "GSM8K","metric": "Perplexity","direction": "lower","model": "OPT-6.7B"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower","model": "LLaMA-7B"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "LLaMA-7B"},
        {"benchmark": "GSM8K","metric": "Perplexity","direction": "lower","model": "LLaMA-7B"},
    ],
    [
        ({"method": "FP16"}, "17.62 22.52 1.89 8.76 30.25 1.47"),
        ({"method": "Logit [24]"}, "21.01 21.08 1.93 12.22 25.47 1.52"),
        ({"method": "TSLD"}, "19.27 24.49 2.14 11.60 26.23 1.52"),
    ],
    protocol="Table 2 bottom, channel-wise comparison",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Table 2 has no explicit width column. The bottom panel assigns PTB to GPT-Neo and LLaMA, confirmed in the PDF. Other tables, figures and appendix results remain outside this extraction.")
