# arXiv | 2612.29854

table(
    6, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen3-30B-A3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen3-30B-A3B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen3-30B-A3B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen2-57B-A14B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen2-57B-A14B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen2-57B-A14B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "GPT-OSS-20B"},
    ],
    [
        ({"method": "FP"}, "8.70 12.31 70.21 6.08 8.83 69.70 3.84 6.97 74.77 57.08"),
        ({"method": "RTN","weight_bits": "3","notes": "RTN scientific notation, WikiText-2 and C4 respectively: Qwen3-30B-A3B 7 × 10^4 and 1 × 10^5, Mixtral 4 × 10^4 and 5 × 10^4. These four values are omitted from numeric PPL."}, "- - 30.61 34.36 42.11 45.93 - - 30.78 44.81"),
        ({"method": "LLM-QAT","weight_bits": "3"}, "21.96 27.17 53.03 9.66 13.82 63.86 7.63 10.89 61.02 52.80"),
        ({"method": "MoEQuant","weight_bits": "3"}, "20.24 25.37 49.12 15.69 22.24 51.98 8.30 11.81 58.91 51.88"),
        ({"method": "MoEQuant + FEED","weight_bits": "3"}, "20.21 25.08 52.94 10.24 14.82 61.84 10.08 13.35 68.07 52.81"),
        ({"method": "GPTQ","weight_bits": "3"}, "20.70 30.79 47.94 7.55 13.06 65.05 6.28 10.69 62.60 52.51"),
        ({"method": "GPTQ + FEED","weight_bits": "3"}, "17.72 27.04 53.98 7.58 12.29 66.01 4.95 8.63 68.93 53.17"),
    ],
    notes="Zero-shot ARC-challenge/easy, BoolQ, HellaSwag, Lambada, OpenbookQA, PIQA and WinoGrande. No GPT-OSS perplexity.",
)

table(
    7, "Table 4",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen3-30B-A3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen3-30B-A3B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen3-30B-A3B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen2-57B-A14B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen2-57B-A14B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen2-57B-A14B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Mixtral-8×7B-v0.1"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "GPT-OSS-20B"},
    ],
    [
        ({"method": "FP"}, "8.70 12.31 70.21 6.08 8.83 69.70 3.84 6.97 74.77 57.08"),
        ({"method": "RTN","weight_bits": "4"}, "10.44 14.22 64.47 7.94 11.37 65.79 5.00 8.15 70.62 52.97"),
        ({"method": "LLM-QAT","weight_bits": "4"}, "10.07 13.87 66.04 6.82 9.99 68.08 4.88 8.10 70.04 55.85"),
        ({"method": "MoEQuant","weight_bits": "4"}, "10.05 13.68 66.57 7.85 11.28 66.35 5.26 8.66 68.99 55.05"),
        ({"method": "MoEQuant + FEED","weight_bits": "4"}, "9.99 13.60 66.83 7.77 11.24 66.41 5.30 8.75 69.07 54.85"),
        ({"method": "GPTQ","weight_bits": "4"}, "9.26 13.17 67.59 6.51 9.83 69.81 4.63 7.86 70.84 55.41"),
        ({"method": "GPTQ + FEED","weight_bits": "4"}, "9.27 13.13 68.01 6.45 9.73 69.33 4.17 7.31 73.50 55.73"),
    ],
    notes="Zero-shot ARC-challenge/easy, BoolQ, HellaSwag, Lambada, OpenbookQA, PIQA and WinoGrande. No GPT-OSS perplexity.",
)

table(
    6, "Table 3",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Qwen3-30B-A3B","shots": "5","unit": "%"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "Qwen3-30B-A3B","shots": "5","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Qwen2-57B-A14B","shots": "5","unit": "%"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "Qwen2-57B-A14B","shots": "5","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Mixtral-8×7B-v0.1","shots": "5","unit": "%"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "Mixtral-8×7B-v0.1","shots": "5","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "GPT-OSS-20B","shots": "5","unit": "%"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "GPT-OSS-20B","shots": "5","unit": "%"},
    ],
    [
        ({"method": "FP"}, "77.92 27.98 73.86 26.08 68.06 30.40 56.36 23.73"),
        ({"method": "RTN","weight_bits": "3"}, "25.13 0.08 31.48 1.82 25.99 1.74 34.32 3.34"),
        ({"method": "LLM-QAT","weight_bits": "3"}, "43.24 2.64 63.29 21.68 49.39 2.12 48.09 16.60"),
        ({"method": "GPTQ","weight_bits": "3"}, "44.08 1.14 61.02 16.00 47.02 3.49 42.26 9.63"),
        ({"method": "MoEQuant","weight_bits": "3"}, "41.28 10.84 39.77 1.67 49.38 3.49 48.19 17.82"),
        ({"method": "GPTQ + FEED","weight_bits": "3"}, "46.73 3.94 64.01 22.29 56.20 13.04 48.79 10.16"),
    ],

)

table(
    7, "Table 5",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen3-30B-A3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen3-30B-A3B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen3-30B-A3B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test","model": "Qwen2-57B-A14B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation","model": "Qwen2-57B-A14B"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness","model": "Qwen2-57B-A14B"},
    ],
    [
        ({"method": "GPTQ","protocol": "Threshold 0 (GPTQ)"}, "20.70 30.79 47.94 7.55 13.06 65.05"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 16"}, "17.32 27.69 52.63 7.52 12.31 65.99"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 32"}, "23.27 35.57 50.19 7.50 12.33 65.24"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 64"}, "17.72 27.04 53.98 7.48 12.41 65.21"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 128"}, "17.91 28.04 53.45 7.43 12.26 65.53"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 256"}, "18.92 30.85 51.15 7.42 12.18 66.01"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 512"}, "16.42 25.32 53.56 7.38 12.08 65.68"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 1024"}, "18.15 28.10 51.58 7.58 12.29 66.01"),
        ({"method": "GPTQ + FEED","protocol": "Threshold 2048"}, "18.14 26.45 53.07 7.56 12.29 65.75"),
        ({"method": "GPTQ + FEED","protocol": "Threshold ∞"}, "19.42 28.90 51.29 7.47 12.25 65.94"),
    ],

)

table(
    7, "Table 6",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","split": "test"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation"},
        {"benchmark": "Eight-task average","metric": "Accuracy","direction": "higher","shots": "0","unit": "%","evaluator": "LM Evaluation Harness"},
    ],
    [
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-30B-A3B"}, "27.02 30.72 50.17"),
        ({"method": "FEED","weight_bits": "3","model": "Qwen3-30B-A3B"}, "21.24 26.05 52.23"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen2-57B-A14B"}, "8.58 11.96 66.24"),
        ({"method": "FEED","weight_bits": "3","model": "Qwen2-57B-A14B"}, "8.42 11.37 66.47"),
        ({"method": "GPTQ","weight_bits": "3","model": "Mixtral-8×7B-v0.1"}, "7.78 10.30 62.46"),
        ({"method": "FEED","weight_bits": "3","model": "Mixtral-8×7B-v0.1"}, "5.57 8.34 68.68"),
        ({"method": "GPTQ","weight_bits": "3","model": "GPT-OSS-20B"}, "- - 52.97"),
        ({"method": "FEED","weight_bits": "3","model": "GPT-OSS-20B"}, "- - 54.20"),
    ],
    calibration="C4",
)

coverage("Extracted Table 2 (p. 6), Table 4 (p. 7), Table 3 (p. 6), Table 5 (p. 7), Table 6 (p. 7). All main perplexity and task panels, including threshold controls. Four RTN scientific-notation values remain in notes. Routing validity is excluded. Other tables, figures and appendix results remain outside this extraction.")
