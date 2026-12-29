# ICLR | P5OKoZdwlB

table(
    7, "Table 1",
    [
        {"benchmark": "ARC C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Winogrande","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "FP16","model": "Llama3.1-8B","effective_bits": "16.00"}, "53.58 81.99 75.47 80.09 74.03 73.03 65.24 6.24"),
        ({"method": "QuaRot","effective_bits": "4.12","model": "Llama3.1-8B"}, "46.42 76.24 68.48 77.91 70.96 68.00 55.23 6.98"),
        ({"method": "QUIK","effective_bits": "5.95","model": "Llama3.1-8B"}, "44.62 77.09 73.28 77.09 69.19 68.05 56.65 7.29"),
        ({"method": "Atom","effective_bits": "4.25","model": "Llama3.1-8B"}, "50.17 76.15 69.45 78.02 70.01 68.76 58.05 6.79"),
        ({"method": "FlatQuant","effective_bits": "4.19","model": "Llama3.1-8B"}, "51.54 78.87 73.32 79.16 71.98 70.97 61.33 6.95"),
        ({"method": "AMXFP4","effective_bits": "5.00","model": "Llama3.1-8B"}, "43.77 74.80 71.12 75.19 66.85 66.34 53.79 7.49"),
        ({"method": "INT6","effective_bits": "6.00","model": "Llama3.1-8B"}, "48.38 77.37 69.86 78.29 70.01 68.78 58.67 7.53"),
        ({"method": "MicroMix","effective_bits": "5.51","model": "Llama3.1-8B"}, "50.26 81.13 74.13 80.14 72.14 71.56 62.65 6.72"),
        ({"method": "FP16","model": "Qwen2.5-32B","effective_bits": "16.00"}, "55.89 87.46 76.21 82.26 75.93 75.55 83.32 5.02"),
        ({"method": "QuaRot","effective_bits": "4.12","model": "Qwen2.5-32B"}, "53.08 84.77 74.89 80.96 73.14 73.36 79.39 5.86"),
        ({"method": "QUIK","effective_bits": "6.21","model": "Qwen2.5-32B"}, "52.90 85.87 74.21 80.36 71.82 73.03 78.89 5.92"),
        ({"method": "Atom","effective_bits": "4.21","model": "Qwen2.5-32B"}, "54.78 86.54 75.92 81.45 73.48 74.43 79.54 5.89"),
        ({"method": "FlatQuant","effective_bits": "4.71","model": "Qwen2.5-32B"}, "56.23 86.30 75.41 81.50 74.19 74.72 81.52 5.74"),
        ({"method": "AMXFP4","effective_bits": "5.00","model": "Qwen2.5-32B"}, "51.54 87.09 75.24 80.85 73.51 73.64 79.96 5.85"),
        ({"method": "INT6","effective_bits": "6.00","model": "Qwen2.5-32B"}, "55.29 85.38 69.45 78.84 71.82 72.15 79.33 5.82"),
        ({"method": "MicroMix","effective_bits": "5.22","model": "Qwen2.5-32B"}, "56.66 87.13 77.37 80.65 74.19 75.20 81.79 5.56"),
    ],
    evaluator="lm-eval",
)

table(
    7, "Table 2",
    [
        {"benchmark": "Arc C"},
        {"benchmark": "BoolQ"},
        {"benchmark": "Lambada"},
        {"benchmark": "PIQA"},
        {"benchmark": "Winogrande"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP16"}, "65.70 88.50 77.37 84.49 76.87 78.58"),
        ({"method": "MicroMix"}, "64.25 88.07 78.52 84.00 76.16 78.20"),
    ],
    metric="Accuracy",
    direction="higher",
    model="Mixtral-8x7B-v0.1-Instruct",
)

table(
    8, "Table 3",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "MATH"},
        {"benchmark": "MMLU-STEM"},
        {"benchmark": "CMATH"},
        {"benchmark": "Average"},
    ],
    [
        ({"method": "FP16"}, "95.8 83.7 77.8 91.5 87.2"),
        ({"method": "FP8"}, "95.5 83.4 68.7 91.7 84.8"),
        ({"method": "MicroMix"}, "95.1 82.4 66.5 91.5 83.8"),
    ],
    metric="Accuracy",
    direction="higher",
    model="Qwen2.5-Math-7B-Instruct",
)

table(
    8, "Table 4",
    [
        {"benchmark": "Human-Eval"},
        {"benchmark": "Human-Eval+"},
        {"benchmark": "MBPP"},
        {"benchmark": "MBPP+"},
    ],
    [
        ({"method": "FP16","model": "Qwen2.5-Coder-14B-Instruct"}, "87.8 84.1 81.0 69.2"),
        ({"model": "Qwen2.5-Coder-14B-Instruct","method": "INT8"}, "86.6 82.9 86.0 73.0"),
        ({"model": "Qwen2.5-Coder-14B-Instruct","method": "MicroMix"}, "87.4 82.9 85.4 70.1"),
        ({"method": "FP16","model": "Qwen2.5-Coder-32B-Instruct"}, "88.4 84.1 84.5 70.9"),
        ({"model": "Qwen2.5-Coder-32B-Instruct","method": "INT8"}, "89.0 85.4 86.2 73.5"),
        ({"model": "Qwen2.5-Coder-32B-Instruct","method": "MicroMix"}, "89.0 85.4 86.8 74.1"),
    ],
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 3 (p. 8), Table 4 (p. 8). Table 1 reports average bits per token element. Table 2 execution times and subsequent ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
