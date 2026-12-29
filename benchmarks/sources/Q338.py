# Q338 | Memory-Efficient Fine-Tuning of Compressed Large Language Models via sub-4-bit Integer Quantization

table(
    6, "Table 2",
    [
        {"model": "GPT-Neo 2.7B"},
        {"model": "GPT-J 6B"},
        {"model": "LLaMA 7B"},
        {"model": "LLaMA 13B"},
    ],
    [
        ({"method": "QAT","weight_bits": "4","benchmark": "Wikitext2"}, "11.07 8.81 5.76 5.26"),
        ({"method": "LoRA + OPTQ","weight_bits": "4","benchmark": "Wikitext2"}, "12.09 8.91 7.13 5.31"),
        ({"method": "PEQA (Ours)","weight_bits": "4","benchmark": "Wikitext2"}, "11.38 8.84 5.84 5.30"),
        ({"method": "QAT","weight_bits": "3","benchmark": "Wikitext2"}, "12.37 9.60 6.14 5.59"),
        ({"method": "LoRA + OPTQ","weight_bits": "3","benchmark": "Wikitext2"}, "21.93 11.22 19.47 7.33"),
        ({"method": "PEQA (Ours)","weight_bits": "3","benchmark": "Wikitext2"}, "12.54 9.36 6.19 5.54"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Per-channel without grouping for quantized rows. LoRA QV4.",
)

table(
    7, "Table 3",
    [
        {"model": "GPT-Neo 2.7B"},
        {"model": "GPT-J 6B"},
        {"model": "LLaMA 7B"},
        {"model": "LLaMA 13B"},
        {"model": "LLaMA 30B"},
        {"model": "LLaMA 65B"},
    ],
    [
        ({"method": "LoRA","weight_bits": "16","benchmark": "Wikitext2"}, "10.63 8.50 5.53 5.06 4.06 3.82"),
        ({"method": "LoRA+OPTQ","weight_bits": "4","benchmark": "Wikitext2"}, "12.09 8.91 7.13 5.31 4.39 4.10"),
        ({"method": "PEQA (Ours)","weight_bits": "4","benchmark": "Wikitext2"}, "11.38 8.84 5.84 5.30 4.36 4.02"),
        ({"method": "LoRA+OPTQ","weight_bits": "3","benchmark": "Wikitext2"}, "21.93 11.22 19.47 7.33 5.94 5.32"),
        ({"method": "PEQA (Ours)","weight_bits": "3","benchmark": "Wikitext2"}, "12.54 9.36 6.19 5.54 4.58 4.27"),
        ({"method": "LoRA","weight_bits": "16","benchmark": "PTB"}, "15.92 12.92 9.14 8.52 7.21 7.11"),
        ({"method": "LoRA+OPTQ","weight_bits": "4","benchmark": "PTB"}, "18.83 13.46 11.22 8.83 7.55 7.46"),
        ({"method": "PEQA (Ours)","weight_bits": "4","benchmark": "PTB"}, "16.55 13.30 9.69 8.64 7.68 7.36"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Per-channel without grouping for quantized rows. LoRA QV4.",
)

table(
    8, "Table 5",
    [
        {"protocol": "Channel-Wise"},
        {"group_size": "256"},
        {"group_size": "128"},
        {"group_size": "64"},
    ],
    [
        ({"weight_bits": "4","model": "LLaMA 7B"}, "5.84 5.69 5.66 5.64"),
        ({"weight_bits": "3","model": "LLaMA 7B"}, "6.19 5.96 5.91 5.89"),
        ({"weight_bits": "4","model": "LLaMA 13B"}, "5.30 5.18 5.16 5.16"),
        ({"weight_bits": "3","model": "LLaMA 13B"}, "5.54 5.40 5.37 5.34"),
    ],
    metric="Perplexity",
    direction="lower",
    method="PEQA",
    benchmark="Wikitext2",
)

table(
    9, "Table 6",
    [
        {"benchmark": "PIQA"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "OBQA"},
        {"benchmark": "Average"},
    ],
    [
        ({"method": "LLaMA","model": "LLaMA 7B","shots": "0"}, "77.3 73.0 41.4 52.5 42.4 57.3"),
        ({"method": "LLaMA","model": "LLaMA 13B","shots": "0"}, "79.1 76.2 44.5 59.9 42.2 60.4"),
        ({"method": "LLaMA","model": "LLaMA 30B","shots": "0"}, "80.1 79.2 45.5 58.9 42.0 61.1"),
        ({"method": "+ LoRA","model": "LLaMA 7B","shots": "0","training": "Alpaca"}, "78.6 73.3 43.7 55.8 43.0 58.9"),
        ({"method": "+ LoRA","model": "LLaMA 13B","shots": "0","training": "Alpaca"}, "79.6 76.7 46.3 62.0 43.2 61.5"),
        ({"method": "+ LoRA","model": "LLaMA 30B","shots": "0","training": "Alpaca"}, "81.8 80.3 48.2 61.6 42.8 62.9"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 7B","shots": "0","training": "Alpaca"}, "77.9 71.4 42.4 57.2 42.0 58.2"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 13B","shots": "0","training": "Alpaca"}, "78.9 74.0 46.4 62.5 42.8 60.9"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 30B","shots": "0","training": "Alpaca"}, "80.3 78.4 49.8 63.3 42.8 62.9"),
        ({"method": "LLaMA","model": "LLaMA 7B","shots": "5"}, "79.4 75.3 45.6 65.8 44.0 62.0"),
        ({"method": "LLaMA","model": "LLaMA 13B","shots": "5"}, "80.0 78.4 50.4 70.8 47.2 65.4"),
        ({"method": "LLaMA","model": "LLaMA 30B","shots": "5"}, "82.5 82.2 56.2 74.9 47.0 68.6"),
        ({"method": "+ LoRA","model": "LLaMA 7B","shots": "5","training": "Alpaca"}, "79.9 75.2 46.4 66.5 47.2 63.0"),
        ({"method": "+ LoRA","model": "LLaMA 13B","shots": "5","training": "Alpaca"}, "81.1 78.8 53.5 72.4 47.0 66.6"),
        ({"method": "+ LoRA","model": "LLaMA 30B","shots": "5","training": "Alpaca"}, "84.1 83.3 59.5 79.2 50.6 71.4"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 7B","shots": "5","training": "Alpaca"}, "78.9 73.2 45.1 65.4 44.0 61.3"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 13B","shots": "5","training": "Alpaca"}, "80.7 76.0 50.9 71.6 48.0 65.5"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 30B","shots": "5","training": "Alpaca"}, "82.7 80.2 56.8 75.5 47.6 68.6"),
    ],
    metric="Accuracy",
    direction="higher",
    protocol="Common-sense reasoning and in-context learning",
)

table(
    10, "Table 7",
    [
        {"split": "Humanities"},
        {"split": "STEM"},
        {"split": "Social Sciences"},
        {"split": "Other"},
        {"split": "Average"},
    ],
    [
        ({"method": "Baseline","model": "LLaMA 7B"}, "32.6 29.6 38.0 37.9 34.4"),
        ({"method": "Baseline","model": "LLaMA 13B"}, "42.8 36.1 53.3 53.2 46.1"),
        ({"method": "Baseline","model": "LLaMA 30B"}, "54.6 46.5 66.1 63.4 57.4"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA 7B","group_size": "without group size"}, "28.4 25.6 26.9 31.8 28.3"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA 13B","group_size": "without group size"}, "30.5 27.2 35.5 38.8 32.8"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA 30B","group_size": "without group size"}, "39.6 34.0 46.1 49.7 42.1"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 7B","training": "Alpaca"}, "35.7 30.9 38.2 40.0 35.8"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 13B","training": "Alpaca"}, "42.8 37.7 53.6 49.0 45.0"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA 30B","training": "Alpaca"}, "51.1 44.1 62.4 60.7 54.3"),
        ({"method": "Baseline","model": "LLaMA2 7B"}, "43.3 37.0 51.8 52.4 45.9"),
        ({"method": "Baseline","model": "LLaMA2 13B"}, "54.4 44.2 63.4 60.8 55.7"),
        ({"method": "Baseline","model": "LLaMA2 70B"}, "65.2 57.9 80.3 74.7 69.1"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA2 7B","group_size": "256"}, "39.5 35.5 49.3 49.9 43.2"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA2 13B","group_size": "256"}, "50.2 42.6 61.3 59.7 53.2"),
        ({"method": "+ RTN","weight_bits": "4","model": "LLaMA2 70B","group_size": "256"}, "63.7 55.9 78.4 71.6 67.0"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA2 7B","training": "Alpaca"}, "52.0 38.4 54.1 52.0 48.1"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA2 13B","training": "Alpaca"}, "60.5 45.0 63.3 57.0 55.3"),
        ({"method": "+ PEQA","weight_bits": "4","model": "LLaMA2 70B","training": "Alpaca"}, "73.9 55.3 77.8 68.2 67.5"),
    ],
    metric="Accuracy",
    direction="higher",
    benchmark="MMLU",
    shots="5",
)

coverage("Extracted Table 2 (p. 6), Table 3 (p. 7), Table 5 (p. 8), Table 6 (p. 9), Table 7 (p. 10). Table 6 averages retain the reported score without the parenthesized change. Storage sizes and parameter counts are omitted. Other tables, figures and appendix results remain outside this extraction.")
