# arXiv | 2507.11017

table(
    4, "Table 1",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
    ],
    [
        ({"method": "FP16","weight_bits": "16","model": "Llama2-7B"}, "5.48 6.90 77.8 76.3 42.9 57.2 69.4 77.7 66.9 45.8"),
        ({"method": "RTN","weight_bits": "4","model": "Llama2-7B"}, "5.72 7.20 77.3 75.8 42.8 56.4 68.6 77.2 66.4 44.6"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama2-7B"}, "5.61 7.06 78.0 75.9 42.8 56.5 69.6 78.1 66.8 45.0"),
        ({"method": "GPTAQ","weight_bits": "4","model": "Llama2-7B"}, "5.61 7.05 78.1 75.3 40.9 56.4 69.1 76.6 66.1 44.3"),
        ({"method": "FOEM","weight_bits": "4","model": "Llama2-7B"}, "5.61 7.05 77.8 75.6 43.3 56.5 68.9 77.7 66.6 45.5"),
        ({"method": "RTN","weight_bits": "3","model": "Llama2-7B"}, "6.92 8.66 75.5 72.5 39.2 53.8 67.5 68.0 62.7 36.1"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama2-7B"}, "6.38 7.85 76.0 71.8 39.8 54.2 66.3 73.1 63.5 40.3"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Llama2-7B"}, "6.41 7.93 76.6 73.3 40.4 54.1 66.5 73.3 64.0 35.1"),
        ({"method": "FOEM","weight_bits": "3","model": "Llama2-7B"}, "6.27 7.81 77.0 74.6 41.0 54.2 66.5 73.4 64.5 42.0"),
        ({"method": "FP16","weight_bits": "16","model": "Llama2-13B"}, "4.89 6.41 78.9 79.3 48.1 60.1 72.3 80.6 69.9 55.2"),
        ({"method": "RTN","weight_bits": "4","model": "Llama2-13B"}, "5.03 6.58 78.8 79.7 47.5 59.8 71.0 80.3 69.5 53.6"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama2-13B"}, "5.00 6.50 78.9 78.5 47.7 59.8 72.2 80.0 69.5 54.9"),
        ({"method": "GPTAQ","weight_bits": "4","model": "Llama2-13B"}, "4.99 6.50 78.6 78.7 47.4 59.7 72.1 80.5 69.5 55.2"),
        ({"method": "FOEM","weight_bits": "4","model": "Llama2-13B"}, "4.99 6.50 79.4 78.3 47.8 59.9 72.5 80.1 69.7 55.5"),
        ({"method": "RTN","weight_bits": "3","model": "Llama2-13B"}, "5.61 7.21 77.6 77.2 43.7 56.5 69.4 76.0 66.7 49.0"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama2-13B"}, "5.42 6.94 78.2 76.3 44.4 58.1 70.6 77.7 67.5 51.7"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Llama2-13B"}, "5.42 6.94 78.2 77.2 43.9 57.3 71.0 78.9 67.8 51.5"),
        ({"method": "FOEM","weight_bits": "3","model": "Llama2-13B"}, "5.42 6.93 78.5 77.9 44.6 58.2 70.9 78.5 68.1 51.8"),
    ],

)

table(
    5, "Table 2",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
    ],
    [
        ({"method": "FP16","weight_bits": "16","model": "Llama3-8B"}, "6.13 9.61 79.5 80.1 50.1 60.1 73.3 81.0 70.7 64.9"),
        ({"method": "RTN","weight_bits": "4","model": "Llama3-8B"}, "6.57 10.15 79.0 79.2 47.9 59.3 73.1 80.5 69.8 63.0"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama3-8B"}, "6.54 10.13 78.2 78.1 47.5 59.2 73.8 80.8 69.6 63.2"),
        ({"method": "GPTAQ","weight_bits": "4","model": "Llama3-8B"}, "6.61 10.21 78.2 78.5 48.0 59.3 73.3 81.2 69.8 62.9"),
        ({"method": "FOEM","weight_bits": "4","model": "Llama3-8B"}, "6.54 10.13 78.9 78.8 49.1 59.1 73.6 80.6 70.0 63.2"),
        ({"method": "RTN","weight_bits": "3","model": "Llama3-8B"}, "13.10 20.50 70.3 61.2 30.9 47.4 65.1 68.0 57.2 38.9"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama3-8B"}, "9.86 12.94 76.0 71.8 41.4 55.8 69.9 71.8 64.4 55.4"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Llama3-8B"}, "8.92 12.82 74.9 70.4 38.3 55.8 69.9 70.6 63.3 53.8"),
        ({"method": "FOEM","weight_bits": "3","model": "Llama3-8B"}, "8.32 12.37 76.8 75.2 44.6 56.3 70.9 69.1 65.5 56.1"),
        ({"method": "FP16","weight_bits": "16","model": "Llama3.2-1B"}, "9.75 13.90 74.4 65.5 31.4 47.7 60.3 63.8 57.2 30.9"),
        ({"method": "RTN","weight_bits": "4","model": "Llama3.2-1B"}, "11.92 17.33 72.4 60.6 30.7 45.2 57.9 57.2 54.0 28.1"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama3.2-1B"}, "10.69 15.04 73.9 63.5 30.1 46.6 60.6 60.6 55.9 28.5"),
        ({"method": "GPTAQ","weight_bits": "4","model": "Llama3.2-1B"}, "10.62 15.10 73.7 63.7 31.5 47.0 61.4 61.8 56.5 28.6"),
        ({"method": "FOEM","weight_bits": "4","model": "Llama3.2-1B"}, "10.58 15.02 74.3 62.8 31.1 46.7 57.9 64.3 56.2 29.0"),
        ({"method": "RTN","weight_bits": "3","model": "Llama3.2-1B"}, "56.41 74.73 63.4 43.6 22.5 32.6 50.0 53.5 44.3 25.5"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama3.2-1B"}, "16.23 20.93 67.9 57.0 29.4 42.3 57.8 55.0 51.5 25.6"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Llama3.2-1B"}, "15.40 20.46 69.5 54.9 28.6 42.4 55.2 56.4 51.2 26.1"),
        ({"method": "FOEM","weight_bits": "3","model": "Llama3.2-1B"}, "15.11 20.48 69.0 56.7 26.8 42.1 57.1 57.3 51.5 26.9"),
        ({"method": "FP16","weight_bits": "16","model": "Llama3.2-3B"}, "7.81 11.30 76.4 74.3 42.2 55.3 69.4 72.8 65.1 56.5"),
        ({"method": "RTN","weight_bits": "4","model": "Llama3.2-3B"}, "8.69 12.74 76.4 71.8 42.4 53.6 68.4 72.3 64.2 51.9"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama3.2-3B"}, "9.32 11.99 76.4 73.3 42.4 55.0 68.7 72.4 64.7 54.2"),
        ({"method": "GPTAQ","weight_bits": "4","model": "Llama3.2-3B"}, "8.66 12.02 76.9 73.7 41.8 54.9 68.7 72.5 64.7 53.9"),
        ({"method": "FOEM","weight_bits": "4","model": "Llama3.2-3B"}, "8.67 11.98 76.8 73.6 42.7 54.6 68.4 72.4 64.8 54.4"),
        ({"method": "RTN","weight_bits": "3","model": "Llama3.2-3B"}, "18.43 25.38 69.1 60.2 29.9 43.3 60.9 54.7 53.0 29.8"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama3.2-3B"}, "16.51 14.90 73.6 64.3 34.7 50.6 65.5 61.6 58.4 43.5"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Llama3.2-3B"}, "14.79 15.03 74.3 65.2 34.6 50.9 65.4 61.8 58.7 44.4"),
        ({"method": "FOEM","weight_bits": "3","model": "Llama3.2-3B"}, "14.16 14.87 73.6 64.4 34.8 50.5 63.5 67.7 59.1 46.7"),
    ],

)

table(
    6, "Table 3",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
    ],
    [
        ({"method": "FP16","weight_bits": "16","model": "Qwen3-8B"}, "7.00 10.43 79.3 81.9 52.7 58.9 72.1 83.1 71.3 76.7"),
        ({"method": "RTN","weight_bits": "3","model": "Qwen3-8B"}, "11.14 14.61 75.6 74.0 43.7 53.4 65.1 84.2 66.0 67.3"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-8B"}, "8.32 11.55 77.5 78.8 50.6 55.7 68.1 76.9 68.0 67.3"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Qwen3-8B"}, "8.20 11.54 78.5 77.0 47.3 55.5 68.1 72.5 66.5 69.6"),
        ({"method": "FOEM","weight_bits": "3","model": "Qwen3-8B"}, "8.17 11.52 77.3 78.1 47.1 55.6 69.2 81.7 68.2 69.7"),
        ({"method": "FP16","weight_bits": "16","model": "Phi-1.5B"}, "21.84 20.42 76.7 76.2 44.9 47.9 73.1 74.6 65.6 42.8"),
        ({"method": "RTN","weight_bits": "3","model": "Phi-1.5B"}, "27.20 23.80 74.9 72.1 42.4 45.1 69.3 71.4 62.5 36.5"),
        ({"method": "GPTQ","weight_bits": "3","model": "Phi-1.5B"}, "23.93 21.80 75.6 73.3 41.7 46.1 69.7 73.6 63.3 39.5"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Phi-1.5B"}, "24.10 21.97 73.8 73.4 41.6 45.7 69.9 73.8 63.0 39.9"),
        ({"method": "FOEM","weight_bits": "3","model": "Phi-1.5B"}, "23.89 21.72 75.2 73.4 43.6 45.9 70.8 73.3 63.7 40.1"),
        ({"method": "FP16","weight_bits": "16","model": "Mistral-7B"}, "5.26 7.55 80.4 80.6 50.9 61.2 74.0 83.7 71.8 62.4"),
        ({"method": "RTN","weight_bits": "3","model": "Mistral-7B"}, "6.70 9.03 78.6 76.1 44.6 57.7 69.1 77.1 67.2 53.0"),
        ({"method": "GPTQ","weight_bits": "3","model": "Mistral-7B"}, "6.04 8.86 79.4 78.2 47.4 58.9 72.7 80.9 69.6 55.3"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Mistral-7B"}, "6.05 8.85 79.8 78.2 48.3 59.1 72.5 80.9 69.8 54.5"),
        ({"method": "FOEM","weight_bits": "3","model": "Mistral-7B"}, "6.03 8.85 78.9 78.3 49.5 59.4 72.4 81.5 70.0 55.5"),
    ],

)

table(
    6, "Table 4",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
    ],
    [
        ({"model": "Llama2-7B","method": "FP16"}, "5.48 6.90 77.8 76.3 42.9 57.2 69.4 77.7 66.9 45.8"),
        ({"model": "Llama2-7B","method": "GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "6.69 8.52 74.8 71.3 39.6 51.9 64.4 72.2 62.4 35.9"),
        ({"model": "Llama2-7B","method": "GPTAQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "6.66 8.38 74.9 73.2 38.7 52.1 63.1 71.9 62.3 36.5"),
        ({"model": "Llama2-7B","method": "FOEM","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "6.55 8.29 74.6 71.5 39.5 52.7 63.8 73.2 62.6 36.9"),
        ({"model": "Llama2-13B","method": "FP16"}, "4.89 6.41 78.9 79.3 48.1 60.1 72.3 80.6 69.9 55.2"),
        ({"model": "Llama2-13B","method": "GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "5.67 7.43 77.3 75.2 42.7 56.4 69.1 79.5 66.7 47.5"),
        ({"model": "Llama2-13B","method": "GPTAQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "5.68 7.38 76.9 75.8 43.0 56.4 69.9 77.6 66.6 47.5"),
        ({"model": "Llama2-13B","method": "FOEM","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "5.62 7.36 77.7 75.4 42.7 56.2 69.5 78.5 66.7 47.5"),
        ({"model": "Llama3-8B","method": "FP16"}, "6.13 9.61 79.5 80.1 50.1 60.1 73.3 81.0 70.7 64.9"),
        ({"model": "Llama3-8B","method": "GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "8.55 13.24 73.6 72.3 42.0 54.1 68.0 74.6 64.1 49.6"),
        ({"model": "Llama3-8B","method": "GPTAQ","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "8.50 13.13 74.5 73.2 41.6 54.5 66.5 74.2 64.1 50.4"),
        ({"model": "Llama3-8B","method": "FOEM","format": "W4A4","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "SpinQuant"}, "8.35 12.94 74.9 72.3 41.4 54.9 67.8 74.6 64.3 50.5"),
    ],

)

table(
    6, "Table 5",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","weight_bits": "16"}, "2.86 7.31 76.9"),
        ({"method": "GPTQ","weight_bits": "3"}, "5.37 9.31 73.9"),
        ({"method": "GPTAQ","weight_bits": "3"}, "5.41 9.26 74.0"),
        ({"method": "FOEM","weight_bits": "3"}, "5.36 9.21 74.1"),
    ],
    model="Llama3-70B",
)

table(
    7, "Table 6",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "GPTQ"}, "9.86 12.94 64.4"),
        ({"method": "FOEM","protocol": "β = 0.1"}, "8.32 12.37 65.5"),
        ({"method": "FOEM","protocol": "β = 0.2"}, "8.87 12.90 65.7"),
        ({"method": "FOEM","protocol": "β = 0.3"}, "8.43 12.88 65.8"),
        ({"method": "FOEM","protocol": "β = 0.4"}, "8.59 12.60 64.5"),
        ({"method": "FOEM","protocol": "β = 0.5"}, "8.52 12.51 64.9"),
        ({"method": "FOEM","protocol": "β = 0.6"}, "9.67 12.72 64.6"),
        ({"method": "FOEM","protocol": "β = 0.7"}, "9.79 12.80 64.2"),
        ({"method": "FOEM","protocol": "β = 0.8"}, "10.09 13.09 61.5"),
        ({"method": "FOEM","protocol": "β = 0.9"}, "9.63 13.26 62.3"),
        ({"method": "FOEM","protocol": "β = 1.0"}, "10.37 14.41 61.5"),
    ],
    model="Llama3-8B",
)

table(
    7, "Table 7",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "GPTAQ"}, "14.10"),
        ({"method": "FOEM","protocol": "β = 0.1"}, "13.91"),
        ({"method": "FOEM","protocol": "β = 0.2"}, "14.06"),
        ({"method": "FOEM","protocol": "β = 0.3"}, "14.25"),
    ],
    method="FOEM",
    format="W3A16",
    weight_bits="3",
    activation_bits="16",
    model="Mamba-1.4B",
)

table(
    7, "Table 8",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "GPTQ","notes": "Quantization time 825.50 s"}, "8.55"),
        ({"method": "GPTAQ","notes": "Quantization time 1112.20 s"}, "8.50"),
        ({"method": "FOEM","notes": "Quantization time 828.90 s"}, "8.35"),
    ],
    model="Llama3-8B",
)

coverage("Extracted Table 1 (p. 4), Table 2 (p. 5), Table 3 (p. 6), Table 4 (p. 6), Table 5 (p. 6), Table 6 (p. 7), Table 7 (p. 7), Table 8 (p. 7). Table 4 combines weight, activation and KV quantization. Other panels keep their printed precision and sensitivity settings. The throughput table is omitted. Other tables, figures and appendix results remain outside this extraction.")
