# Q395 | Mixture of Scales: Memory-Efficient Token-Adaptive Binarization for Large Language Models

table(
    8, "Table 3",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Hella.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoG.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"model": "OPT-125M","method": "Float16","weight_bits": "16"}, "27.65 24.60 55.47 62.02 31.33 50.19 39.98 22.86 43.64"),
        ({"model": "OPT-125M","method": "PB-LLM","weight_bits": "1"}, "3233.63 1509.33 37.83 50.60 26.67 50.43 27.02 23.63 36.02"),
        ({"model": "OPT-125M","method": "BiLLM","weight_bits": "1"}, "2989.53 1769.26 37.82 50.59 25.75 51.30 27.65 23.63 36.12"),
        ({"model": "OPT-125M","method": "OneBit","weight_bits": "1"}, "39.45 35.58 61.92 60.01 27.01 50.43 35.81 21.84 42.84"),
        ({"model": "OPT-125M","method": "BinaryMoS","weight_bits": "1"}, "36.46 33.13 61.83 60.17 27.16 51.38 36.74 22.95 43.37"),
        ({"model": "OPT-1.3B","method": "Float16","weight_bits": "16"}, "14.62 14.72 57.82 72.42 53.70 59.51 50.97 29.52 53.99"),
        ({"model": "OPT-1.3B","method": "PB-LLM","weight_bits": "1"}, "272.83 175.42 62.17 54.24 27.25 50.27 27.98 23.72 40.94"),
        ({"model": "OPT-1.3B","method": "BiLLM","weight_bits": "1"}, "69.45 63.92 61.92 59.52 33.81 49.32 34.38 22.35 43.55"),
        ({"model": "OPT-1.3B","method": "OneBit","weight_bits": "1"}, "20.36 20.76 57.85 66.53 39.21 54.61 42.80 23.97 47.50"),
        ({"model": "OPT-1.3B","method": "BinaryMoS","weight_bits": "1"}, "18.45 18.83 60.34 68.66 41.99 53.99 44.87 26.19 49.34"),
        ({"model": "LLaMA-1-7B","method": "Float16","weight_bits": "16"}, "5.68 7.08 73.21 77.42 72.99 66.85 52.53 41.38 64.06"),
        ({"model": "LLaMA-1-7B","method": "PB-LLM","weight_bits": "1"}, "198.37 157.35 60.51 53.53 27.23 49.17 27.48 26.02 40.66"),
        ({"model": "LLaMA-1-7B","method": "BiLLM","weight_bits": "1"}, "41.66 48.15 62.23 58.65 34.64 51.14 33.08 25.68 44.24"),
        ({"model": "LLaMA-1-7B","method": "OneBit","weight_bits": "1"}, "8.48 10.49 62.50 70.40 54.03 55.32 41.07 30.88 52.36"),
        ({"model": "LLaMA-1-7B","method": "BinaryMoS","weight_bits": "1"}, "7.97 9.72 64.59 71.82 58.18 58.88 42.09 31.31 54.48"),
        ({"model": "LLaMA-1-13B","method": "Float16","weight_bits": "16"}, "5.09 6.61 68.47 79.05 76.24 70.17 59.85 44.54 66.39"),
        ({"model": "LLaMA-1-13B","method": "PB-LLM","weight_bits": "1"}, "35.83 39.79 62.17 58.70 33.97 52.17 31.86 23.63 43.75"),
        ({"model": "LLaMA-1-13B","method": "BiLLM","weight_bits": "1"}, "14.56 16.67 62.53 68.17 52.24 59.43 41.91 29.94 52.37"),
        ({"model": "LLaMA-1-13B","method": "OneBit","weight_bits": "1"}, "7.65 9.56 63.30 71.98 60.61 59.43 42.85 32.42 55.10"),
        ({"model": "LLaMA-1-13B","method": "BinaryMoS","weight_bits": "1"}, "7.16 8.81 63.82 73.88 64.05 60.93 44.28 33.11 56.68"),
        ({"model": "LLaMA-2-7B","method": "Float16","weight_bits": "16"}, "5.47 6.97 71.07 76.87 72.95 67.16 53.45 40.78 63.71"),
        ({"model": "LLaMA-2-7B","method": "PB-LLM","weight_bits": "1"}, "76.75 85.92 62.17 52.82 26.87 50.11 26.89 24.31 40.53"),
        ({"model": "LLaMA-2-7B","method": "BiLLM","weight_bits": "1"}, "27.72 36.34 62.14 59.19 35.18 53.11 34.22 26.54 45.06"),
        ({"model": "LLaMA-2-7B","method": "OneBit","weight_bits": "1"}, "8.60 10.74 63.06 70.40 54.24 56.67 40.82 29.35 52.42"),
        ({"model": "LLaMA-2-7B","method": "BinaryMoS","weight_bits": "1"}, "7.88 9.75 65.02 71.55 59.41 56.18 41.84 30.03 54.01"),
        ({"model": "LLaMA-2-13B","method": "Float16","weight_bits": "16"}, "4.88 6.47 68.99 79.05 76.62 69.77 57.95 44.20 66.10"),
        ({"model": "LLaMA-2-13B","method": "PB-LLM","weight_bits": "1"}, "155.25 151.15 37.82 53.26 28.89 49.48 28.28 23.72 36.91"),
        ({"model": "LLaMA-2-13B","method": "BiLLM","weight_bits": "1"}, "20.71 27.19 62.20 62.51 38.05 56.35 40.69 27.73 47.92"),
        ({"model": "LLaMA-2-13B","method": "OneBit","weight_bits": "1"}, "7.56 9.67 65.66 71.60 60.07 56.91 45.76 31.74 55.29"),
        ({"model": "LLaMA-2-13B","method": "BinaryMoS","weight_bits": "1"}, "7.08 8.91 66.12 73.72 63.80 58.98 45.71 33.19 57.09"),
    ],

)

table(
    9, "Table 4",
    [
        {"model": "OPT-125M"},
        {"model": "OPT-1.3B"},
        {"model": "LLaMA-1-7B"},
        {"model": "LLaMA-1-13B"},
        {"model": "LLaMA-2-7B"},
        {"model": "LLaMA-2-13B"},
    ],
    [
        ({"method": "GPTQ","weight_bits": "2","benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"}, "660.52 125.29 45.73 15.20 40.23 32.87"),
        ({"method": "OmniQuant","weight_bits": "2","benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"}, "245.47 28.82 9.75 7.84 11.20 8.25"),
        ({"method": "BinaryMoS","weight_bits": "1","benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"}, "36.46 18.45 7.97 7.16 7.88 7.08"),
        ({"method": "GPTQ","weight_bits": "2","benchmark": "C4","metric": "Perplexity","direction": "lower"}, "213.60 45.43 27.87 15.15 31.37 26.23"),
        ({"method": "OmniQuant","weight_bits": "2","benchmark": "C4","metric": "Perplexity","direction": "lower"}, "390.30 33.81 13.01 10.43 15.46 11.06"),
        ({"method": "BinaryMoS","weight_bits": "1","benchmark": "C4","metric": "Perplexity","direction": "lower"}, "33.13 18.83 9.72 8.81 9.75 8.91"),
        ({"method": "GPTQ","weight_bits": "2","benchmark": "Average Zero-shot Accuracy","metric": "Accuracy","direction": "higher","shots": "0"}, "37.59 40.36 43.75 49.65 43.31 45.03"),
        ({"method": "OmniQuant","weight_bits": "2","benchmark": "Average Zero-shot Accuracy","metric": "Accuracy","direction": "higher","shots": "0"}, "36.54 46.43 51.58 56.42 49.54 54.24"),
        ({"method": "BinaryMoS","weight_bits": "1","benchmark": "Average Zero-shot Accuracy","metric": "Accuracy","direction": "higher","shots": "0"}, "43.37 49.34 54.48 56.68 54.01 57.09"),
    ],

)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 9). Full-precision, binary and two-bit comparisons. Expert counts and memory calculations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
