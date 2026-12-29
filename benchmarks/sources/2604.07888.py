# arXiv | 2604.07888

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3.2-1B"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3.2-3B"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-3.2-1B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-3.2-3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B"},
    ],
    [
        ({"method": "FP16"}, "5.47 9.75 7.81 6.13 6.97 12.74 10.44 8.89"),
        ({"method": "GPTQ","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32"}, "60.5 2775.63 379.23 43.34 33.7 1875.41 323.24 43.28"),
        ({"method": "AWQ","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32"}, "2.2e5 1.7e7 7.2e6 5.2e5 1.75e5 1.9e7 7.7e6 5.1e5"),
        ({"method": "OmniQuant","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32","notes": "The 1.4e51 WikiText2 value for LLaMA-3.2-3B is printed this way in the PDF."}, "11.06 6260.71 1.4e51 2.2e6 15.02 2442.55 8315.17 8.3e5"),
        ({"method": "ParetoQ","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "-1"}, "10.89 42.82 26.88 100.04 12.40 35.08 24.08 94.97"),
        ({"method": "EfficientQAT","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32"}, "7.39 21.48 13.31 11.17 9.30 24.84 17.38 15.18"),
        ({"method": "BitDistiller","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32"}, "7.28 20.41 12.80 10.40 10.01 31.24 19.86 18.23"),
        ({"method": "Bit-by-Bit (Ours)","format": "w2a16","weight_bits": "2","activation_bits": "16","group_size": "32"}, "6.50 16.13 11.02 8.32 9.22 23.03 16.45 14.27"),
        ({"method": "SmoothQuant","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "32"}, "2.5e5 1.7e7 2.0e6 8.6e6 3.0e5 1.8e8 1.5e6 9.9e6"),
        ({"method": "SpinQuant","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "32"}, "5433.06 4059.73 4008.33 7931.37 7524.73 8222.23 8256.53 1.3e5"),
        ({"method": "ParetoQ","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "-1"}, "259.74 1091.78 1018.61 549.71 135.32 418.22 401.22 237.21"),
        ({"method": "EfficientQAT","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "32"}, "9.71 29.42 20.19 17.93 10.89 66.53 31.65 26.58"),
        ({"method": "BitDistiller","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "32"}, "29.66 30.68 18.39 15.36 43.08 60.12 28.23 25.86"),
        ({"method": "Bit-by-Bit (Ours)","format": "w2a2","weight_bits": "2","activation_bits": "2","group_size": "32"}, "7.72 22.71 13.87 11.51 12.87 46.53 23.63 21.58"),
    ],

)

table(
    7, "Table 2",
    [
        {"benchmark": "PIQA"},
        {"benchmark": "Hella."},
        {"benchmark": "Wino."},
        {"benchmark": "ARC-c"},
        {"benchmark": "ARC-e"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "bfloat16"}, "77.47 73.62 69.61 45.90 71.71 67.67"),
        ({"method": "ParetoQ","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "66.70 43.48 52.49 21.93 44.36 45.79"),
        ({"method": "EfficientQAT","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "70.02 57.07 59.35 34.13 58.92 55.89"),
        ({"method": "BitDistiller","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "70.65 57.42 59.78 34.71 58.34 56.18"),
        ({"method": "Bit-by-Bit (ours)","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "71.87 58.03 60.38 35.58 58.71 56.91"),
        ({"method": "ParetoQ","format": "W2A2","weight_bits": "2","activation_bits": "2"}, "51.80 25.76 48.78 23.55 27.53 35.48"),
        ({"method": "EfficientQAT","format": "W2A2","weight_bits": "2","activation_bits": "2"}, "56.53 34.76 52.17 21.84 35.23 40.10"),
        ({"method": "BitDistiller","format": "W2A2","weight_bits": "2","activation_bits": "2"}, "60.87 42.15 54.03 26.72 47.61 46.28"),
        ({"method": "Bit-by-Bit (ours)","format": "W2A2","weight_bits": "2","activation_bits": "2"}, "66.00 49.30 56.91 31.40 54.00 51.52"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLaMA-3.2-3B",
    shots="0",
)

table(
    8, "Table 4",
    [
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Task avg","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "bfloat16"}, "8.24 73.99"),
        ({"method": "OmniQuant","format": "W8A16","weight_bits": "8","activation_bits": "16"}, "8.24 73.77"),
        ({"method": "MatQuant","format": "W8A16","weight_bits": "8","activation_bits": "16"}, "8.43 73.46"),
        ({"method": "Bit-by-Bit (ours)","format": "W8A16","weight_bits": "8","activation_bits": "16"}, "8.33 73.51"),
        ({"method": "OmniQuant","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "8.47 73.62"),
        ({"method": "MatQuant","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "8.63 73.13"),
        ({"method": "Bit-by-Bit (ours)","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "8.79 72.21"),
        ({"method": "OmniQuant","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "50.99 59.74"),
        ({"method": "MatQuant","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "13.05 65.99"),
        ({"method": "Bit-by-Bit (ours)","format": "W2A16","weight_bits": "2","activation_bits": "16"}, "10.73 65.37"),
    ],
    model="Mistral-7B",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 4 (p. 8). The group label -1 for ParetoQ is transcribed literally. The component ablation and speed measurements are excluded. Other tables, figures and appendix results remain outside this extraction.")
