# Q373 | OneBit: Towards Extremely Low-bit Large Language Models

table(
    7, "Table 2",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Hella.","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","model": "OPT-1.3B"}, "14.63 14.72 59.67 53.73 72.42 57.68 50.80 29.69 54.00"),
        ({"method": "GPTQ","model": "OPT-1.3B"}, "9.5e3 3.8e3 49.33 25.57 52.07 39.60 26.68 23.63 36.15"),
        ({"method": "LLM-QAT","model": "OPT-1.3B"}, "4.9e3 2.1e3 49.72 25.72 50.05 37.83 25.76 25.09 35.70"),
        ({"method": "OmniQuant","model": "OPT-1.3B"}, "42.43 55.64 51.85 33.39 60.94 56.45 38.76 23.38 44.13"),
        ({"method": "OneBit","model": "OPT-1.3B"}, "25.42 22.95 51.14 34.26 62.57 59.45 41.25 24.06 45.46"),
        ({"method": "FP16","model": "OPT-2.7B"}, "12.47 13.17 60.93 60.59 74.81 60.28 54.34 31.31 57.04"),
        ({"method": "GPTQ","model": "OPT-2.7B"}, "8.7e3 3.9e3 49.88 26.47 49.84 39.88 25.76 26.02 36.31"),
        ({"method": "LLM-QAT","model": "OPT-2.7B"}, "3.7e3 1.4e3 52.09 25.47 49.29 37.83 24.92 25.60 35.87"),
        ({"method": "OmniQuant","model": "OPT-2.7B"}, "30.25 41.31 51.62 38.21 62.19 54.25 40.82 24.74 45.31"),
        ({"method": "OneBit","model": "OPT-2.7B"}, "21.86 20.76 51.67 38.18 63.87 54.28 43.39 24.40 45.97"),
        ({"method": "FP16","model": "LLaMA-7B"}, "5.68 7.08 66.85 72.99 77.37 73.21 52.53 41.38 64.06"),
        ({"method": "GPTQ","model": "LLaMA-7B"}, "1.9e3 7.8e2 49.41 25.63 49.95 43.79 25.84 27.47 37.02"),
        ({"method": "LLM-QAT","model": "LLaMA-7B"}, "7.1e2 3.0e2 51.78 24.76 50.87 37.83 26.26 25.51 36.17"),
        ({"method": "OmniQuant","model": "LLaMA-7B"}, "15.34 26.21 52.96 43.68 62.79 58.69 41.54 29.35 48.17"),
        ({"method": "OneBit","model": "LLaMA-7B"}, "10.19 11.40 58.48 51.54 68.01 57.28 42.47 30.20 51.33"),
        ({"method": "FP16","model": "LLaMA-13B"}, "5.09 6.61 70.17 76.24 79.05 68.47 59.85 44.54 66.39"),
        ({"method": "GPTQ","model": "LLaMA-13B"}, "3.2e3 9.9e2 50.67 25.27 50.00 42.39 26.14 27.39 36.98"),
        ({"method": "LLM-QAT","model": "LLaMA-13B"}, "1.8e3 1.2e3 51.62 25.40 50.33 37.83 27.02 26.87 36.51"),
        ({"method": "OmniQuant","model": "LLaMA-13B"}, "13.43 19.33 53.83 54.16 68.99 62.20 45.50 30.38 52.51"),
        ({"method": "OneBit","model": "LLaMA-13B"}, "9.18 10.25 62.90 56.78 70.67 64.16 44.53 32.00 55.17"),
    ],

)

coverage("Extracted Table 2 (p. 7). Main evaluation table. The table does not have a separate bit-width column. Compression ratios remain outside this extract. Other tables, figures and appendix results remain outside this extraction.")
