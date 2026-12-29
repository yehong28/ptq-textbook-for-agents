# ICLR | SoTY9ukdnI

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-13B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-4B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-14B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-2-13B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Qwen3-4B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Qwen3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Qwen3-14B"},
    ],
    [
        ({"method": "FP16"}, "5.472 4.884 6.138 13.665 9.728 8.645 6.973 6.468 8.931 16.635 13.300 12.018"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "128"}, "33.75 17.86 415.04 136.57 56.37 24.28 38.06 23.04 415.07 152.48 61.92 31.02"),
        ({"method": "AWQ","weight_bits": "2","group_size": "128"}, "2.30e5 1.25e5 1.70e6 3.71e7 1.62e9 4.31e7 1.73e5 9.67e4 2.11e6 3.14e7 1.83e9 4.69e7"),
        ({"method": "SpinQuant","weight_bits": "2","group_size": "128"}, "89.49 - 220.63 - - - 68.03 - 235.35 - - -"),
        ({"method": "OmniQuant","weight_bits": "2","group_size": "128"}, "11.55 8.52 573.32 48.62 25.50 18.33 14.68 11.05 588.59 53.95 32.31 23.10"),
        ({"method": "ARSO","weight_bits": "2","group_size": "128"}, "10.59 8.06 18.79 28.49 17.09 12.97 14.20 11.31 29.37 34.77 24.67 18.88"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128"}, "6.31 5.38 33.37 15.73 11.12 9.72 7.95 7.09 20.76 18.48 14.80 13.13"),
        ({"method": "AWQ","weight_bits": "3","group_size": "128"}, "6.14 5.29 8.07 16.85 11.23 9.94 7.75 6.94 11.47 20.04 14.88 13.26"),
        ({"method": "SpinQuant","weight_bits": "3","group_size": "128"}, "6.40 - 8.05 - - - 8.07 - 11.77 - - -"),
        ({"method": "OmniQuant","weight_bits": "3","group_size": "128"}, "6.14 5.36 8.87 17.33 11.67 10.03 7.81 7.03 12.59 20.32 15.53 13.58"),
        ({"method": "ARSO","weight_bits": "3","group_size": "128"}, "6.00 5.24 7.45 14.92 10.65 9.38 7.70 6.95 10.94 18.35 14.46 12.94"),
        ({"method": "GPTQ","weight_bits": "4","group_size": "128"}, "5.69 4.97 11.56 14.22 10.20 8.84 7.22 6.57 12.11 16.96 13.74 12.26"),
        ({"method": "AWQ","weight_bits": "4","group_size": "128"}, "5.60 4.96 6.53 14.68 9.99 8.86 7.11 6.56 9.45 17.55 13.65 12.31"),
        ({"method": "SpinQuant","weight_bits": "4","group_size": "128"}, "5.61 - 6.53 - - - 7.15 - 9.49 - - -"),
        ({"method": "OmniQuant","weight_bits": "4","group_size": "128"}, "5.61 4.97 6.62 14.72 10.15 8.96 7.12 6.57 9.58 17.63 13.81 12.40"),
        ({"method": "ARSO","weight_bits": "4","group_size": "128"}, "5.58 4.96 6.45 13.84 9.88 8.81 7.11 6.57 9.37 16.99 13.54 12.19"),
    ],

)

coverage("Extracted Table 1 (p. 7). Both datasets are retained for all six backbones. The source marks unavailable results with dashes. The interleaved zero-shot table, sensitivity experiments and runtime are excluded. Other tables, figures and appendix results remain outside this extraction.")
