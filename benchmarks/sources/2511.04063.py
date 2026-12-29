# arXiv | 2511.04063

table(
    8, "Table 2",
    [
        {"benchmark": "Three-dataset average","metric": "Perplexity","direction": "lower","model": "Llama-2 7B"},
        {"benchmark": "Nine-task common-sense reasoning average","metric": "Accuracy","direction": "higher","model": "Llama-2 7B","shots": "0"},
        {"benchmark": "Three-dataset average","metric": "Perplexity","direction": "lower","model": "Llama-2 13B"},
        {"benchmark": "Nine-task common-sense reasoning average","metric": "Accuracy","direction": "higher","model": "Llama-2 13B","shots": "0"},
        {"benchmark": "Three-dataset average","metric": "Perplexity","direction": "lower","model": "Llama-2 70B"},
        {"benchmark": "Nine-task common-sense reasoning average","metric": "Accuracy","direction": "higher","model": "Llama-2 70B","shots": "0"},
        {"benchmark": "Three-dataset average","metric": "Perplexity","direction": "lower","model": "Llama-3 8B"},
        {"benchmark": "Nine-task common-sense reasoning average","metric": "Accuracy","direction": "higher","model": "Llama-3 8B","shots": "0"},
        {"benchmark": "Three-dataset average","metric": "Perplexity","direction": "lower","model": "Llama-3 70B"},
        {"benchmark": "Nine-task common-sense reasoning average","metric": "Accuracy","direction": "higher","model": "Llama-3 70B","shots": "0"},
    ],
    [
        ({"method": "FloatingPoint","format": "16-16-16","weight_bits": "16","activation_bits": "16","kv_bits": "16"}, "16.88 61.16 20.85 64.28 11.09 69.53 8.92 66.04 6.19 72.70"),
        ({"method": "RTN","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "18.15 59.37 21.77 62.49 12.53 67.83 10.35 62.97 12.38 67.18"),
        ({"method": "SmoothQuant","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "332.17 30.97 1510.66 29.89 180.96 38.36 112.46 31.94 544.68 33.95"),
        ({"method": "GPTQ","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "6977.62 60.03 20.76 63.70 11.90 69.03 10.27 64.79 6.89 69.44"),
        ({"method": "OmniQuant","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "426.53 59.15 20.74 62.95 14.06 67.18 10.48 62.72 14.95 59.94"),
        ({"method": "QuaRot","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "18.41 59.92 22.02 63.50 11.15 69.09 9.59 64.92 6.92 70.75"),
        ({"method": "SpinQuant","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "17.85 60.10 21.15 63.53 11.29 69.57 9.48 65.01 6.63 71.76"),
        ({"method": "DartQuant","format": "4-8-16","weight_bits": "4","activation_bits": "8","kv_bits": "16"}, "17.69 60.17 20.93 63.77 11.18 69.30 9.49 65.58 6.66 71.82"),
        ({"method": "RTN","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "668.50 31.39 2523.84 29.61 63311.10 29.12 200.56 30.54 17390.85 31.01"),
        ({"method": "SmoothQuant","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "3278.95 29.48 4366.47 29.05 1636.53 29.40 2216.28 29.55 6242.62 29.30"),
        ({"method": "GPTQ","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "1529.13 31.05 1554.72 29.85 68684.35 29.23 270.49 33.47 14201.63 32.53"),
        ({"method": "OmniQuant","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "202.95 40.18 107.01 42.98 109.27 41.08 186.02 31.25 380.94 28.37"),
        ({"method": "QuaRot","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "20.63 57.90 24.11 61.81 11.35 67.92 11.74 58.20 10.73 62.28"),
        ({"method": "SpinQuant","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "19.90 57.85 22.88 62.32 11.70 68.59 10.67 62.29 9.61 66.06"),
        ({"method": "OSTQuant","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "19.24 57.94 22.33 62.38 11.98 68.29 10.66 62.18 7.67 67.94"),
        ({"method": "DartQuant","format": "4-4-16","weight_bits": "4","activation_bits": "4","kv_bits": "16"}, "18.53 58.05 22.44 62.64 11.51 69.02 10.58 62.80 7.99 69.39"),
        ({"method": "RTN","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "853.68 30.29 2535.13 29.53 63772.42 29.15 353.44 30.54 17803.40 30.41"),
        ({"method": "GPTQ","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "1813.34 29.97 1929.93 29.53 78362.25 29.15 496.93 31.60 17361.71 32.98"),
        ({"method": "QuaRot","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "27.01 57.03 24.98 59.87 11.49 67.41 12.29 57.32 11.38 61.50"),
        ({"method": "SpinQuant","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "25.12 57.55 23.37 61.60 11.76 68.05 10.99 61.35 10.17 64.76"),
        ({"method": "OSTQuant","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "19.74 57.88 22.83 62.31 11.67 68.11 10.66 61.57 7.76 67.84"),
        ({"method": "DartQuant","format": "4-4-4","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "19.14 57.96 22.64 62.46 11.55 68.22 10.78 62.38 8.13 69.05"),
    ],

)

coverage("Extracted Table 2 (p. 8). The printed averages and W-A-KV configurations are retained. Timing and calibration ablations are excluded. Other tables, figures and appendix results remain outside this extraction.")
