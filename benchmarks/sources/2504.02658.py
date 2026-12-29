# arXiv | 2504.02658

table(
    9, "Table 3",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","unit": "%"},
        {"benchmark": "TriQA","metric": "Accuracy","direction": "higher","shots": "5","unit": "%"},
    ],
    [
        ({"method": "RTN","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Mixtral-8×7B","notes": "Memory: 20.5 GB"}, "4.8133 78.40 71.18 79.10 76.23 59.36 69.41"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Mixtral-8×7B","notes": "Memory: 18.4 GB"}, "4.7304 77.70 74.36 79.54 77.20 63.61 68.53"),
        ({"method": "HQQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Mixtral-8×7B","notes": "Memory: 20.5 GB"}, "4.6119 77.88 69.74 79.16 75.59 60.93 70.66"),
        ({"method": "MiLo-s1","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Mixtral-8×7B","notes": "Memory: 20.8 GB"}, "4.0335 82.23 75.12 81.33 79.56 67.07 75.82"),
        ({"method": "MiLo-s2","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "Mixtral-8×7B","notes": "Memory: 21.0 GB"}, "3.9076 81.60 75.72 81.12 79.48 67.69 76.42"),
        ({"method": "RTN","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "DeepSeek-MoE","notes": "Memory: 7.67 GB"}, "7.3295 69.81 65.09 78.29 71.06 35.03 50.00"),
        ({"method": "GPTQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "DeepSeek-MoE","notes": "Memory: 6.97 GB"}, "6.8234 73.80 68.62 77.91 73.44 - 54.61"),
        ({"method": "HQQ","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "DeepSeek-MoE","notes": "Memory: 7.67 GB"}, "7.0821 71.38 66.67 77.25 71.77 35.63 54.24"),
        ({"method": "MiLo-s1","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "DeepSeek-MoE","notes": "Memory: 7.98 GB"}, "6.4226 74.60 71.47 78.94 75.00 41.92 59.35"),
        ({"method": "MiLo-s2","format": "W3A16","weight_bits": "3","activation_bits": "16","model": "DeepSeek-MoE","notes": "Memory: 8.33 GB"}, "6.2605 75.15 72.17 79.00 75.44 41.97 59.98"),
    ],

)

table(
    9, "Table 4",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","unit": "%"},
    ],
    [
        ({"model": "Mixtral-8×7B","method": "MiLo / Uniform-28","protocol": "Model strategy, 200 MB constraint"}, "4.5262 61.58"),
        ({"model": "Mixtral-8×7B","method": "MiLo / Uniform-32","protocol": "Sparse layer strategy with dense rank 512"}, "4.1645 66.67"),
        ({"model": "Mixtral-8×7B","method": "MiLo / Dense-512","protocol": "Model strategy, 200 MB constraint"}, "4.1683 65.75"),
        ({"model": "Mixtral-8×7B","method": "MiLo / Kurtosis-32","protocol": "Sparse layer strategy with dense rank 512"}, "4.1044 67.98"),
        ({"model": "Mixtral-8×7B","method": "MiLo / Sparse-32","protocol": "Model strategy, 200 MB constraint"}, "4.5986 59.87"),
        ({"model": "Mixtral-8×7B","method": "MiLo / Frequency-32","protocol": "Sparse layer strategy with dense rank 512"}, "4.1698 66.47"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Uniform-22","protocol": "Model strategy, 200 MB constraint"}, "6.9243 37.76"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Uniform-16","protocol": "Sparse layer strategy with dense rank 512"}, "6.4633 40.45"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Dense-512","protocol": "Model strategy, 200 MB constraint"}, "6.4743 40.22"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Kurtosis-16","protocol": "Sparse layer strategy with dense rank 512"}, "6.3030 41.07"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Sparse-24","protocol": "Model strategy, 200 MB constraint"}, "6.9770 35.93"),
        ({"model": "DeepSeek-MoE","method": "MiLo / Frequency-16","protocol": "Sparse layer strategy with dense rank 512"}, "6.4570 38.22"),
    ],

)

coverage("Extracted Table 3 (p. 9), Table 4 (p. 9). Table 3 separates the zero-shot mean from five-shot tasks. Table 4 keeps both rank strategy panels. Resource use from Table 3 appears in row notes. DeepSeek-MoE GPTQ MMLU is marked unavailable because the run exceeded 24 hours. Timing and the rank settings table are excluded. Other tables, figures and appendix results remain outside this extraction.")
