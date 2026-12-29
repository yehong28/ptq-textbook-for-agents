# Q327 | QuIP: 2-Bit Quantization of Large Language Models With Guarantees

table(
    9, "Table 1",
    [
        {"benchmark": "Wiki","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "SC","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "16-bit baseline","weight_bits": "16","protocol": "OPTQ panel"}, "3.319 5.709 59.72 80.90 79.95"),
        ({"method": "16-bit baseline","weight_bits": "16","protocol": "QuIP (Ours) panel"}, "3.319 5.709 59.72 80.90 79.95"),
        ({"method": "OPTQ","weight_bits": "4","protocol": "OPTQ panel"}, "3.596 5.905 58.96 80.52 79.12"),
        ({"method": "QuIP (Ours)","weight_bits": "4","protocol": "QuIP (Ours) panel"}, "3.531 5.869 59.81 80.47 79.63"),
        ({"method": "OPTQ","weight_bits": "3","protocol": "OPTQ panel"}, "4.907 7.099 54.38 78.56 77.72"),
        ({"method": "QuIP (Ours)","weight_bits": "3","protocol": "QuIP (Ours) panel"}, "3.853 6.135 59.81 80.25 79.31"),
        ({"method": "OPTQ","weight_bits": "2","protocol": "OPTQ panel"}, "123.908 70.541 25.34 50.54 51.75"),
        ({"method": "QuIP (Ours)","weight_bits": "2","protocol": "QuIP (Ours) panel"}, "6.326 8.937 54.38 75.08 75.37"),
    ],
    model="Llama 2 70B",
)

table(
    9, "Table 2",
    [
        {"benchmark": "Wiki","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "LAMB","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "16-bit baseline","weight_bits": "16","protocol": "Baseline Processing"}, "9.56 14.04 11.45 65.40 72.40"),
        ({"method": "16-bit baseline","weight_bits": "16","protocol": "Incoherence Processing (Ours)"}, "9.56 14.04 11.45 65.40 72.40"),
        ({"method": "OPTQ","weight_bits": "4","protocol": "Baseline Processing"}, "9.59 14.22 11.56 64.77 72.39"),
        ({"method": "QuIP","weight_bits": "4","protocol": "Incoherence Processing (Ours)"}, "9.60 14.18 11.50 65.32 73.20"),
        ({"method": "OPTQ","weight_bits": "3","protocol": "Baseline Processing"}, "10.32 15.36 12.23 60.19 68.89"),
        ({"method": "QuIP","weight_bits": "3","protocol": "Incoherence Processing (Ours)"}, "9.79 14.37 11.66 65.28 72.68"),
        ({"method": "OPTQ","weight_bits": "2","protocol": "Baseline Processing"}, "71.70 88.19 29.59 42.47 25.77"),
        ({"method": "QuIP","weight_bits": "2","protocol": "Incoherence Processing (Ours)"}, "11.48 17.40 13.55 57.87 65.24"),
        ({"method": "LDLQ-RG","weight_bits": "4","protocol": "Baseline Processing"}, "9.64 14.20 11.56 63.76 71.94"),
        ({"method": "QuIP-RG","weight_bits": "4","protocol": "Incoherence Processing (Ours)"}, "9.66 14.11 11.51 64.86 71.86"),
        ({"method": "LDLQ-RG","weight_bits": "3","protocol": "Baseline Processing"}, "10.31 15.15 12.15 63.43 69.78"),
        ({"method": "QuIP-RG","weight_bits": "3","protocol": "Incoherence Processing (Ours)"}, "9.75 14.44 11.68 63.51 71.53"),
        ({"method": "LDLQ-RG","weight_bits": "2","protocol": "Baseline Processing"}, "49.40 73.45 29.12 41.20 26.35"),
        ({"method": "QuIP-RG","weight_bits": "2","protocol": "Incoherence Processing (Ours)"}, "11.68 16.94 13.44 59.51 62.31"),
        ({"method": "Greedy","weight_bits": "4","protocol": "Baseline Processing"}, "9.69 14.33 11.59 63.09 72.37"),
        ({"method": "Greedy + IncP","weight_bits": "4","protocol": "Incoherence Processing (Ours)"}, "9.72 14.23 11.52 65.99 71.71"),
        ({"method": "Greedy","weight_bits": "3","protocol": "Baseline Processing"}, "13.63 23.05 16.30 50.51 56.76"),
        ({"method": "Greedy + IncP","weight_bits": "3","protocol": "Incoherence Processing (Ours)"}, "9.92 14.45 11.71 63.80 71.38"),
        ({"method": "Greedy","weight_bits": "2","protocol": "Baseline Processing"}, "4816.6 3473.81 3183.2 26.30 0.00"),
        ({"method": "Greedy + IncP","weight_bits": "2","protocol": "Incoherence Processing (Ours)"}, "11.59 17.39 13.30 58.80 64.47"),
        ({"method": "Near","weight_bits": "4","protocol": "Baseline Processing"}, "10.77 15.41 13.52 61.28 70.42"),
        ({"method": "Near + IncP","weight_bits": "4","protocol": "Incoherence Processing (Ours)"}, "9.77 14.16 11.53 64.06 71.41"),
        ({"method": "Near","weight_bits": "3","protocol": "Baseline Processing"}, "1564.9 1526.2 1808.2 34.47 1.73"),
        ({"method": "Near + IncP","weight_bits": "3","protocol": "Incoherence Processing (Ours)"}, "9.89 14.49 11.74 64.06 71.41"),
        ({"method": "Near","weight_bits": "2","protocol": "Baseline Processing"}, "41547.8 34348.6 24815.7 25.80 0.00"),
        ({"method": "Near + IncP","weight_bits": "2","protocol": "Incoherence Processing (Ours)"}, "12.04 18.12 14.11 56.36 60.64"),
    ],
    model="OPT-30b",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 9). Preserves the repeated 16-bit baseline in each processing panel. Component ablations on p. 10 remain outside the extraction. Other tables, figures and appendix results remain outside this extraction.")
