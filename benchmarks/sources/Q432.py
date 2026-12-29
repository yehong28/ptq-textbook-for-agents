# Q432 | FP4 All the Way: Fully Quantized Training of Large Language Models

table(
    9, "Table 3",
    [
        {"benchmark": "LA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HS","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WG","metric": "Accuracy","direction": "higher"},
        {"benchmark": "AC","metric": "Accuracy","direction": "higher"},
        {"benchmark": "BQ","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PQ","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GQ","metric": "Accuracy","direction": "higher"},
        {"benchmark": "IE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MB","metric": "Accuracy","direction": "higher"},
        {"benchmark": "TQ","metric": "Accuracy","direction": "higher"},
        {"benchmark": "XS","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wiki","metric": "Perplexity","direction": "lower"},
        {"benchmark": "LA","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16","training": "1T"}, "61.52 68.71 66.54 38.14 69.33 76.33 24.54 33.81 8.2 34.99 11.97 45.63 5.54 6.1"),
        ({"method": "BF16","training": "1.04T"}, "61.46 68.57 64.48 38.91 70.09 75.41 24.73 30.94 8.6 34.19 12.33 45.13 5.54 6"),
        ({"method": "FP4","training": "1T"}, "58.39 67.31 64.01 38.65 69.33 74.86 24.73 32.13 6.4 34.3 12.09 44.46 5.83 6.77"),
        ({"method": "FP4 + QAF","training": "1T +40B"}, "67.71 68.53 65.98 39.25 68.9 76.01 27.29 32.25 9.4 38.31 12.11 45.75 5.56 5.97"),
    ],
    model="Llama2 7B",
    shots="0",
)

coverage("Extracted Table 3 (p. 9). Both Lambada columns are retained with distinct metrics. Abbreviations follow the table caption. Other tables, figures and appendix results remain outside this extraction.")
