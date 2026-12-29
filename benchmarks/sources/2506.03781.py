# arXiv | 2506.03781

table(
    7, "Table 3",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Mistral 7B","shots": "Average of 0 and 5"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Mistral 7B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Llama-3 8B","shots": "Average of 0 and 5"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Llama-3 8B"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","model": "Llama-3 70B","shots": "Average of 0 and 5"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Llama-3 70B"},
    ],
    [
        ({"method": "Full precision"}, "61.40 5.25 62.77 6.14 77.52 2.86"),
        ({"method": "RTN","weight_bits": "4"}, "55.20 6.04 54.67 7.80 67.74 3.85"),
        ({"method": "OmniQuant","weight_bits": "4"}, "56.28 5.67 56.02 7.37 76.62 3.34"),
        ({"method": "FlexRound","weight_bits": "4"}, "58.60 5.52 58.59 8.22 77.24 3.31"),
        ({"method": "ALTERNATING","weight_bits": "4"}, "24.65 9.8e4 22.95 1.3e5 44.07 11.06"),
        ({"method": "UniQuanF","weight_bits": "4"}, "59.22 5.51 61.43 7.01 76.97 3.19"),
        ({"method": "RTN","weight_bits": "3"}, "28.59 36.07 24.35 120.50 40.61 24.42"),
        ({"method": "OmniQuant","weight_bits": "3"}, "32.82 9.24 26.34 42.06 71.13 5.23"),
        ({"method": "FlexRound","weight_bits": "3"}, "53.45 6.41 50.22 10.11 72.44 5.81"),
        ({"method": "ALTERNATING","weight_bits": "3"}, "24.19 1.1e4 25.51 8.4e4 24.06 1.5e3"),
        ({"method": "UniQuanF","weight_bits": "3"}, "53.68 6.20 53.46 8.75 74.79 4.24"),
    ],

)

table(
    8, "Table 4",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Full precision"}, "76.12"),
        ({"method": "RTN","weight_bits": "4"}, "49.43"),
        ({"method": "RTN","weight_bits": "3"}, "0.08"),
        ({"method": "OmniQuant","weight_bits": "4"}, "59.16"),
        ({"method": "OmniQuant","weight_bits": "3"}, "2.78"),
        ({"method": "FlexRound","weight_bits": "4"}, "70.66"),
        ({"method": "FlexRound","weight_bits": "3"}, "54.13"),
        ({"method": "ALTERNATING","weight_bits": "4"}, "0.00"),
        ({"method": "ALTERNATING","weight_bits": "3"}, "0.00"),
        ({"method": "UniQuanF","weight_bits": "4"}, "72.38"),
        ({"method": "UniQuanF","weight_bits": "3"}, "58.73"),
    ],
    model="Llama-3 Instruct 8B",
    unit="%",
)

table(
    8, "Table 5",
    [
        {"weight_bits": "4"},
        {"weight_bits": "3"},
    ],
    [
        ({"method": "UniQuanF"}, "61.43 53.46"),
        ({"method": "UniQuanF - remapping"}, "56.89 47.83"),
        ({"method": "UniQuanF - unified init. (ΘF )"}, "24.70 22.87"),
        ({"method": "UniQuanF - unified init. (ΘB)"}, "60.84 52.14"),
    ],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
    model="Llama-3 8B",
)

coverage("Extracted Table 3 (p. 7), Table 4 (p. 8), Table 5 (p. 8). Table 3 reports one average over the two MMLU shot settings. Table 4 has a shared full-precision reference. Optimization diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
