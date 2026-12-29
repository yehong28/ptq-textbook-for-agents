# ICLR | Ydv8uEEheu

table(
    6, "Table 1",
    [
        {"model": "Llama-2-7B"},
        {"model": "Llama-2-13B"},
        {"model": "Llama-2-70B"},
    ],
    [
        ({"method": "Baseline"}, "5.47 4.88 3.32"),
        ({"method": "SmoothQuant","weight_bits": "4","protocol": "RTN, 0 outlier features"}, "83.12 35.88 -"),
        ({"method": "OmniQuant","weight_bits": "4","protocol": "RTN, 0 outlier features"}, "14.26 12.30 -"),
        ({"method": "QUIK-4B","weight_bits": "4","protocol": "GPTQ, 256 outlier features"}, "8.87 7.78 6.91"),
        ({"method": "QuaRot","weight_bits": "4","protocol": "GPTQ, 0 outlier features"}, "6.10 5.40 3.79"),
        ({"method": "ASAF (Ours)","weight_bits": "4","protocol": "GPTQ, 0 outlier features"}, "6.14 5.44 3.82"),
        ({"method": "Atom-128G","weight_bits": "4","group_size": "128","protocol": "GPTQ-128G, 128 outlier features"}, "6.03 5.26 -"),
        ({"method": "QuaRot-128G","weight_bits": "4","group_size": "128","protocol": "GPTQ-128G, 0 outlier features"}, "5.93 5.26 3.61"),
        ({"method": "ASAF-128G (Ours)","weight_bits": "4","group_size": "128","protocol": "GPTQ-128G, 0 outlier features"}, "5.98 5.30 3.64"),
    ],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    notes="2048 tokens.",
)

table(
    6, "Table 2",
    [
        {"benchmark": "PIQA"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "Arc-Easy"},
        {"benchmark": "Arc-Challenge"},
        {"benchmark": "LAMBADA"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP16","model": "Llama-2-7B"}, "79.11 69.06 75.99 74.58 46.25 73.90 69.82"),
        ({"method": "QuaRot","model": "Llama-2-7B"}, "76.77 63.77 72.16 69.87 40.87 70.39 65.64"),
        ({"method": "ASAF (Ours)","model": "Llama-2-7B"}, "76.00 63.23 71.47 69.17 40.52 69.69 65.01"),
        ({"method": "FP16","model": "Llama-2-13B"}, "80.47 72.22 79.39 77.48 49.23 76.75 72.59"),
        ({"method": "QuaRot","model": "Llama-2-13B"}, "78.89 70.24 76.37 72.98 46.59 73.67 69.79"),
        ({"method": "ASAF (Ours)","model": "Llama-2-13B"}, "78.26 69.68 75.76 72.25 46.19 72.97 69.19"),
        ({"method": "FP16","model": "Llama-2-70B"}, "82.70 77.98 83.84 80.98 57.34 79.58 77.07"),
        ({"method": "QuaRot","model": "Llama-2-70B"}, "82.43 76.24 81.82 80.43 56.23 78.73 75.98"),
        ({"method": "ASAF (Ours)","model": "Llama-2-70B"}, "81.77 75.48 81.12 79.71 55.81 77.98 75.31"),
    ],
    metric="Accuracy",
    direction="higher",
    shots="0",
    unit="%",
)

table(
    8, "Table 5",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PIQA"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "Arc-Easy"},
        {"benchmark": "Arc-Challenge"},
        {"benchmark": "BoolQ"},
        {"benchmark": "MMLU"},
        {"benchmark": "Average"},
    ],
    [
        ({"method": "SpinQuant (Liu et al., 2025b)"}, "5.94 76.14 69.58 72.16 69.30 40.37 63.77 30.00 60.19"),
        ({"method": "OWL (Yin et al., 2024)"}, "24.55 62.48 58.72 44.79 45.03 26.19 58.48 26.84 46.08"),
        ({"method": "DSA (Li et al., 2024)"}, "12.50 68.13 65.97 61.84 65.26 39.42 66.84 31.05 56.93"),
        ({"method": "SLIM (Mozaffari et al., 2025)"}, "9.80 75.04 67.83 67.35 67.14 41.38 70.23 29.41 59.77"),
        ({"method": "ASAF (Ours)"}, "5.98 76.00 63.23 71.47 69.17 40.52 74.23 31.87 60.93"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLaMA-7B",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 5 (p. 8). Table 5 retains the model label in its caption. Hardware measurements and supplementary results are omitted. Other tables, figures and appendix results remain outside this extraction.")
