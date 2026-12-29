# ICLR | gQ0iDnGFrM

table(
    6, "Table 1",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MATH","metric": "Accuracy","direction": "higher"},
        {"benchmark": "AIME","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GPQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "XSum","metric": "ROUGE-2 vs. human"},
        {"benchmark": "Average (5 tasks)","metric": "Average score"},
    ],
    [
        ({"method": "BF16","protocol": "Temperature (τ ) = 0.3"}, "94.47 95.40 65.6 39.8 6.76 60.41"),
        ({"method": "Native MXFP4","protocol": "Temperature (τ ) = 0.3"}, "93.67 91.95 43.2 41.5 5.62 55.19"),
        ({"method": "TempQuant, forward KL","protocol": "Temperature (τ ) = 0.3"}, "93.75 92.48 47.9 40.1 5.56 55.96"),
        ({"method": "TempQuant, reverse KL","protocol": "Temperature (τ ) = 0.3"}, "93.51 92.15 44.1 39.4 5.58 54.96"),
        ({"method": "TempQuant, JSD","protocol": "Temperature (τ ) = 0.3"}, "93.56 92.70 46.0 39.5 5.60 55.48"),
        ({"method": "BF16","protocol": "Temperature (τ ) = 0.6"}, "94.47 95.30 68.2 41.5 6.65 61.24"),
        ({"method": "Native MXFP4","protocol": "Temperature (τ ) = 0.6"}, "93.27 92.50 45.8 39.3 5.59 55.29"),
        ({"method": "TempQuant, forward KL","protocol": "Temperature (τ ) = 0.6"}, "93.67 92.85 46.9 42.0 5.53 56.20"),
        ({"method": "TempQuant, reverse KL","protocol": "Temperature (τ ) = 0.6"}, "93.18 92.80 44.5 39.5 5.69 55.13"),
        ({"method": "TempQuant, JSD","protocol": "Temperature (τ ) = 0.6"}, "93.66 93.25 48.0 40.7 5.65 56.26"),
        ({"method": "BF16","protocol": "Temperature (τ ) = 1.0"}, "95.02 95.55 69.3 42.7 6.24 61.76"),
        ({"method": "Native MXFP4","protocol": "Temperature (τ ) = 1.0"}, "93.65 92.55 48.1 39.6 5.65 55.91"),
        ({"method": "TempQuant, forward KL","protocol": "Temperature (τ ) = 1.0"}, "93.91 93.20 46.6 40.9 5.57 56.04"),
        ({"method": "TempQuant, reverse KL","protocol": "Temperature (τ ) = 1.0"}, "93.48 93.15 48.8 39.3 5.68 56.07"),
        ({"method": "TempQuant, JSD","protocol": "Temperature (τ ) = 1.0"}, "93.88 92.68 48.2 40.9 5.62 56.26"),
    ],
    model="Qwen3-4B",
    direction="higher",
)

coverage("Extracted Table 1 (p. 6). Learned rows average both fits. MATH uses missing-grade bound midpoints. The overall average mixes accuracy and ROUGE. Matched controls are omitted. Other tables, figures and appendix results remain outside this extraction.")
