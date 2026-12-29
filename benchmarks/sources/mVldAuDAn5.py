# Beyond Outliers: A Study of Optimizers Under Quantization
columns = [dict(model="Modified OLMo2-" + size) for size in ("50M", "125M", "350M", "500M", "760M", "1.5B")]
settings = dict(metric="mean accuracy", shots="0", direction="higher", unit="%", benchmark="PIQA, HellaSwag, ARC-Easy", evaluator="LM Evaluation Harness")
table(4, "Table 2", columns, [
    (dict(training="AdamW"), "43.75 48.64 56.58 60.39 63.90 67.93"),
    (dict(training="Muon"), "45.03 49.62 58.08 61.86 64.63 69.19"),
    (dict(training="PSGD"), "45.08 49.95 55.99 60.85 61.47 N/A"),
    (dict(training="Scion"), "45.41 49.83 57.53 61.68 63.82 N/A"),
    (dict(training="Shampoo"), "44.81 49.53 56.51 61.03 63.05 68.16"),
    (dict(training="SOAP"), "45.73 50.24 58.07 61.34 62.27 N/A"),
], method="BFloat16", format="BF16", **settings)
table(5, "Table 3", columns, [
    (dict(training="AdamW"), "40.23 45.15 49.23 55.17 59.22 62.51"),
    (dict(training="Muon"), "41.88 45.23 47.42 50.60 50.00 47.75"),
    (dict(training="PSGD"), "42.69 47.39 50.09 54.01 52.11 N/A"),
    (dict(training="Scion"), "42.44 46.04 49.80 52.14 53.74 N/A"),
    (dict(training="Shampoo"), "40.84 45.68 53.93 55.65 59.26 63.88"),
    (dict(training="SOAP"), "43.36 46.35 49.08 50.91 46.22 N/A"),
], method="RTN PTQ", format="Symmetric row-wise AbsMax", checkpoint="Common validation loss", weight_bits="4", activation_bits="4", **settings)
table(9, "Table 4", columns, [
    (dict(training="AdamW"), "43.37 48.08 54.64 60.07 62.22 66.82"),
    (dict(training="Muon"), "44.07 48.33 55.19 61.05 62.32 67.08"),
    (dict(training="PSGD"), "44.33 48.82 51.25 60.32 60.50 N/A"),
    (dict(training="Scion"), "44.86 48.20 56.01 60.72 62.30 N/A"),
    (dict(training="Shampoo"), "43.80 48.31 55.02 60.80 62.76 67.34"),
    (dict(training="SOAP"), "44.41 49.38 56.61 60.58 61.79 N/A"),
], method="QuEST QAT", weight_bits="4", activation_bits="4", **settings)
table(9, "Table 4", columns, [
    (dict(training="AdamW"), "–0.87 –1.15 –3.43 –0.53 –2.63 –1.63"),
    (dict(training="Muon"), "–2.13 –2.60 –4.98 –0.73 –3.57 –2.11"),
    (dict(training="PSGD"), "–1.66 –2.26 –8.47 –0.87 –1.58 N/A"),
    (dict(training="Scion"), "–1.21 –3.27 –2.64 –1.56 –2.38 N/A"),
    (dict(training="Shampoo"), "–2.23 –2.46 –2.64 –0.38 –0.46 –1.20"),
    (dict(training="SOAP"), "–2.89 –1.71 –2.51 –1.24 –0.77 N/A"),
], method="QuEST QAT", weight_bits="4", activation_bits="4", **dict(settings, metric="relative change vs full precision"))
coverage("Main Tables 2–4. The full-precision Table 2 and common-loss checkpoint in Table 3 follow different selection protocols. Table 4 parenthetical changes retained separately. Training configuration, figures and appendix excluded.")
