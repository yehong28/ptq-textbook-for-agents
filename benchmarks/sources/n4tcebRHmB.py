# RONA: ROTATION AND NOISE-AWARE ABSORPTION FOR LOW-BIT UNIVERSAL MULTIMODAL EMBEDDING
w4 = dict(weight_bits="4", activation_bits="4", direction="higher")
fp = dict(method="FP16", weight_bits="16", activation_bits="16")
qwen = "Qwen3-VL-Embedding-8B"
all_metrics = [dict(benchmark="MMEB-V2 " + name, metric="score") for name in ("Image", "Video", "VisDoc", "All")]
details = [dict(benchmark="MMEB-V2 " + domain, metric=m) for domain,metrics in (("Image", "CLS QA RET GD Overall"), ("Video", "CLS QA RET MRET Overall"), ("VisDoc", "VDRv1 VDRv2 VR OOD Overall"), ("All","Overall")) for m in metrics.split()]
table(7, "Table 1", details, [
    (dict(method="Full-Precision Reference", weight_bits=None, activation_bits=None), "74.19 81.23 80.11 92.15 80.11 79.15 71.53 59.07 55.75 67.55 87.28 70.05 88.71 73.37 82.45 77.93"),
    (dict(model="CAFe (7B)", method="External baseline", weight_bits=None, activation_bits=None), "63.60 61.70 69.10 87.60 67.60 35.80 58.70 34.40 39.50 42.40 70.70 49.60 79.50 38.10 63.90 60.60"),
    (dict(model="UME-R1 (7B)", method="External baseline", weight_bits=None, activation_bits=None), "67.10 69.20 71.90 84.90 71.30 48.60 60.70 38.20 39.30 47.50 75.70 50.50 83.70 37.60 67.10 64.50"),
    (dict(model="TTE s (7B)", method="External baseline", weight_bits=None, activation_bits=None), "69.70 72.40 74.00 90.60 74.20 49.10 60.60 36.40 37.20 46.80 84.10 62.70 91.90 47.60 76.40 68.60"),
    (dict(model="RzenEmbed-V2 (7B)", method="External baseline", weight_bits=None, activation_bits=None), "70.60 71.70 78.50 92.10 75.90 58.80 63.50 51.00 45.50 55.70 89.70 60.70 88.70 34.70 75.50 71.10"),
    (dict(model="Embed-RL (4B)", method="External baseline", weight_bits=None, activation_bits=None), "63.70 70.50 71.30 91.40 70.10 57.60 58.40 45.10 49.50 53.00 80.20 53.40 84.90 67.10 74.70 68.10"),
    (dict(model="MMEmb-R1 (4B)", method="External baseline", weight_bits=None, activation_bits=None), "67.70 74.20 74.50 94.90 74.80 60.70 61.10 51.60 50.60 56.60 83.00 60.60 83.70 66.60 76.70 71.20"),
    (dict(model="UEmbed-dense (9B)", method="External baseline", weight_bits=None, activation_bits=None), "64.70 73.90 73.90 90.60 73.20 63.00 65.60 51.80 53.50 59.00 85.50 59.10 87.90 70.40 79.20 71.80"),
    (dict(method="SmoothQuant"), "59.98 68.06 67.73 75.02 66.48 64.80 61.08 47.83 44.14 55.61 79.95 57.95 80.70 66.05 74.15 66.33"),
    (dict(method="QuaRot"), "64.01 70.93 69.77 81.82 69.83 69.50 63.86 51.07 49.46 59.48 81.47 58.48 82.02 66.70 75.32 69.13"),
    (dict(method="DuQuant"), "63.30 72.27 71.25 83.05 70.64 70.58 64.11 51.81 49.68 60.09 82.33 60.23 82.30 67.42 76.16 69.90"),
    (dict(method="SpinQuant"), "63.14 71.43 70.08 81.88 69.84 67.79 64.28 50.79 48.74 58.92 81.60 59.22 81.60 65.74 75.23 68.97"),
    (dict(method="FlatQuant"), "63.40 71.03 69.03 82.25 69.49 67.87 64.24 50.89 48.57 58.93 80.94 55.20 81.63 64.80 74.13 68.48"),
    (dict(method="RONA"), "68.45 75.03 75.21 88.58 74.77 74.17 68.13 55.27 53.48 63.79 85.81 60.65 86.44 69.49 79.06 73.55"),
], model=qwen, **w4)
table(7, "Table 2", all_metrics, [
    (dict(method="RONA"), "74.77 63.79 79.06 73.55"),
    (dict(method="RONA w/o Noise Awareness"), "73.61 62.17 77.77 72.25"),
    (dict(method="RONA w/o Group Alignment"), "74.09 62.84 78.41 72.82"),
    (dict(method="RONA Fixed Absorption"), "74.26 63.10 78.64 73.03"),
    (dict(method="RONA Local Reconstruction"), "73.85 62.59 78.08 72.55"),
], model=qwen, **w4)
table(8, "Table 3", all_metrics, [
    (fp, "74.98 62.15 79.16 73.31"),
    (dict(method="SmoothQuant"), "50.56 42.60 58.83 51.27"),
    (dict(method="QuaRot"), "57.80 47.36 66.51 58.07"),
    (dict(method="DuQuant"), "55.70 44.65 67.29 56.72"),
    (dict(method="SpinQuant"), "60.11 49.14 66.56 59.56"),
    (dict(method="FlatQuant"), "58.13 49.56 65.12 58.30"),
    (dict(method="RONA"), "66.43 55.16 72.70 65.76"),
], model="Qwen3-VL-Embedding-2B", **w4)
table(8, "Table 4", all_metrics, [
    (fp, "79.63 70.74 80.80 77.94"),
    (dict(method="SmoothQuant"), "71.19 60.97 75.51 70.16"),
    (dict(method="QuaRot"), "74.63 65.81 77.05 73.34"),
    (dict(method="DuQuant"), "74.51 64.70 77.46 73.16"),
    (dict(method="SpinQuant"), "74.91 66.22 76.67 73.44"),
    (dict(method="FlatQuant"), "75.10 66.34 77.10 73.69"),
    (dict(method="RONA"), "77.14 68.64 79.73 75.98"),
], model="WeMM-Embedding-2B", **w4)
coverage("Main Tables 1–4 with full reference and comparator scores. Table 2 uses direct modality scores. Relative changes, dataset counts and appendix excluded.")
