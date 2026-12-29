# ICLR | ZuNamQK6PF

table(
    8, "Table 3",
    [
        {"model": "ViT-S"},
        {"model": "ViT-B"},
        {"model": "DeiT-S"},
        {"model": "DeiT-B"},
        {"model": "DeiT-L"},
        {"model": "Swin-S"},
        {"model": "Swin-B"},
        {"model": "Avg."},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "81.39 83.28 84.54 79.85 81.80 86.91 83.23 85.27"),
        ({"method": "BRECQ (Li et al., 2021)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "15.62 48.89 52.54 30.88 58.91 72.16 51.92 60.20"),
        ({"method": "QDrop (Wei et al., 2022)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "17.90 48.06 54.22 21.48 54.57 73.40 57.28 57.57"),
        ({"method": "AdaLog (Wu et al., 2024b)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "35.43 54.29 58.36 34.28 60.68 75.31 53.46 62.52"),
        ({"method": "FIMA-Q (Wu et al., 2025a)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "38.82 59.68 61.15 52.57 66.24 76.25 59.57 63.15"),
        ({"method": "TWEO (Liang et al., 2026)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "41.78 60.78 59.20 53.59 66.23 75.99 63.18 65.51"),
        ({"method": "APHQ-ViT (Wu et al., 2025b)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "41.63 60.31 58.06 53.04 66.09 75.40 62.90 65.03"),
        ({"method": "APHQ-ViT (Wu et al., 2025b) + Flow-Q","format": "2/3","weight_bits": "2","activation_bits": "3"}, "42.49 61.73 59.41 54.57 66.92 77.92 64.13 66.69"),
        ({"method": "LS-ViT (Hwang et al., 2026)","format": "2/3","weight_bits": "2","activation_bits": "3"}, "42.05 62.17 62.89 53.86 67.06 75.84 65.77 67.73"),
        ({"method": "LS-ViT (Hwang et al., 2026) + Flow-Q","format": "2/3","weight_bits": "2","activation_bits": "3"}, "44.28 63.84 64.98 54.89 68.49 77.10 67.49 69.62"),
        ({"method": "BRECQ (Li et al., 2021)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "45.20 65.99 67.18 61.20 69.72 79.04 69.21 70.36"),
        ({"method": "QDrop (Wei et al., 2022)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "49.35 64.76 71.44 45.99 70.01 77.77 70.13 68.64"),
        ({"method": "AdaLog (Wu et al., 2024b)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "54.69 67.82 72.39 54.70 71.34 79.88 70.02 71.72"),
        ({"method": "FIMA-Q (Wu et al., 2025a)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "56.76 70.50 74.41 65.38 73.32 80.66 70.64 72.36"),
        ({"method": "TWEO (Liang et al., 2026)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "56.18 70.55 73.26 65.05 73.40 80.78 72.21 72.95"),
        ({"method": "APHQ-ViT (Wu et al., 2025b)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "56.04 70.24 72.85 65.02 73.07 80.29 71.75 72.64"),
        ({"method": "APHQ-ViT (Wu et al., 2025b) + Flow-Q","format": "2/4","weight_bits": "2","activation_bits": "4"}, "57.29 71.26 73.57 65.60 73.98 81.68 73.10 73.58"),
        ({"method": "LS-ViT (Hwang et al., 2026)","format": "2/4","weight_bits": "2","activation_bits": "4"}, "58.48 71.76 74.91 65.66 73.78 80.66 73.89 74.95"),
        ({"method": "LS-ViT (Hwang et al., 2026) + Flow-Q","format": "2/4","weight_bits": "2","activation_bits": "4"}, "60.44 72.81 75.93 66.50 74.51 81.49 74.95 76.10"),
    ],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    direction="higher",
)

coverage("Extracted Table 3 (p. 8). The ImageNet table includes full precision and both W/A settings. DINOv3, light models and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
