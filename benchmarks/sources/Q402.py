# Q402 | GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers

table(
    6, "Table 1",
    [
        {"benchmark": "ImageNet-1k"},
        {"benchmark": "Aircraft"},
        {"benchmark": "Food101"},
        {"benchmark": "Flowers102"},
        {"benchmark": "Pets"},
        {"benchmark": "Cars"},
        {"benchmark": "Avg Task"},
    ],
    [
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "Swin-T"}, "81.2 39.72 73.85 91.10 93.21 56.06 70.79"),
        ({"method": "OFQ [23]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-T"}, "81.9 26.58 64.79 84.40 91.74 36.13 60.73"),
        ({"method": "Q-Var [15]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-T"}, "82.4 37.02 70.98 87.15 92.86 52.57 68.12"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-T"}, "73.0 35.46 60.59 86.83 88.74 42.33 62.79"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-T"}, "79.5 40.80 73.15 93.10 93.32 53.46 70.77"),
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "Swin-S"}, "83.2 38.13 72.63 91.32 92.80 55.48 70.07"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-S"}, "71.9 32.16 69.44 90.40 93.08 49.27 66.87"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-S"}, "82.0 35.73 74.56 91.75 93.49 52.42 69.60"),
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "Swin-B"}, "85.3 49.71 85.12 99.48 94.49 65.86 78.93"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-B"}, "69.0 44.85 63.44 95.74 89.13 59.25 70.48"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-B"}, "84.0 49.65 83.81 99.56 94.03 63.91 78.25"),
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "Swin-L"}, "86.3 51.52 87.10 99.63 94.93 71.25 80.89"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-L"}, "83.2 52.66 84.84 99.46 94.36 67.31 79.73"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "Swin-L"}, "85.3 52.97 87.66 99.58 94.71 69.17 80.82"),
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "DeiT-S"}, "81.2 34.41 64.92 87.36 91.85 50.50 65.81"),
        ({"method": "OFQ [23]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-S"}, "81.1 29.07 65.88 83.61 92.10 42.31 62.59"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-S"}, "72.7 26.55 57.68 85.28 89.67 40.59 59.95"),
        ({"method": "QwT [9]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-S"}, "74.8 35.61 61.23 87.75 88.93 48.09 64.32"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-S"}, "78.8 39.81 66.55 89.77 92.45 50.55 67.83"),
        ({"method": "FP32","format": "W32A32","weight_bits": "32","activation_bits": "32","model": "DeiT-B"}, "83.3 45.06 72.96 91.84 93.35 63.93 73.43"),
        ({"method": "RepQ-ViT [20]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-B"}, "76.3 48.90 69.47 93.35 92.56 62.39 73.33"),
        ({"method": "QwT [9]","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-B"}, "78.5 49.23 73.37 93.85 92.59 65.96 75.00"),
        ({"method": "GPLQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "DeiT-B"}, "82.0 50.89 73.37 94.28 93.27 64.98 75.36"),
    ],
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    notes="Avg Task covers five downstream FGVC datasets.",
)

table(
    7, "Table 2",
    [
        {"metric": "APbox","direction": "higher","model": "Swin-T (1x)"},
        {"metric": "APmask","direction": "higher","model": "Swin-T (1x)"},
        {"metric": "APbox","direction": "higher","model": "Swin-T (3x)"},
        {"metric": "APmask","direction": "higher","model": "Swin-T (3x)"},
        {"metric": "APbox","direction": "higher","model": "Swin-S (3x)"},
        {"metric": "APmask","direction": "higher","model": "Swin-S (3x)"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.426 0.393 0.460 0.416 0.485 0.433"),
        ({"method": "PTQ4ViT [39])","format": "4/4","weight_bits": "4","activation_bits": "4"}, "- - 0.069 0.070 0.267 0.266"),
        ({"method": "APQ-ViT [7]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "- - 0.237 0.226 0.447 0.401"),
        ({"method": "RepQ-ViT [20]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.135 0.137 0.361 0.360 0.426 0.400"),
        ({"method": "GPLQ (Act-QAT only)","format": "32/4","weight_bits": "32","activation_bits": "4"}, "0.397 0.381 0.430 0.402 0.457 0.421"),
        ({"method": "GPLQ","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.379 0.368 0.401 0.389 0.434 0.413"),
    ],
    benchmark="COCO 2017",
    protocol="Mask R-CNN",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7). The classification and detection comparisons include the references. Component tests are omitted. Other tables, figures and appendix results remain outside this extraction.")
