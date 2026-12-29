# Q335 | Towards Efficient and Accurate Winograd Convolution via Full Quantization

table(
    8, "Table 4",
    [
        {"method": "Strong Baseline"},
        {"method": "BQW [24]"},
        {"method": "PAW"},
    ],
    [
        ({"format": "4 bits","protocol": "F(4,3)"}, "22.46 17.33 62.50"),
        ({"format": "6 bits","protocol": "F(4,3)"}, "80.63 79.36 90.25"),
        ({"format": "8 bits","protocol": "F(4,3)"}, "89.55 90.31 92.02"),
        ({"format": "4 bits","protocol": "F(6,3)"}, "13.51 10.00 21.71"),
        ({"format": "6 bits","protocol": "F(6,3)"}, "46.62 39.75 85.29"),
        ({"format": "8 bits","protocol": "F(6,3)"}, "81.44 81.44 91.10"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    training="PTQ",
    model="ResNet-20",
    benchmark="CIFAR-10",
)

table(
    8, "Table 4",
    [
        {},
    ],
    [
        ({"method": "Reference"}, "91.76"),
    ],
    benchmark="CIFAR-10",
    metric="Accuracy",
    direction="higher",
    unit="%",
    model="ResNet-20",
)

table(
    9, "Table 5",
    [
        {"method": "Partial quantization SB"},
        {"method": "Partial quantization BQW [24]"},
        {"method": "Partial quantization PAW"},
        {"method": "Full quantization PAW"},
        {"method": "Full quantization FSQ"},
        {"method": "Full quantization FSQ+PAW"},
    ],
    [
        ({"model": "ResNet-18","format": "6 bits","protocol": "F(4,3)"}, "50.86 - 65.15 0.26 44.21 64.34"),
        ({"model": "ResNet-18","format": "8 bits","protocol": "F(4,3)"}, "68.08 67.54 69.06 0.21 64.46 68.16"),
        ({"model": "ResNet-18","format": "6 bits","protocol": "F(6,3)"}, "24.58 - 59.58 0.13 18.68 59.30"),
        ({"model": "ResNet-18","format": "8 bits","protocol": "F(6,3)"}, "65.84 60.09 68.36 0.13 58.48 66.89"),
        ({"model": "ResNet-34","format": "6 bits","protocol": "F(4,3)"}, "58.85 - 69.71 0.88 52.10 68.80"),
        ({"model": "ResNet-34","format": "8 bits","protocol": "F(4,3)"}, "72.11 71.86 72.67 0.96 69.51 71.75"),
        ({"model": "ResNet-34","format": "6 bits","protocol": "F(6,3)"}, "27.91 - 63.56 0.19 22.06 62.11"),
        ({"model": "ResNet-34","format": "8 bits","protocol": "F(6,3)"}, "69.68 66.52 71.90 0.29 63.60 69.72"),
        ({"model": "ResNet-50","format": "6 bits","protocol": "F(4,3)"}, "73.25 - 74.94 22.44 72.21 74.75"),
        ({"model": "ResNet-50","format": "8 bits","protocol": "F(4,3)"}, "75.89 75.84 76.01 17.80 75.90 75.74"),
        ({"model": "ResNet-50","format": "6 bits","protocol": "F(6,3)"}, "69.20 - 73.99 5.97 66.85 73.84"),
        ({"model": "ResNet-50","format": "8 bits","protocol": "F(6,3)"}, "75.34 74.47 75.80 3.20 73.66 75.36"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    training="PTQ",
    benchmark="ImageNet",
)

table(
    9, "Table 5",
    [
        {},
    ],
    [
        ({"method": "Reference","model": "ResNet-18"}, "69.76"),
        ({"method": "Reference","model": "ResNet-34"}, "73.30"),
        ({"method": "Reference","model": "ResNet-50"}, "76.15"),
    ],
    benchmark="ImageNet",
    metric="Accuracy",
    direction="higher",
    unit="%",
)

table(
    9, "Table 6",
    [
        {"method": "Optimized matrices None"},
        {"method": "Optimized matrices A"},
        {"method": "Optimized matrices B"},
        {"method": "Optimized matrices G"},
        {"method": "Optimized matrices A, B"},
        {"method": "Optimized matrices B, G"},
        {"method": "Optimized matrices A, G"},
        {"method": "Optimized matrices A, B, G"},
    ],
    [
        ({"model": "ResNet-18"}, "68.04 68.07 68.24 68.03 68.87 68.28 68.03 69.26"),
    ],
    benchmark="ImageNet",
    metric="Accuracy",
    direction="higher",
    split="validation",
    unit="%",
)

coverage("Extracted Table 4 (p. 8), Table 5 (p. 9), Table 6 (p. 9). Parenthetical reference accuracies are separate rows. Tile, total bit and partial/full labels follow the headers. Component experiments are omitted. Other tables, figures and appendix results remain outside this extraction.")
