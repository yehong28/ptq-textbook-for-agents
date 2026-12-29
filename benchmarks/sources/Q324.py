# Q324 | ClimbQ: Class Imbalanced Quantization Enabling Robustness on Efficient Inferences

table(
    7, "Table 1",
    [
        {"model": "ResNet-20","format": "4-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "ResNet-20","format": "4-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "ResNet-20","format": "4-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "ResNet-20","format": "2-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "ResNet-20","format": "2-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "ResNet-20","format": "2-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 200"},
    ],
    [
        ({"method": "LLSQ [15]"}, "68.57 48.20 58.90 - - - 64.28 53.08 34.08 - - -"),
        ({"method": "ZeroQ [18]"}, "79.37 69.40 58.70 77.75 69.25 59.10 80.05 69.85 58.93 - - -"),
        ({"method": "Choi et al. [17]"}, "79.69 69.74 59.42 77.80 69.36 58.46 80.13 69.98 61.04 59.25 - -"),
        ({"method": "ZAQ [10]"}, "79.81 69.71 59.98 77.72 70.03 58.79 80.15 70.82 58.49 - - -"),
        ({"method": "Qimera [11]"}, "79.22 69.96 61.57 53.85 39.82 34.16 - - - - - -"),
        ({"method": "BatchQuant [16]"}, "76.98 69.19 56.55 71.74 59.39 54.27 73.93 - - 16.24 - -"),
        ({"method": "ClimbQ"}, "80.72 70.90 61.31 79.25 70.33 59.44 78.91 71.77 60.98 69.94 61.74 52.47"),
        ({"method": "ClimbQ+"}, "80.58 72.28 61.69 78.88 71.73 61.06 80.24 71.82 62.10 72.51 63.41 56.89"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    benchmark="CIFAR-10-LT",
)

table(
    8, "Table 2",
    [
        {"model": "ResNet-56","format": "4-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "ResNet-56","format": "4-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "ResNet-56","format": "4-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "ResNet-56","format": "2-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "ResNet-56","format": "2-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "ResNet-56","format": "2-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "MobileNet-V2","format": "4-bit","protocol": "Imbalance ratio γ = 200"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 10"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 50"},
        {"model": "MobileNet-V2","format": "2-bit","protocol": "Imbalance ratio γ = 200"},
    ],
    [
        ({"method": "LLSQ [15]"}, "- - - - - - 34.46 26.23 11.60 - - -"),
        ({"method": "ZeroQ [18]"}, "5.74 4.92 1.38 5.47 5.27 1.27 53.79 27.29 20.91 25.91 15.89 13.56"),
        ({"method": "Choi et al. [17]"}, "6.25 4.09 - 5.03 1.18 1.00 53.84 36.38 28.30 26.51 15.27 12.38"),
        ({"method": "ZAQ [10]"}, "18.81 - - - - - 52.86 35.70 27.15 - - -"),
        ({"method": "Qimera [11]"}, "48.64 34.44 - 8.60 2.98 - - - - - - -"),
        ({"method": "BatchQuant [16]"}, "41.50 28.91 22.91 37.24 27.03 22.17 41.50 23.77 21.48 35.80 23.79 10.69"),
        ({"method": "ClimbQ"}, "50.04 34.30 25.64 47.15 33.85 23.91 53.74 31.47 22.58 41.50 22.02 18.53"),
        ({"method": "ClimbQ+"}, "52.13 35.10 27.46 49.12 34.79 27.39 55.62 36.89 28.47 43.96 33.18 25.45"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    benchmark="CIFAR-100-LT",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Asterisks mark failed quantization in the source and are left blank. The rebalancing comparison is omitted. Other tables, figures and appendix results remain outside this extraction.")
