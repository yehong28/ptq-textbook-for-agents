# Q427 | Efficient Multi-bit Quantization Network Training via Weight Bias Correction and Bit-wise Coreset Sampling

table(
    7, "Table 1",
    [
        {"format": "1bit"},
        {"format": "2bit"},
        {"format": "4bit"},
        {"format": "8bit"},
        {"format": "32bit"},
        {"format": "Avg."},
    ],
    [
        ({"method": "Dedicated"}, "92.42 93.04 92.99 93.08 94.11 93.10"),
        ({"method": "Any-Prec."}, "92.85 93.28 93.61 93.64 93.77 93.31"),
        ({"method": "Ours"}, "93.11 93.46 93.57 93.53 93.60 93.46"),
        ({"method": "Ours with coreset sampling"}, "92.60 93.01 93.03 93.00 93.08 92.97"),
    ],
    model="PreActResNet-20",
    benchmark="CIFAR-10",
    split="test",
    metric="Accuracy",
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"format": "1bit"},
        {"format": "2bit"},
        {"format": "4bit"},
        {"format": "8bit"},
        {"format": "32bit"},
        {"format": "Avg."},
    ],
    [
        ({"method": "Dedicated"}, "67.52 70.21 70.17 70.50 72.63 70.21"),
        ({"method": "Any-Prec."}, "70.54 71.54 71.60 71.58 72.23 71.47"),
        ({"method": "Ours"}, "70.95 71.92 71.96 71.91 71.91 71.84"),
        ({"method": "Ours with coreset sampling"}, "69.14 70.12 70.35 70.43 70.41 70.26"),
    ],
    model="ResNet-18",
    benchmark="CIFAR-100",
    split="test",
    metric="Accuracy",
    direction="higher",
)

table(
    8, "Table 3",
    [
        {"format": "1bit"},
        {"format": "2bit"},
        {"format": "4bit"},
        {"format": "8bit"},
        {"format": "32bit"},
        {"format": "Avg."},
    ],
    [
        ({"method": "Dedicated"}, "57.93 68.74 74.12 74.96 75.95 72.04"),
        ({"method": "Any-Prec."}, "68.77 71.66 73.84 74.07 74.63 73.01"),
        ({"method": "Ours"}, "68.12 72.34 73.97 74.20 74.32 73.22"),
        ({"method": "Ours with coreset sampling"}, "67.22 71.93 73.29 73.40 73.92 72.51"),
    ],
    model="ResNet-50",
    benchmark="ImageNet-1K",
    split="test",
    metric="Accuracy",
    direction="higher",
)

table(
    7, "Table 2",
    [
        {"format": "1bit"},
        {"format": "2bit"},
        {"format": "4bit"},
        {"format": "8bit"},
        {"format": "32bit"},
        {"format": "Avg."},
    ],
    [
        ({"method": "Random"}, "88.97 89.99 90.21 90.12 89.68 89.94"),
        ({"method": "Entropy"}, "85.62 86.20 86.31 86.25 86.36 86.21"),
        ({"method": "Forgetting"}, "76.57 78.18 78.46 78.36 78.49 78.14"),
        ({"method": "EL2N"}, "80.21 81.16 81.21 81.15 81.22 81.07"),
        ({"method": "Moderate"}, "87.63 88.18 88.35 88.43 88.27 88.26"),
        ({"method": "TDDS"}, "87.67 88.35 88.72 88.75 88.57 88.54"),
        ({"method": "Ours"}, "92.60 93.01 93.03 93.00 93.08 92.97"),
    ],
    model="PreActResNet-20",
    benchmark="CIFAR-10",
    split="test",
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 1 (p. 7), Table 3 (p. 8), Table 2 (p. 7). Test accuracy means only. Training time, deviations and later coreset comparisons remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
