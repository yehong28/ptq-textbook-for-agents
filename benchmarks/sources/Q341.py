# Q341 | Understanding Neural Network Binarization with Forward and Backward Proximal Quantizers

table(
    7, "Table 2",
    [
        {"method": "FP"},
        {"method": "PQ"},
        {"method": "rPC"},
        {"method": "BC"},
        {"method": "PC"},
        {"method": "BNN"},
        {"method": "BNN+"},
        {"method": "BNN++"},
    ],
    [
        ({"protocol": "BW","model": "ResNet20","benchmark": "CIFAR-10","training": "FT"}, "92.01% 89.94% 89.98% 90.31% 90.31% 90.35% 90.27% 90.40%"),
        ({"protocol": "BWA","model": "ResNet20","benchmark": "CIFAR-10","training": "FT"}, "92.01% 88.79% 83.55% 89.39% 89.95% 90.01% 89.99% 90.22%"),
        ({"protocol": "BWAA","model": "ResNet20","benchmark": "CIFAR-10","training": "FT"}, "92.01% 85.39% 81.10% 89.11% 89.21% 89.32% 89.55% 90.01%"),
        ({"protocol": "BW","model": "ResNet20","benchmark": "CIFAR-10","training": "E2E"}, "92.01% 81.59% 81.82% 87.51% 88.05% 89.92% 89.39% 90.03%"),
        ({"protocol": "BWA","model": "ResNet20","benchmark": "CIFAR-10","training": "E2E"}, "92.01% 81.51% 81.60% 86.99% 87.26% 89.15% 89.02% 89.91%"),
        ({"protocol": "BW","model": "ResNet-50","benchmark": "ImageNet-1K","training": "FT"}, "78.87% 66.77% 69.22% 71.35% 71.29% 71.41% 70.22% 72.33%"),
        ({"protocol": "BWA","model": "ResNet-50","benchmark": "ImageNet-1K","training": "FT"}, "78.87% 56.21% 58.19% 65.99% 65.61% 66.02% 65.22% 68.03%"),
        ({"protocol": "BWAA","model": "ResNet-50","benchmark": "ImageNet-1K","training": "FT"}, "78.87% 53.29% 55.28% 58.18% 59.21% 59.77% 59.10% 63.02%"),
        ({"protocol": "BW","model": "ResNet-50","benchmark": "ImageNet-1K","training": "E2E"}, "78.87% 63.23% 66.39% 67.45% 67.51% 67.49% 66.99% 68.11%"),
        ({"protocol": "BWA","model": "ResNet-50","benchmark": "ImageNet-1K","training": "E2E"}, "78.87% 61.19% 64.17% 65.42% 65.31% 65.29% 65.98% 66.08%"),
    ],
    metric="Accuracy",
    direction="higher",
    split="test",
)

table(
    8, "Table 3",
    [
        {"method": "FP"},
        {"method": "PQ"},
        {"method": "rPC"},
        {"method": "BC"},
        {"method": "PC"},
        {"method": "BNN"},
        {"method": "BNN+"},
        {"method": "BNN++"},
    ],
    [
        ({"benchmark": "CIFAR-10","model": "ViT-B","training": "FT"}, "98.13% 85.06% 86.22% 87.97% 90.12% 89.08% 88.12% 90.24%"),
        ({"benchmark": "CIFAR-100","model": "ViT-B","training": "FT"}, "87.14% 72.07% 73.52% 76.35% 78.13% 77.23% 77.10% 79.22%"),
        ({"benchmark": "ImageNet-1K","model": "ViT-B","training": "FT"}, "77.91% 57.65% 55.33% 63.24% 66.33% 65.31% 63.55% 66.33%"),
        ({"benchmark": "CIFAR-10","model": "DeiT-T","training": "FT"}, "94.86% 82.76% 82.25% 83.10% 85.15% 86.12% 85.91% 86.41%"),
        ({"benchmark": "CIFAR-100","model": "DeiT-T","training": "FT"}, "72.37% 54.55% 55.66% 59.65% 60.15% 60.06% 59.77% 60.33%"),
        ({"benchmark": "ImageNet-1K","model": "DeiT-T","training": "E2E"}, "72.20% 61.23% 60.35% 63.22% 66.15% 65.00% 66.67% 67.34%"),
        ({"benchmark": "CIFAR-10","model": "DeiT-S","training": "FT"}, "95.10% 81.67% 80.23% 84.85% 85.13% 85.09% 85.16% 86.19%"),
        ({"benchmark": "CIFAR-100","model": "DeiT-S","training": "FT"}, "73.19% 45.55% 46.66% 60.12% 61.59% 60.55% 60.17% 62.98%"),
        ({"benchmark": "ImageNet-1K","model": "DeiT-S","training": "E2E"}, "79.91% 69.87% 68.74% 73.16% 73.51% 73.77% 73.23% 73.53%"),
        ({"benchmark": "CIFAR-10","model": "DeiT-B","training": "FT"}, "98.72% 85.22% 86.35% 88.95% 90.53% 90.21% 89.03% 90.67%"),
        ({"benchmark": "CIFAR-100","model": "DeiT-B","training": "FT"}, "86.65% 72.11% 73.40% 75.40% 78.55% 76.22% 76.51% 78.30%"),
        ({"benchmark": "ImageNet-1K","model": "DeiT-B","training": "E2E"}, "81.81% 72.54% 70.11% 76.55% 76.61% 75.60% 76.63% 76.74%"),
    ],
    metric="Accuracy",
    direction="higher",
    split="test",
    protocol="BW",
)

table(
    8, "Table 4",
    [
        {"method": "FP"},
        {"method": "PQ"},
        {"method": "rPC"},
        {"method": "BC"},
        {"method": "PC"},
        {"method": "BNN"},
        {"method": "BNN+"},
        {"method": "BNN++"},
    ],
    [
        ({"benchmark": "CIFAR-10","protocol": "BW","training": "FT"}, "94.85% 82.76% 82.25% 83.10% 85.15% 86.12% 85.91% 86.41%"),
        ({"benchmark": "CIFAR-10","protocol": "BWA","training": "FT"}, "94.85% 82.56% 82.02% 82.89% 85.01% 85.99% 85.66% 86.12%"),
        ({"benchmark": "CIFAR-10","protocol": "BWAA","training": "FT"}, "94.85% 81.34% 80.97% 82.08% 84.31% 84.87% 84.72% 85.31%"),
        ({"benchmark": "CIFAR-100","protocol": "BW","training": "FT"}, "72.37% 54.55% 55.66% 59.65% 60.15% 60.06% 59.77% 60.33%"),
        ({"benchmark": "CIFAR-100","protocol": "BWA","training": "FT"}, "72.37% 53.77% 54.98% 59.21% 59.71% 59.66% 59.12% 59.85%"),
        ({"benchmark": "CIFAR-100","protocol": "BWAA","training": "FT"}, "72.37% 52.15% 54.36% 58.15% 59.01% 58.72% 58.15% 59.06%"),
        ({"benchmark": "ImageNet-1K","protocol": "BW","training": "E2E"}, "72.20% 61.23% 60.35% 63.23% 66.15% 65.00% 66.67% 67.34%"),
        ({"benchmark": "ImageNet-1K","protocol": "BWA","training": "E2E"}, "72.20% 60.01% 58.77% 62.13% 65.29% 63.75% 65.29% 65.65%"),
    ],
    metric="Accuracy",
    direction="higher",
    split="test",
    model="DeiT-T",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8), Table 4 (p. 8). FP stays alongside each task. BW binarizes weights, BWA also binarizes activations, and BWAA uses 8-bit accumulators. The scaling-factor ablation is omitted. Other tables, figures and appendix results remain outside this extraction.")
