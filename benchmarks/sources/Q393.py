# Q393 | 4-bit Shampoo for Memory-Efficient Network Training

table(
    8, "Table 2",
    [
        {"metric": "Accuracy","direction": "higher","unit": "%"},
        {"metric": "Wall-clock time","direction": "lower","unit": "min"},
        {"metric": "GPU memory","direction": "lower","unit": "MB"},
    ],
    [
        ({"model": "VGG19","benchmark": "CIFAR-100","method": "SGDM"}, "74.14 97.70 512.17"),
        ({"model": "VGG19","benchmark": "CIFAR-100","method": "SGDM + 32-bit Shampoo"}, "74.54 84.45 979.13"),
        ({"model": "VGG19","benchmark": "CIFAR-100","method": "SGDM + 4-bit Shampoo"}, "74.74 92.51 577.14"),
        ({"model": "ResNet34","benchmark": "CIFAR-100","method": "SGDM"}, "78.98 170.1 822.03"),
        ({"model": "ResNet34","benchmark": "CIFAR-100","method": "SGDM + 32-bit Shampoo"}, "79.71 147.2 1441.8"),
        ({"model": "ResNet34","benchmark": "CIFAR-100","method": "SGDM + 4-bit Shampoo"}, "79.17 155.8 908.40"),
        ({"model": "ViT-Small","benchmark": "CIFAR-100","method": "AdamW"}, "74.34 668.1 2720.0"),
        ({"model": "ViT-Small","benchmark": "CIFAR-100","method": "AdamW + 32-bit Shampoo"}, "77.50 498.7 3252.0"),
        ({"model": "ViT-Small","benchmark": "CIFAR-100","method": "AdamW + 4-bit Shampoo"}, "77.22 510.8 2791.7"),
        ({"model": "Swin-Tiny","benchmark": "CIFAR-100","method": "AdamW"}, "76.69 318.6 1465.8"),
        ({"model": "Swin-Tiny","benchmark": "CIFAR-100","method": "AdamW + 32-bit Shampoo"}, "79.34 260.8 2036.0"),
        ({"model": "Swin-Tiny","benchmark": "CIFAR-100","method": "AdamW + 4-bit Shampoo"}, "78.63 273.3 1543.9"),
        ({"model": "VGG19","benchmark": "Tiny-ImageNet","method": "SGDM"}, "61.53 172.0 1062.3"),
        ({"model": "VGG19","benchmark": "Tiny-ImageNet","method": "SGDM + 32-bit Shampoo"}, "63.39 136.5 1531.9"),
        ({"model": "VGG19","benchmark": "Tiny-ImageNet","method": "SGDM + 4-bit Shampoo"}, "62.84 143.8 1127.3"),
        ({"model": "ResNet34","benchmark": "Tiny-ImageNet","method": "SGDM"}, "67.10 432.1 2304.0"),
        ({"model": "ResNet34","benchmark": "Tiny-ImageNet","method": "SGDM + 32-bit Shampoo"}, "67.90 313.0 2924.3"),
        ({"model": "ResNet34","benchmark": "Tiny-ImageNet","method": "SGDM + 4-bit Shampoo"}, "67.95 329.3 2390.4"),
        ({"model": "ViT-Small","benchmark": "Tiny-ImageNet","method": "AdamW"}, "54.66 1274 2730.1"),
        ({"model": "ViT-Small","benchmark": "Tiny-ImageNet","method": "AdamW + 32-bit Shampoo"}, "57.11 953.9 3261.1"),
        ({"model": "ViT-Small","benchmark": "Tiny-ImageNet","method": "AdamW + 4-bit Shampoo"}, "57.15 970.3 2801.9"),
        ({"model": "Swin-Tiny","benchmark": "Tiny-ImageNet","method": "AdamW"}, "58.77 701.9 1789.9"),
        ({"model": "Swin-Tiny","benchmark": "Tiny-ImageNet","method": "AdamW + 32-bit Shampoo"}, "61.74 565.3 2362.8"),
        ({"model": "Swin-Tiny","benchmark": "Tiny-ImageNet","method": "AdamW + 4-bit Shampoo"}, "62.24 582.7 1868.1"),
        ({"model": "ResNet50","benchmark": "ImageNet-1k","method": "SGDM"}, "76.70 2134 11307"),
        ({"model": "ResNet50","benchmark": "ImageNet-1k","method": "SGDM + 32-bit Shampoo"}, "77.07 1910 11937"),
        ({"model": "ResNet50","benchmark": "ImageNet-1k","method": "SGDM + 4-bit Shampoo"}, "76.92 1970 11396"),
        ({"model": "ViT-Base/32","benchmark": "ImageNet-1k","method": "AdamW"}, "72.87 2190 10600"),
        ({"model": "ViT-Base/32","benchmark": "ImageNet-1k","method": "AdamW + 32-bit Shampoo"}, "75.03 1774 12134"),
        ({"model": "ViT-Base/32","benchmark": "ImageNet-1k","method": "AdamW + 4-bit Shampoo"}, "74.78 1770 10804"),
    ],
    split="test",
)

table(
    9, "Table 4",
    [
        {"metric": "Accuracy","direction": "higher","unit": "%"},
        {"metric": "GPU memory","direction": "lower","unit": "MB"},
    ],
    [
        ({"method": "AdamW+32-bit K-FAC"}, "78.20 2388.0"),
        ({"method": "AdamW+4-bit K-FAC"}, "78.56 1878.3"),
        ({"method": "32-bit AdamW_BK"}, "79.28 2388.0"),
        ({"method": "4-bit AdamW_BK"}, "79.34 1878.3"),
        ({"method": "AdamW+32-bit CASPR"}, "78.82 2034.6"),
        ({"method": "AdamW+4-bit CASPR"}, "78.80 1543.9"),
    ],
    benchmark="CIFAR-100",
    model="Swin-Tiny",
    split="test",
)

coverage("Extracted Table 2 (p. 8), Table 4 (p. 9). Precision labels are optimizer settings. Quantization-error and mapping diagnostics are excluded. Other tables, figures and appendix results remain outside this extraction.")
