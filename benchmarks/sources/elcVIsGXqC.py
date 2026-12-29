# ICLR | elcVIsGXqC

table(
    8, "Table 2",
    [
        {"method": "Dense"},
        {"method": "RTN","weight_bits": "4"},
        {"method": "RTN","weight_bits": "3"},
        {"method": "RTN","weight_bits": "2"},
    ],
    [
        ({"model": "MS-ResNet-18","benchmark": "ImageNet"}, "63.04 61.20 50.98 35.17"),
        ({"model": "SEW-ResNet-34","benchmark": "ImageNet"}, "66.83 65.14 55.69 23.14"),
        ({"model": "SpikingResFormer-L","benchmark": "ImageNet"}, "78.44 76.32 69.51 66.06"),
        ({"model": "MS-QKFormer-384","benchmark": "ImageNet"}, "76.26 75.62 69.45 66.47"),
        ({"model": "MS-ResNet-DVS","benchmark": "CIFAR10-DVS"}, "68.30 65.80 61.70 54.00"),
        ({"model": "SEW-ResNet-DVS","benchmark": "CIFAR10-DVS"}, "72.30 72.00 70.40 68.10"),
        ({"model": "SpikingResFormer-Ti","benchmark": "CIFAR10-DVS"}, "80.70 77.20 70.60 67.80"),
        ({"model": "MaxFormer","benchmark": "CIFAR10-DVS"}, "78.70 76.10 75.10 75.40"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
)

coverage("Extracted Table 2 (p. 8). Only Dense and RTN on ImageNet and CIFAR10-DVS are included. Later columns including the proposed method are split into disconnected fragments in the available text and need a layout check. Pruning results are omitted. Other tables, figures and appendix results remain outside this extraction.")
