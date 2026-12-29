# arXiv | 2502.00490

table(
    8, "Table 2",
    [
        {"model": "MLP5","training": "From scratch"},
        {"model": "ResNet-18","training": "From scratch"},
        {"model": "Tiny ViT","training": "Fine-tuning"},
        {"model": "ResNet-18","training": "Fine-tuning"},
    ],
    [
        ({"method": "Baseline FP32"}, "51.43±0.39 83.26±1.07 96.11±0.31 88.50±0.64"),
        ({"method": "3-bit PTQ","weight_bits": "3"}, "20.97±5.64 77.79±4.00 11.56±1.99 10.28±0.48"),
        ({"method": "3-bit QAT","weight_bits": "3"}, "50.53±1.43 82.51±2.14 88.13±0.60 85.69±1.83"),
        ({"method": "3-bit Oscillations","weight_bits": "3"}, "48.48±0.29 81.77±0.46 88.68±1.08 84.94±1.59"),
        ({"method": "4-bit PTQ","weight_bits": "4"}, "46.50±0.76 82.11±1.21 21.57±5.33 35.56±9.05"),
        ({"method": "4-bit QAT","weight_bits": "4"}, "51.39±0.60 82.66±2.57 94.96±0.33 87.71±1.14"),
        ({"method": "4-bit Oscillations","weight_bits": "4"}, "50.72±0.47 83.74±0.59 94.82±0.51 87.08±0.72"),
    ],
    benchmark="CIFAR-10",
    metric="Accuracy",
    direction="higher",
    protocol="Mean ± standard deviation over 5 runs",
)

table(
    10, "Table 4",
    [
        {"model": "Tiny ViT","training": "Fine-tuning"},
        {"model": "ResNet-18","training": "Fine-tuning"},
    ],
    [
        ({"method": "Baseline FP32"}, "67.17±0.67 62.93±0.55"),
        ({"method": "3-bit PTQ","weight_bits": "3"}, "0.58±0.16 0.51±0.03"),
        ({"method": "3-bit QAT","weight_bits": "3"}, "44.29±0.49 54.08±0.52"),
        ({"method": "3-bit Oscillations","weight_bits": "3"}, "44.62±2.47 49.34±0.76"),
        ({"method": "4-bit PTQ","weight_bits": "4"}, "11.02±2.11 20.02±4.80"),
        ({"method": "4-bit QAT","weight_bits": "4"}, "60.61±0.16 58.31±0.19"),
        ({"method": "4-bit Oscillations","weight_bits": "4"}, "60.54±0.37 57.26±0.33"),
    ],
    benchmark="Tiny-ImageNet",
    metric="Accuracy",
    direction="higher",
    protocol="Mean ± standard deviation over 3 runs",
)

table(
    9, "Table 3",
    [
        {"format": "FP32"},
        {"format": "Ternary"},
        {"format": "3-bit","weight_bits": "3"},
        {"format": "4-bit","weight_bits": "4"},
        {"format": "8-bit","weight_bits": "8"},
    ],
    [
        ({"method": "Baseline (PTQ)","model": "ResNet-18","training": "Fine-tuning on CIFAR-10"}, "88.50±0.64 10.01±0.01 10.28±0.48 35.56±9.05 88.45±0.64"),
        ({"method": "3-bit QAT","model": "ResNet-18","training": "Fine-tuning on CIFAR-10"}, "16.89±4.97 10.01±0.04 85.69±1.83 17.42±4.96 16.56±4.32"),
        ({"method": "3-bit Oscillations","model": "ResNet-18","training": "Fine-tuning on CIFAR-10"}, "87.86±0.42 20.19±10.74 84.94±1.59 87.56±0.38 87.86±0.42"),
        ({"method": "4-bit QAT","model": "ResNet-18","training": "Fine-tuning on CIFAR-10"}, "87.75±1.13 10.13±0.29 82.08±6.25 87.71±1.14 87.76±1.12"),
        ({"method": "4-bit Oscillations","model": "ResNet-18","training": "Fine-tuning on CIFAR-10"}, "87.85±0.49 11.91±0.87 85.57±1.10 87.08±0.72 87.87±0.49"),
        ({"method": "Baseline (PTQ)","model": "Tiny ViT","training": "Fine-tuning on CIFAR-10"}, "96.11±0.31 9.39±1.11 11.56±1.99 21.57±5.33 96.03±0.34"),
        ({"method": "3-bit QAT","model": "Tiny ViT","training": "Fine-tuning on CIFAR-10"}, "86.94±0.91 19.78±6.04 88.13±0.60 86.69±0.62 86.95±0.89"),
        ({"method": "3-bit Oscillations","model": "Tiny ViT","training": "Fine-tuning on CIFAR-10"}, "96.47±0.11 9.48±1.64 88.68±1.08 95.35±0.18 96.50±0.11"),
        ({"method": "4-bit QAT","model": "Tiny ViT","training": "Fine-tuning on CIFAR-10"}, "95.14±0.29 11.11±1.84 59.86±19.95 94.96±0.33 95.13±0.28"),
        ({"method": "4-bit Oscillations","model": "Tiny ViT","training": "Fine-tuning on CIFAR-10"}, "96.54±0.09 11.90±1.29 70.23±12.75 94.82±0.51 96.55±0.09"),
    ],
    benchmark="CIFAR-10",
    metric="Accuracy",
    direction="higher",
    protocol="Mean ± standard deviation over 5 runs",
)

table(
    10, "Table 4",
    [
        {"format": "FP32"},
        {"format": "Ternary"},
        {"format": "3-bit","weight_bits": "3"},
        {"format": "4-bit","weight_bits": "4"},
        {"format": "8-bit","weight_bits": "8"},
    ],
    [
        ({"method": "Baseline PTQ","model": "ResNet-18 (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "62.93±0.55 0.50±0.00 0.51±0.03 20.02±4.80 62.83±0.43"),
        ({"method": "3-bit QAT","model": "ResNet-18 (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "50.81±1.85 4.51±1.00 54.08±2.39 49.76±1.82 50.85±1.85"),
        ({"method": "3-bit Oscillations","model": "ResNet-18 (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "56.67±0.01 1.48±0.10 49.34±0.76 55.96±0.18 56.68±0.03"),
        ({"method": "4-bit QAT","model": "ResNet-18 (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "56.57±1.59 0.65±0.12 39.65±7.33 58.31±0.19 56.66±1.58"),
        ({"method": "4-bit Oscillations","model": "ResNet-18 (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "61.58±0.57 0.53±0.02 30.16±4.64 57.26±0.33 61.58±0.52"),
        ({"method": "Baseline PTQ","model": "Tiny ViT (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "67.17±0.67 0.49±0.05 0.58±0.16 11.02±2.11 67.06±0.69"),
        ({"method": "3-bit QAT","model": "Tiny ViT (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "39.19±1.18 1.73±0.05 44.29±0.16 36.02±2.11 39.18±0.69"),
        ({"method": "3-bit Oscillations","model": "Tiny ViT (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "56.75±4.11 1.51±0.86 44.62±2.47 56.22±4.00 56.78±4.07"),
        ({"method": "4-bit QAT","model": "Tiny ViT (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "59.75±0.73 0.49±0.02 34.42±1.93 60.61±0.16 59.73±0.80"),
        ({"method": "4-bit Oscillations","model": "Tiny ViT (FT)","training": "Fine-tuning on Tiny-ImageNet"}, "65.58±0.29 0.54±0.09 22.26±4.76 60.54±0.37 65.60±0.31"),
    ],
    benchmark="Tiny-ImageNet",
    metric="Accuracy",
    direction="higher",
    protocol="Mean ± standard deviation over 5 runs",
)

coverage("Extracted Table 2 (p. 8), Table 4 (p. 10), Table 3 (p. 9). Tables 3 and 5 use method labels for training and format for evaluation. The reported uncertainties and differing run counts are retained. Other tables, figures and appendix results remain outside this extraction.")
