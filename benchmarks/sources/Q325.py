# Q325 | TexQ: Zero-shot Network Quantization with Texture Feature Distribution Calibration

table(
    8, "Table 1",
    [
        {"benchmark": "CIFAR-10"},
        {"benchmark": "CIFAR-100"},
    ],
    [
        ({"method": "Full-precision","format": "Full-precision"}, "93.89 70.33"),
        ({"method": "Real data","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "91.52 66.80"),
        ({"method": "GDFQ [24] (ECCV 2020)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "90.11 63.75"),
        ({"method": "ARC [58] (IJCAI 2021)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "88.55 62.76"),
        ({"method": "Qimera [48] (NeurIPS 2021)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "91.26 65.10"),
        ({"method": "IntraQ [29] (CVPR 2022)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "91.49 64.98"),
        ({"method": "ARC+AIT [59] (CVPR 2022)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "90.49 61.05"),
        ({"method": "AdaSG [46] (AAAI 2023)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "92.10 66.42"),
        ({"method": "AdaDFQ [47] (CVPR 2023)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "92.31 66.81"),
        ({"method": "TexQ (Ours)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "92.68 67.18"),
        ({"method": "GDFQ [24, 47] (ECCV 2020)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "75.11 47.61"),
        ({"method": "ARC [58] (IJCAI 2021)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "- 40.15"),
        ({"method": "Qimera [48, 47] (NeurIPS 2021)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "74.43 46.13"),
        ({"method": "IntraQ [29] (CVPR 2022)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "77.07 48.25"),
        ({"method": "ARC+AIT [59] (CVPR 2022)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "- 41.34"),
        ({"method": "AdaSG [46] (AAAI 2023)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "84.14 52.76"),
        ({"method": "AdaDFQ [47] (CVPR 2023)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "84.89 52.74"),
        ({"method": "TexQ (Ours)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "86.47 55.87"),
    ],
    metric="Top-1 accuracy",
    direction="higher",
    unit="%",
    model="ResNet-20",
)

table(
    8, "Table 2",
    [
        {"model": "ResNet-18"},
        {"model": "MobileNetV2"},
        {"model": "ResNet-50"},
    ],
    [
        ({"method": "Full-precision","format": "Full-precision"}, "71.47 72.49 77.73"),
        ({"method": "GDFQ [24] (ECCV 2020)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "60.60 59.43 54.16"),
        ({"method": "ZAQ [25] (CVPR 2021)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "52.64 0.10 53.02"),
        ({"method": "ARC [58] (IJCAI 2021)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "61.32 60.13 64.37"),
        ({"method": "Qimera [48] (NeurIPS 2021)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "63.84 61.62 66.25"),
        ({"method": "IntraQ [29] (CVPR 2022)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "66.47 65.10 -"),
        ({"method": "ARC+AIT [59] (CVPR 2022)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "65.73 66.47 68.27"),
        ({"method": "AdaSG [46] (AAAI 2023)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "66.50 65.15 68.58"),
        ({"method": "AdaDFQ [47] (CVPR 2023)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "66.53 65.41 68.38"),
        ({"method": "TexQ (Ours)","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "67.73 67.07 70.72"),
        ({"method": "GDFQ [24, 47] (ECCV 2020)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "20.23 1.46 0.31"),
        ({"method": "ARC [58] (IJCAI 2021)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "23.37 14.30 1.63"),
        ({"method": "Qimera [48, 47] (NeurIPS 2021)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "1.17 - -"),
        ({"method": "AdaSG [46] (AAAI 2023)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "37.04 26.90 16.98"),
        ({"method": "AdaDFQ [47] (CVPR 2023)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "38.10 28.99 17.63"),
        ({"method": "TexQ (Ours)","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "50.28 32.80 25.27"),
    ],
    metric="Top-1 accuracy",
    direction="higher",
    unit="%",
    benchmark="ImageNet",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Cross-model and cross-dataset comparisons only. The module ablation is omitted. Other tables, figures and appendix results remain outside this extraction.")
