# 2rnOgyFQgb  Published as a conference paper at ICLR 2025

table(8, "Table 1", [
    {"model":"ResNet-20","benchmark":"CIFAR-10"},
    {"model":"ResNet-20","benchmark":"CIFAR-100"},
    {"model":"ResNet-18","benchmark":"ImageNet"},
    {"model":"ResNet-50","benchmark":"ImageNet"},
    {"model":"MobileNetV2","benchmark":"ImageNet"},
], [
    ({"method":"Full Precision (W32A32)","weight_bits":"32","activation_bits":"32"}, "93.89 70.33 71.47 77.73 73.03"),
],
    metric="Accuracy",
    direction="higher",
    unit="%")

table(8, "Table 1", [
    {"model":"ResNet-20","benchmark":"CIFAR-10","weight_bits":"4","activation_bits":"4"},
    {"model":"ResNet-20","benchmark":"CIFAR-10","weight_bits":"3","activation_bits":"3"},
    {"model":"ResNet-20","benchmark":"CIFAR-100","weight_bits":"4","activation_bits":"4"},
    {"model":"ResNet-20","benchmark":"CIFAR-100","weight_bits":"3","activation_bits":"3"},
    {"model":"ResNet-18","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"},
    {"model":"ResNet-18","benchmark":"ImageNet","weight_bits":"3","activation_bits":"3"},
    {"model":"ResNet-50","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"},
    {"model":"ResNet-50","benchmark":"ImageNet","weight_bits":"3","activation_bits":"3"},
    {"model":"MobileNetV2","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"},
    {"model":"MobileNetV2","benchmark":"ImageNet","weight_bits":"3","activation_bits":"3"},
], [
    ({"method":"GDFQ (Xu et al., 2020)"}, "90.11 75.11 63.75 47.61 60.60 20.23 54.16 0.31 59.43 1.46"),
    ({"method":"ARC (Zhu et al., 2021)"}, "88.55 - 62.76 40.15 61.32 23.37 64.37 1.63 60.13 14.30"),
    ({"method":"Qimera (Choi et al., 2021)"}, "91.26 74.43 65.10 46.13 63.84 1.17 66.25 - 61.62 -"),
    ({"method":"ARC + AIT (Choi et al., 2022)"}, "90.49 - 61.05 41.34 65.73 - 68.27 - 66.47 -"),
    ({"method":"IntraQ (Zhong et al., 2022b)"}, "91.49 77.07 64.98 48.25 66.47 45.51 - - 65.10 -"),
    ({"method":"AdaSG (Qian et al., 2023b)"}, "92.10 84.14 66.42 52.76 66.50 37.04 68.58 16.98 65.15 26.90"),
    ({"method":"AdaDFQ (Qian et al., 2023a)"}, "92.31 84.89 66.81 52.74 66.53 38.10 68.38 17.63 65.41 28.99"),
    ({"method":"HAST (Li et al., 2023a)"}, "92.36 86.34 66.68 55.67 66.91 42.58 - - 65.60 -"),
    ({"method":"TexQ (Chen et al., 2023)"}, "92.68 86.47 67.18 55.87 67.73 50.28 70.72 25.27 67.07 32.80"),
    ({"method":"PLF (Fan et al., 2024)"}, "92.47 88.04 66.94 57.03 67.02 - 68.97 - - -"),
    ({"method":"SYNQ (Proposed)"}, "92.76±0.10 88.11±0.15 67.34±0.15 57.28±0.29 67.90±0.19 52.02±0.34 71.05±0.17 26.89±0.24 67.27±0.21 34.21±0.27"),
],
    metric="Accuracy",
    direction="higher",
    unit="%")

table(9, "Table 2", [
    {"model":"DeiT-Tiny"},
    {"model":"DeiT-Small"},
    {"model":"Swin-Tiny"},
    {"model":"Swin-Small"},
    {"model":"Average"},
], [
    ({"method":"Full Precision"}, "72.21 79.85 81.35 83.20 79.15"),
    ({"method":"PSAQ-ViT (Li et al., 2022)","weight_bits":"4","activation_bits":"8"}, "65.57±0.10 72.04±0.19 69.78±1.67 75.03±0.63 70.61"),
    ({"method":"SYNQ (Proposed)","weight_bits":"4","activation_bits":"8"}, "65.90±0.07 72.28±0.34 70.76±1.61 75.82±0.54 71.19"),
    ({"method":"PSAQ-ViT (Li et al., 2022)","weight_bits":"8","activation_bits":"8"}, "71.56±0.03 75.97±0.20 73.54±1.61 76.68±0.53 74.44"),
    ({"method":"SYNQ (Proposed)","weight_bits":"8","activation_bits":"8"}, "71.74±0.03 76.16±0.29 74.11±1.82 77.32±0.59 74.83"),
],
    metric="Accuracy",
    direction="higher",
    unit="%",
    benchmark="ImageNet")

coverage("Tables 1 and 2 cover the CNN and ViT comparisons. SYNQ standard deviations in Table 1 are paired with the reported means. Component studies, CAM variants and hyperparameter analyses are excluded.")
