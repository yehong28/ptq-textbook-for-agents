# Q303  Qimera: Data-free Quantization with Synthetic Boundary Supporting Samples

table(8, "Table 2", [
    {"method":"FP32"},
], [
    ({"model":"ResNet-20","benchmark":"Cifar-10"}, "93.89"),
    ({"model":"ResNet-20","benchmark":"Cifar-100"}, "70.33"),
    ({"model":"ResNet-18","benchmark":"ImageNet"}, "71.47"),
    ({"model":"ResNet-50","benchmark":"ImageNet"}, "77.73"),
    ({"model":"MobileNetV2","benchmark":"ImageNet"}, "73.03"),
],
    metric="Accuracy",
    unit="%",
    direction="higher")

table(8, "Table 2", [
    {"method":"ZeroQ"},
    {"method":"ZAQ"},
    {"method":"GDFQ"},
    {"method":"GDFQ +Cutmix"},
    {"method":"GDFQ +Mixup"},
    {"method":"Qimera"},
], [
    ({"model":"ResNet-20","benchmark":"Cifar-10","weight_bits":"4","activation_bits":"4"}, "79.30 92.13∗ 90.25 89.58 88.69 91.26±0.49"),
    ({"model":"ResNet-20","benchmark":"Cifar-10","weight_bits":"5","activation_bits":"5"}, "91.34 93.36 93.38∗ 92.75 92.79 93.46±0.03"),
    ({"model":"ResNet-20","benchmark":"Cifar-100","weight_bits":"4","activation_bits":"4"}, "47.45 60.42 63.39∗ 62.74 62.99 65.10±0.33"),
    ({"model":"ResNet-20","benchmark":"Cifar-100","weight_bits":"5","activation_bits":"5"}, "65.61 68.70∗ 66.12 67.51 67.78 69.02±0.22"),
    ({"model":"ResNet-18","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"}, "22.58 52.64 60.60∗ 58.90 61.72 63.84±0.30"),
    ({"model":"ResNet-18","benchmark":"ImageNet","weight_bits":"5","activation_bits":"5"}, "59.26 64.54 68.40∗ 68.05 68.67 69.29±0.16"),
    ({"model":"ResNet-50","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"}, "08.38 53.02∗ 52.12 51.80 59.25 66.25±0.90"),
    ({"model":"ResNet-50","benchmark":"ImageNet","weight_bits":"5","activation_bits":"5"}, "48.12 73.38∗ 71.89 70.99 71.57 75.32±0.09"),
    ({"model":"MobileNetV2","benchmark":"ImageNet","weight_bits":"4","activation_bits":"4"}, "10.96 00.10† 59.43∗ 57.23 59.99 61.62±0.39"),
    ({"model":"MobileNetV2","benchmark":"ImageNet","weight_bits":"5","activation_bits":"5"}, "59.88 62.35 68.11∗ 67.61 68.83 70.45±0.07"),
],
    metric="Accuracy",
    unit="%",
    direction="higher")

table(8, "Table 3", [
    {"method":"FP32"},
], [
    ({"model":"ResNet-20","benchmark":"Cifar-10"}, "93.89"),
    ({"model":"ResNet-20","benchmark":"Cifar-100"}, "70.33"),
],
    metric="Accuracy",
    unit="%",
    direction="higher")

table(8, "Table 3", [
    {"method":"GDFQ"},
    {"method":"Qimera + GDFQ"},
    {"method":"ZAQ"},
    {"method":"Qimera + ZAQ"},
    {"method":"AutoReCon"},
    {"method":"Qimera + AutoReCon"},
], [
    ({"model":"ResNet-20","benchmark":"Cifar-10","weight_bits":"4","activation_bits":"4"}, "90.25 91.26 92.13 93.91 88.55 91.16"),
    ({"model":"ResNet-20","benchmark":"Cifar-10","weight_bits":"5","activation_bits":"5"}, "93.38 93.46 93.36 93.84 92.88 93.42"),
    ({"model":"ResNet-20","benchmark":"Cifar-100","weight_bits":"4","activation_bits":"4"}, "63.39 65.10 60.42 69.30 62.76 65.33"),
    ({"model":"ResNet-20","benchmark":"Cifar-100","weight_bits":"5","activation_bits":"5"}, "66.12 69.02 68.70 69.58 68.40 68.80"),
],
    metric="Accuracy",
    unit="%",
    direction="higher")

coverage("Tables 2–3 include absolute accuracy, FP references and Qimera uncertainty. Parenthetical gains, motivation tests and ablations are excluded.")
