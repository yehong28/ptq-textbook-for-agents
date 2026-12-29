# Q295  Position-based Scaled Gradient for Model Quantization and Pruning

table(7, "Table 2", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","format":"FP"},
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","format":"W8A8"},
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","format":"W6A6"},
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","format":"W4A4"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","format":"FP"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","format":"W8A4"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","format":"W6A4"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","format":"W4A4"},
], [
    ({"method":"SGD"}, "69.70 69.20 63.80 0.30 93.54 85.51 85.35 83.98"),
    ({"method":"DQ Regularization [29]"}, "68.28 67.76 62.31 0.24 92.46 83.31 83.34 82.47"),
    ({"method":"Gradient L2 [16]"}, "68.34 68.02 64.52 0.19 93.31 84.50 84.99 83.82"),
    ({"method":"Gradient L1 [1]"}, "70.07 69.92 66.39 0.22 93.36 88.70 88.45 87.62"),
    ({"method":"Gradient L1 (λ = 0.05) [1]"}, "64.02 63.76 61.19 55.32 – – – –"),
    ({"method":"PSGD@W8 (Ours)"}, "70.22 70.13 66.02 0.60 93.67 93.10 93.03 90.65"),
    ({"method":"PSGD@W6 (Ours)"}, "70.07 69.83 69.51 0.29 93.54 92.76 92.88 90.55"),
    ({"method":"PSGD@W4 (Ours)"}, "68.18 67.63 62.73 63.45 93.63 93.04 93.12 91.03"),
],
    model="ResNet-18",
    split="test")

table(7, "Table 3", [
    {"weight_bits":"8","activation_bits":"8"},
    {"weight_bits":"6","activation_bits":"6"},
    {"weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"DFQ [32]"}, "69.7 66.3 –"),
    ({"method":"OCS + Best Clip [41]"}, "69.37 66.76 44.3"),
    ({"method":"PSGD (Ours)"}, "70.13 69.51 63.45"),
],
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    model="ResNet-18")

table(7, "Table 4", [
    {"format":"FP for W3A8"},
    {"format":"W3A8"},
    {"format":"FP for W2A8"},
    {"format":"W2A8"},
], [
    ({"method":"SGD"}, "69.76 0.10 69.76 0.10"),
    ({"method":"PSGD"}, "66.75 66.36 64.60 62.65"),
],
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    model="ResNet-18",
    notes="First convolution and last linear layer at 8 bits.")

coverage("Tables 2–4 cover regularization and low-bit accuracy. Pruning and appendix panels are excluded.")
