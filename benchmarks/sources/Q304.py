# Q304  Post-Training Sparsity-Aware Quantization

table(6, "Table 1", [
    {"method":"FP32"},
    {"method":"A8W8","weight_bits":"8","activation_bits":"8"},
    {"method":"A4W8","weight_bits":"8","activation_bits":"4"},
    {"method":"A8W4","weight_bits":"4","activation_bits":"8"},
], [
    ({"model":"ResNet-18"}, "69.76 69.80 67.70 67.49"),
    ({"model":"ResNet-34"}, "73.31 73.39 71.47 72.01"),
    ({"model":"ResNet-50"}, "76.13 76.22 72.79 75.03"),
    ({"model":"ResNet-101"}, "77.37 77.38 73.74 76.41"),
    ({"model":"GoogLeNet"}, "69.78 69.67 65.38 65.81"),
    ({"model":"Inception-v3"}, "77.49 77.50 73.91 74.22"),
    ({"model":"DenseNet-121"}, "74.69 74.68 72.57 72.89"),
    ({"model":"SqueezeNet"}, "58.09 57.81 28.12 34.14"),
],
    benchmark="ILSVRC-2012",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    notes="Uniform min-max. First convolution left intact.")

table(7, "Table 2", [
    {"format":"5opt","method":"Trim"},
    {"format":"5opt","method":"+R"},
    {"format":"5opt","method":"+R-bS"},
    {"format":"3opt","method":"Trim"},
    {"format":"3opt","method":"+R"},
    {"format":"3opt","method":"+R-bS"},
    {"format":"2opt","method":"Trim"},
    {"format":"2opt","method":"+R"},
    {"format":"2opt","method":"+R-bS"},
], [
    ({"model":"ResNet-18"}, "-0.11 -0.07 -0.11 -0.22 -0.14 -0.48 -2.87 -1.37 -2.02"),
    ({"model":"ResNet-34"}, "-0.00 +0.04 -0.05 -0.25 -0.14 -0.25 -2.38 -1.10 -1.75"),
    ({"model":"ResNet-50"}, "-0.03 -0.05 -0.02 -0.41 -0.18 -0.31 -4.18 -2.18 -2.83"),
    ({"model":"ResNet-110"}, "-0.22 -0.25 -0.19 -0.67 -0.59 -0.60 -3.31 -1.64 -2.82"),
    ({"model":"GoogLeNet"}, "-0.83 -0.68 -0.77 -1.59 -0.75 -0.99 -5.14 -2.55 -4.31"),
    ({"model":"Inception-v3"}, "-0.73 -0.62 -0.95 -1.51 -1.21 -1.68 -3.98 -1.86 -3.30"),
    ({"model":"DenseNet-121"}, "+0.10 +0.09 +0.05 -0.16 +0.05 -0.02 -2.39 -0.57 -1.10"),
    ({"model":"SqueezeNet"}, "-1.63 -0.80 -0.90 -3.73 -1.05 -1.26 -54.5 -8.24 -11.6"),
],
    metric="Accuracy change relative to FP32",
    direction="higher",
    unit="%",
    benchmark="ILSVRC-2012",
    protocol="SPARQ on A8W8")

coverage("Tables 1–2 include all CNN accuracies and signed changes against FP32. Relative comparisons with prior methods and hardware estimates are excluded.")
