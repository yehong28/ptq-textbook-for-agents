# Q318  Redistribution of Weights and Activations for AdderNet Quantization

table(7, "Table 1", [
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","method":"PTQ"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","method":"QAT"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","method":"PTQ"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","method":"QAT"},
], [
    ({"model":"VGG-Small","format":"8 bits"}, "93.42 - 73.56 -"),
    ({"model":"VGG-Small","format":"6 bits"}, "93.48 - 73.62 -"),
    ({"model":"VGG-Small","format":"5 bits"}, "93.41 - 73.50 -"),
    ({"model":"VGG-Small","format":"4 bits"}, "93.20 93.46 73.15 73.58"),
    ({"model":"ResNet-20","format":"8 bits"}, "91.40 - 67.58 -"),
    ({"model":"ResNet-20","format":"6 bits"}, "91.32 - 67.63 -"),
    ({"model":"ResNet-20","format":"5 bits"}, "91.36 - 67.46 -"),
    ({"model":"ResNet-20","format":"4 bits"}, "90.72 91.21 65.76 67.35"),
    ({"model":"ResNet-32","format":"8 bits"}, "92.76 - 70.46 -"),
    ({"model":"ResNet-32","format":"6 bits"}, "92.62 - 70.08 -"),
    ({"model":"ResNet-32","format":"5 bits"}, "92.59 - 70.09 -"),
    ({"model":"ResNet-32","format":"4 bits"}, "91.73 92.35 68.24 69.38"),
],
    notes="AdderNet. First and last layers excluded from quantization.")

table(8, "Table 2", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%","method":"PTQ"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%","method":"QAT"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%","method":"PTQ"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%","method":"QAT"},
], [
    ({"model":"ResNet-18","format":"8 bits"}, "67.7 - 87.7 -"),
    ({"model":"ResNet-18","format":"6 bits"}, "67.7 - 87.6 -"),
    ({"model":"ResNet-18","format":"5 bits"}, "67.4 - 87.3 -"),
    ({"model":"ResNet-18","format":"4 bits"}, "66.5 67.4 86.6 87.4"),
    ({"model":"ResNet-50","format":"8 bits"}, "75.0 - 91.9 -"),
    ({"model":"ResNet-50","format":"6 bits"}, "75.0 - 91.8 -"),
    ({"model":"ResNet-50","format":"5 bits"}, "74.7 - 91.5 -"),
    ({"model":"ResNet-50","format":"4 bits"}, "73.2 73.7 90.7 90.9"),
],
    benchmark="ImageNet",
    notes="AdderNet. First and last layers excluded from quantization.")

coverage("Tables 1 and 2 include all absolute PTQ and QAT accuracies. Parenthetical changes and later ablations are excluded.")
