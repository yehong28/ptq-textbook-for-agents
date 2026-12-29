# 1605.04711  TERNARY WEIGHT NETWORKS

table(4, "Table 2", [
    {"benchmark":"MNIST","metric":"Top-1 accuracy","unit":"%","direction":"higher","model":"LeNet-5"},
    {"benchmark":"CIFAR-10","metric":"Top-1 accuracy","unit":"%","direction":"higher","model":"VGG-7"},
    {"model":"ResNet18","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"model":"ResNet18","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"model":"ResNet18B","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"model":"ResNet18B","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"TWNs (our main approach)"}, "99.35 92.56 61.80 84.20 65.3 86.2"),
    ({"method":"BPWNs (binary precision counterpart)"}, "99.05 90.18 57.50 81.20 61.6 83.9"),
    ({"method":"FPWNs (full precision counterpart)"}, "99.41 92.88 65.4 86.76 67.6 88.0"),
],
    benchmark="ImageNet")

table(4, "Table 2", [
    {"benchmark":"MNIST","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
    {"benchmark":"CIFAR-10","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%","benchmark":"ImageNet"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%","benchmark":"ImageNet"},
], [
    ({"method":"BinaryConnect [10]","model":"BinaryConnect [10]"}, "98.82 91.73 - -"),
    ({"method":"Binarized Neural Networks [11]","model":"Binarized Neural Networks [11]"}, "98.60 89.85 - -"),
    ({"method":"Binary Weight Networks [7]","model":"Binary Weight Networks [7]"}, "- - 60.8 83.0"),
    ({"method":"XNOR-Net [7]","model":"XNOR-Net [7]"}, "- - 51.2 73.2"),
])

table(4, "Table 3", [
    {"metric":"Precision","direction":"higher","unit":"%"},
    {"metric":"Recall","direction":"higher","unit":"%"},
    {"metric":"mAP_50","direction":"higher","unit":"%"},
    {"metric":"mAP_50:95","direction":"higher","unit":"%"},
], [
    ({"method":"TWNs (our main approach)"}, "78.0 69.1 76.8 51.5"),
    ({"method":"BPWNs (binary precision counterpart)"}, "69.8 56.7 62.9 39.4"),
    ({"method":"FPWNs (full precision counterpart)"}, "83.3 80.8 86.7 63.7"),
],
    benchmark="PASCAL VOC",
    model="YOLOv5 (small)")

coverage("Tables 2–3 include classification with both parenthesized and unparenthesized ImageNet backbones and the detection comparison. Historical baselines use the network names printed in Table 2. Curves are excluded.")
