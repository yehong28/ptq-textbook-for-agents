# Q286  Adaptive Gradient Quantization for Data-Parallel SGD

table(7, "Table 1", [
    {"model":"ResNet-110","benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Bucket size 16384"},
    {"model":"ResNet-32","benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Bucket size 8192"},
    {"model":"ResNet-18","benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Bucket size 8192"},
], [
    ({"method":"SuperSGD"}, "93.86%±0.08 92.26%±0.04 68.93%±0.05"),
    ({"method":"NUQSGD [21, 22]","format":"3-bit"}, "84.60%±0.04 83.73%±0.08 33.36%±0.07"),
    ({"method":"QSGDinf [20]","format":"3-bit"}, "91.52%±0.07 89.95%±0.02 66.35%±0.04"),
    ({"method":"TRN [15]"}, "90.72%±0.06 89.65%±0.05 62.76%±0.06"),
    ({"method":"ALQ","format":"3-bit"}, "93.24%±0.06 91.30%±0.07 67.72%±0.07"),
    ({"method":"ALQ-N","format":"3-bit"}, "93.14%±0.05 91.96%±0.04 65.64%±0.07"),
    ({"method":"AMQ","format":"3-bit"}, "92.82%±0.04 91.10%±0.05 64.82%±0.05"),
    ({"method":"AMQ-N","format":"3-bit"}, "92.88%±0.02 91.03%±0.08 66.75%±0.05"),
],
    split="validation",
    hardware="4 GPUs")

coverage("Table 1 includes all validation scores and uncertainty terms. The separate parameter sensitivity study is omitted.")
