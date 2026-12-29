# 1612.01064  Published as a conference paper at ICLR 2017

table(6, "Table 1", [
    {"method":"Full resolution"},
    {"method":"Ternary (Ours)"},
], [
    ({"model":"ResNet-20"}, "8.23 8.87"),
    ({"model":"ResNet-32"}, "7.67 7.63"),
    ({"model":"ResNet-44"}, "7.18 7.02"),
    ({"model":"ResNet-56"}, "6.80 6.44"),
],
    benchmark="CIFAR-10",
    metric="Error rate",
    direction="lower",
    unit="%")

table(6, "Table 2", [
    {"metric":"Top-1 error","direction":"lower","unit":"%"},
    {"metric":"Top-5 error","direction":"lower","unit":"%"},
], [
    ({"method":"Full precision"}, "42.8 19.7"),
    ({"method":"DoReFa","weight_bits":"1"}, "46.1 23.7"),
    ({"method":"TWN","weight_bits":"2"}, "45.5 23.2"),
    ({"method":"TTQ (Ours)","weight_bits":"2"}, "42.5 20.3"),
],
    benchmark="ImageNet",
    model="AlexNet")

table(7, "Table 3", [
    {"metric":"Top-1 error","direction":"lower","unit":"%"},
    {"metric":"Top-5 error","direction":"lower","unit":"%"},
], [
    ({"method":"Full precision"}, "30.4 10.8"),
    ({"method":"BWN","weight_bits":"1"}, "39.2 17.0"),
    ({"method":"TWN","weight_bits":"2"}, "34.7 13.8"),
    ({"method":"TTQ (Ours)","weight_bits":"2"}, "33.4 12.8"),
],
    benchmark="ImageNet",
    model="ResNet-18")

coverage("Tables 1–3 include all CIFAR-10 and ImageNet errors. Derived improvements and sparsity measurements are omitted.")
