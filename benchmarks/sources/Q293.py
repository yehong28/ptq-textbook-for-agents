# Q293  HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks

table(8, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Weight compression","direction":"higher","unit":"×"},
    {"metric":"Size","direction":"lower","unit":"MB"},
], [
    ({"method":"Baseline","weight_bits":"32","activation_bits":"32"}, "77.39 1.00 97.8"),
    ({"method":"Dorefa [35]","weight_bits":"2","activation_bits":"2"}, "67.10 16.00 6.11"),
    ({"method":"Dorefa [35]","weight_bits":"3","activation_bits":"3"}, "69.90 10.67 9.17"),
    ({"method":"PACT [8]","weight_bits":"2","activation_bits":"2"}, "72.20 16.00 6.11"),
    ({"method":"PACT [8]","weight_bits":"3","activation_bits":"3"}, "75.30 10.67 9.17"),
    ({"method":"LQ-Nets [32]","weight_bits":"3","activation_bits":"3"}, "74.20 10.67 9.17"),
    ({"method":"Deep Comp. [13]","weight_bits":"3","activation_bits":"MP"}, "75.10 10.41 9.36"),
    ({"method":"HAQ [29]","weight_bits":"MP","activation_bits":"MP"}, "75.30 10.57 9.22"),
    ({"method":"HAWQ [9]","weight_bits":"2 MP","activation_bits":"4 MP"}, "75.48 12.28 7.96"),
    ({"method":"HAWQ-V2","weight_bits":"2 MP","activation_bits":"4 MP"}, "75.92 12.24 7.99"),
],
    model="ResNet50",
    benchmark="ImageNet",
    notes="MP retained with the indicated weight and activation widths.")

table(8, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Weight compression","direction":"higher","unit":"×"},
    {"metric":"Size","direction":"lower","unit":"MB"},
], [
    ({"method":"Baseline","weight_bits":"32","activation_bits":"32"}, "77.45 1.00 91.2"),
    ({"method":"IntOnly [16]","weight_bits":"8","activation_bits":"8"}, "75.40 4.00 22.8"),
    ({"method":"RVQ [25]","weight_bits":"3 MP","activation_bits":"3 MP"}, "74.14 10.67 8.55"),
    ({"method":"Direct [9]","weight_bits":"2 MP","activation_bits":"4 MP"}, "69.76 15.88 5.74"),
    ({"method":"HAWQ [9]","weight_bits":"2 MP","activation_bits":"4 MP"}, "75.52 12.04 7.57"),
    ({"method":"HAWQ-V2","weight_bits":"2 MP","activation_bits":"4 MP"}, "75.98 12.04 7.57"),
],
    model="InceptionV3",
    benchmark="ImageNet",
    notes="MP retained with the indicated weight and activation widths.")

table(8, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Weight compression","direction":"higher","unit":"×"},
    {"metric":"Size","direction":"lower","unit":"MB"},
], [
    ({"method":"Baseline","weight_bits":"32","activation_bits":"32"}, "69.38 1.00 10.1"),
    ({"method":"Direct [9]","weight_bits":"3 MP","activation_bits":"8"}, "65.39 9.04 1.12"),
    ({"method":"HAWQ [9]","weight_bits":"3 MP","activation_bits":"8"}, "68.02 9.26 1.09"),
    ({"method":"HAWQ-V2","weight_bits":"3 MP","activation_bits":"8"}, "68.68 9.40 1.07"),
],
    model="SqueezeNext",
    benchmark="ImageNet",
    notes="MP retained with the indicated weight and activation widths.")

table(9, "Table 2", [
    {"metric":"mAP","direction":"higher"},
    {"metric":"Weight compression","direction":"higher","unit":"×"},
    {"metric":"Size","direction":"lower","unit":"MB"},
], [
    ({"method":"Baseline","weight_bits":"32","activation_bits":"32"}, "35.6 1.00 145"),
    ({"method":"Direct","weight_bits":"4","activation_bits":"4"}, "31.5 8.00 18.13"),
    ({"method":"FQN [18]","weight_bits":"4","activation_bits":"4"}, "32.5 8.00 18.13"),
    ({"method":"HAWQ","weight_bits":"3 MP","activation_bits":"4"}, "33.5 8.10 17.90"),
    ({"method":"HAWQ-V2","weight_bits":"3 MP","activation_bits":"4"}, "34.1 8.10 17.90"),
    ({"method":"HAWQ-V2","weight_bits":"3 MP","activation_bits":"4 MP"}, "34.4 8.10 17.90"),
    ({"method":"HAWQ-V2","weight_bits":"3 MP","activation_bits":"6"}, "34.8 8.10 17.90"),
],
    model="RetinaNet-ResNet50",
    benchmark="Microsoft COCO 2017",
    notes="MP retained with the indicated weight and activation widths.")

coverage("Tables 1 and 2 include all models, accuracy, weight compression and size. Activation compression and sensitivity ablation columns are excluded.")
