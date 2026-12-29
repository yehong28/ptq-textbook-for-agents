# 2306.04879  Augmenting Hessians with Inter-Layer Dependencies

table(7, "Table 1", [
    {"metric":"Absolute accuracy","direction":"higher","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Latency","direction":"lower","unit":"ms"},
], [
    ({"model":"ResNet50","method":"Baseline (ours)","weight_bits":"16","activation_bits":"16"}, "77.60 51.00 5.20"),
    ({"model":"ResNet50","method":"MrBiQ [16]","weight_bits":"4","activation_bits":"4†"}, "75.17 13.78 2.70"),
    ({"model":"ResNet50","method":"ZeroQ [5]","weight_bits":"MP","activation_bits":"8"}, "76.08 12.73 3.82"),
    ({"model":"ResNet50","method":"QDrop [45]","weight_bits":"4","activation_bits":"4†"}, "75.45 13.78 2.70"),
    ({"model":"ResNet50","method":"LAPQ [27]","weight_bits":"8","activation_bits":"4"}, "74.80 25.50 3.82"),
    ({"model":"ResNet50","method":"AdaQuant‡ [15]","weight_bits":"MP","activation_bits":"MP"}, "75.90 24.32 3.79"),
    ({"model":"ResNet50","method":"AdaRound [26]","weight_bits":"4","activation_bits":"8"}, "75.01 25.50 3.82"),
    ({"model":"ResNet50","method":"HAWQV3 [48]","weight_bits":"MP","activation_bits":"MP"}, "76.73 18.70 3.28"),
    ({"model":"ResNet50","method":"BSQ [47]","weight_bits":"MP","activation_bits":"4†"}, "75.29 - 2.70"),
    ({"model":"ResNet50","method":"OBQ [9]","weight_bits":"4","activation_bits":"4"}, "75.72 12.75 2.68"),
    ({"model":"ResNet50","method":"PTQMP [31]","weight_bits":"MP","activation_bits":"MP"}, "75.95 25.50 3.82"),
    ({"model":"ResNet50","method":"SQuant [11]","weight_bits":"8","activation_bits":"8"}, "77.66 25.50 3.82"),
    ({"model":"ResNet50","method":"Hessian 99%","weight_bits":"MP","activation_bits":"MP"}, "77.13 21.54 3.75"),
    ({"model":"ResNet50","method":"AugHessian 99%","weight_bits":"MP","activation_bits":"MP"}, "77.19 23.68 3.58"),
    ({"model":"ResNet50","method":"Hessian 99.9%","weight_bits":"MP","activation_bits":"MP"}, "77.26 25.52 3.85"),
    ({"model":"ResNet50","method":"AugHessian 99.9%","weight_bits":"MP","activation_bits":"MP"}, "77.57 25.52 3.85"),
],
    benchmark="ImageNet")

table(8, "Table 2", [
    {"metric":"Absolute accuracy","direction":"higher","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Latency","direction":"lower","unit":"ms"},
], [
    ({"model":"MobileNetV2","method":"Baseline (ours)","weight_bits":"16","activation_bits":"16"}, "71.52 6.94 3.97"),
    ({"model":"MobileNetV2","method":"LAPQ [27]","weight_bits":"4","activation_bits":"32"}, "65.10 1.73 3.97"),
    ({"model":"MobileNetV2","method":"BRECQ [22]","weight_bits":"4","activation_bits":"4‡"}, "66.57 2.38 2.55"),
    ({"model":"MobileNetV2","method":"QDrop [45]","weight_bits":"4","activation_bits":"4†"}, "68.84 2.38 2.55"),
    ({"model":"MobileNetV2","method":"ZeroQ [5]","weight_bits":"MP","activation_bits":"8"}, "69.44 0.87 3.02"),
    ({"model":"MobileNetV2","method":"MrBiQ [16]","weight_bits":"4","activation_bits":"4†"}, "68.97 2.38 2.55"),
    ({"model":"MobileNetV2","method":"NWQ [53]","weight_bits":"4","activation_bits":"4†"}, "69.60 2.38 2.55"),
    ({"model":"MobileNetV2","method":"AdaQuant‡ [15]","weight_bits":"MP","activation_bits":"MP"}, "70.22 5.09 3.18"),
    ({"model":"MobileNetV2","method":"AdaRound [26]","weight_bits":"4","activation_bits":"8"}, "69.25 1.73 3.02"),
    ({"model":"MobileNetV2","method":"DFQ [25]","weight_bits":"8","activation_bits":"8"}, "71.20 3.47 3.02"),
    ({"model":"MobileNetV2","method":"PTQMP [31]","weight_bits":"MP","activation_bits":"MP"}, "70.68 3.47 3.02"),
    ({"model":"MobileNetV2","method":"PTQ-MP [23]","weight_bits":"8","activation_bits":"8"}, "70.70 3.47 3.02"),
    ({"model":"MobileNetV2","method":"Hessian 99%","weight_bits":"MP","activation_bits":"MP"}, "71.01 3.47 3.12"),
    ({"model":"MobileNetV2","method":"AugHessian 99%","weight_bits":"MP","activation_bits":"MP"}, "71.25 4.75 3.09"),
    ({"model":"MobileNetV2","method":"Hessian 99.9%","weight_bits":"MP","activation_bits":"MP"}, "71.20 3.49 3.32"),
    ({"model":"MobileNetV2","method":"AugHessian 99.9%","weight_bits":"MP","activation_bits":"MP"}, "71.34 4.75 3.11"),
],
    benchmark="ImageNet")

table(8, "Table 3", [
    {"metric":"Absolute accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"Baseline (ours)","format":"W/A/E 8 8 8"}, "90.25"),
    ({"method":"QDrop [45]","format":"W/A/E 4 8 4"}, "77.26"),
    ({"method":"QBert [40]","format":"W/A/E 8 8 8"}, "86.95"),
    ({"method":"MREM-P [1]","format":"W/A/E 8 8 8"}, "87.30"),
    ({"method":"BRECQ [22]","format":"W/A/E 8 8 8"}, "87.41"),
    ({"method":"Q8Bert [50]","format":"W/A/E 8 8 8"}, "87.74"),
    ({"method":"MrBiQ [16]","format":"W/A/E 8 8 8"}, "87.69"),
    ({"method":"AdaQuant‡ [15]","format":"W/A/E 4 8 8"}, "88.70"),
    ({"method":"Hessian 99%","format":"W/A/E MP MP MP"}, "88.94"),
    ({"method":"AugHessian 99%","format":"W/A/E MP MP MP"}, "89.56"),
    ({"method":"Hessian 99.9%","format":"W/A/E MP MP MP"}, "90.24"),
    ({"method":"AugHessian 99.9%","format":"W/A/E MP MP MP"}, "90.22"),
    ({"method":"Hessian 99.99%","format":"W/A/E MP MP MP"}, "90.29"),
    ({"method":"AugHessian 99.99%","format":"W/A/E MP MP MP"}, "90.24"),
],
    benchmark="SQuAD",
    model="BERT")

coverage("Tables 1–3 include absolute performance across all three architectures and the size and latency columns for vision networks. Relative figures and other diagnostics are excluded.")
