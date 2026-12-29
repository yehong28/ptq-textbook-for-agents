# 1908.05033  Differentiable Soft Quantization:

table(8, "Table 6", [
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"VGG-Small","method":"FP","weight_bits":"32","activation_bits":"32"}, "91.65"),
    ({"model":"VGG-Small","method":"BNN [16]","weight_bits":"1","activation_bits":"1"}, "89.90"),
    ({"model":"VGG-Small","method":"XNOR [33]","weight_bits":"1","activation_bits":"1"}, "89.80"),
    ({"model":"VGG-Small","method":"Ours","weight_bits":"1","activation_bits":"1"}, "91.72"),
    ({"model":"ResNet-20","method":"FP","weight_bits":"32","activation_bits":"32"}, "90.78"),
    ({"model":"ResNet-20","method":"DoReFa [43]","weight_bits":"1","activation_bits":"1"}, "79.30"),
    ({"model":"ResNet-20","method":"Ours","weight_bits":"1","activation_bits":"1"}, "84.11"),
    ({"model":"ResNet-20","method":"DoReFa [43]","weight_bits":"1","activation_bits":"32"}, "90.00"),
    ({"model":"ResNet-20","method":"LQ-Net [41]","weight_bits":"1","activation_bits":"32"}, "90.10"),
    ({"model":"ResNet-20","method":"Ours","weight_bits":"1","activation_bits":"32"}, "90.24"),
])

table(8, "Table 7", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"ResNet-18","method":"FP","weight_bits":"32","activation_bits":"32"}, "69.90"),
    ({"model":"ResNet-18","method":"BWN [33]","weight_bits":"1","activation_bits":"32"}, "60.80"),
    ({"model":"ResNet-18","method":"HWGQ [5]","weight_bits":"1","activation_bits":"32"}, "61.30"),
    ({"model":"ResNet-18","method":"TWN [23]","weight_bits":"2","activation_bits":"32"}, "61.80"),
    ({"model":"ResNet-18","method":"Ours","weight_bits":"1","activation_bits":"32"}, "63.71"),
    ({"model":"ResNet-18","method":"PACT [7]","weight_bits":"2","activation_bits":"2"}, "64.40"),
    ({"model":"ResNet-18","method":"LQ-Net [41]","weight_bits":"2","activation_bits":"2"}, "64.90"),
    ({"model":"ResNet-18","method":"Ours","weight_bits":"2","activation_bits":"2"}, "65.17"),
    ({"model":"ResNet-18","method":"ABC-Net [25]","weight_bits":"3","activation_bits":"3"}, "61.00"),
    ({"model":"ResNet-18","method":"PACT [7]","weight_bits":"3","activation_bits":"3"}, "68.10"),
    ({"model":"ResNet-18","method":"LQ-Net [41]","weight_bits":"3","activation_bits":"3"}, "68.20"),
    ({"model":"ResNet-18","method":"Ours","weight_bits":"3","activation_bits":"3"}, "68.66"),
    ({"model":"ResNet-18","method":"BCGD [40]","weight_bits":"4","activation_bits":"4","notes":"Marked † in Table 7."}, "67.36"),
    ({"model":"ResNet-18","method":"Ours","weight_bits":"4","activation_bits":"4","notes":"Marked † in Table 7."}, "69.56"),
    ({"model":"ResNet-34","method":"FP","weight_bits":"32","activation_bits":"32"}, "73.80"),
    ({"model":"ResNet-34","method":"LQ-Net [41]","weight_bits":"2","activation_bits":"2"}, "69.80"),
    ({"model":"ResNet-34","method":"Ours","weight_bits":"2","activation_bits":"2"}, "70.02"),
    ({"model":"ResNet-34","method":"ABC-Net [25]","weight_bits":"3","activation_bits":"3"}, "66.70"),
    ({"model":"ResNet-34","method":"LQ-Net [41]","weight_bits":"3","activation_bits":"3"}, "71.90"),
    ({"model":"ResNet-34","method":"Ours","weight_bits":"3","activation_bits":"3"}, "72.54"),
    ({"model":"ResNet-34","method":"BCGD [40]","weight_bits":"4","activation_bits":"4","notes":"Marked † in Table 7."}, "70.81"),
    ({"model":"ResNet-34","method":"Ours","weight_bits":"4","activation_bits":"4","notes":"Marked † in Table 7."}, "72.76"),
    ({"model":"MobileNetV2","method":"FP","weight_bits":"32","activation_bits":"32"}, "71.87"),
    ({"model":"MobileNetV2","method":"PACT [7, 36]","weight_bits":"4","activation_bits":"4"}, "61.40"),
    ({"model":"MobileNetV2","method":"Ours","weight_bits":"4","activation_bits":"4"}, "64.80"),
])

coverage("Tables 6–7 cover CIFAR-10 and ImageNet classification including marked results. Timing and component studies are omitted.")
