# 1905.03696  HAWQ: Hessian AWare Quantization of Neural

table(5, "Table I", [
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"ResNet20","method":"Baseline","weight_bits":"32","activation_bits":"32","notes":"Weight compression 1.00×. MP denotes mixed precision."}, "92.37"),
    ({"model":"ResNet20","method":"Dorefa [43]","weight_bits":"2","activation_bits":"2","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "88.20"),
    ({"model":"ResNet20","method":"Dorefa [43]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "89.90"),
    ({"model":"ResNet20","method":"PACT [2]","weight_bits":"2","activation_bits":"2","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "89.70"),
    ({"model":"ResNet20","method":"PACT [2]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "91.10"),
    ({"model":"ResNet20","method":"LQ-Nets [40]","weight_bits":"2","activation_bits":"2","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "90.20"),
    ({"model":"ResNet20","method":"LQ-Nets [40]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "91.60"),
    ({"model":"ResNet20","method":"LQ-Nets [40]","weight_bits":"2","activation_bits":"32","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "91.80"),
    ({"model":"ResNet20","method":"LQ-Nets [40]","weight_bits":"3","activation_bits":"32","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "92.00"),
    ({"model":"ResNet20","method":"DNAS [36]","weight_bits":"1 MP","activation_bits":"32","notes":"Weight compression 16.60×. MP denotes mixed precision."}, "92.00"),
    ({"model":"ResNet20","method":"DNAS [36]","weight_bits":"1 MP","activation_bits":"32","notes":"Weight compression 11.60×. MP denotes mixed precision."}, "92.72"),
    ({"model":"ResNet20","method":"Direct","weight_bits":"2 MP","activation_bits":"4","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "90.34"),
    ({"model":"ResNet20","method":"HAWQ","weight_bits":"2 MP","activation_bits":"4","notes":"Weight compression 13.11×. MP denotes mixed precision."}, "92.22"),
])

table(6, "Table II", [
    {"benchmark":"ImageNet","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Inception-V3","method":"Baseline","weight_bits":"32","activation_bits":"32","notes":"Weight compression 1.00×. MP denotes mixed precision."}, "77.45"),
    ({"model":"Inception-V3","method":"Integer-Only [16]","weight_bits":"8","activation_bits":"8","notes":"Weight compression 4.00×. MP denotes mixed precision."}, "75.40"),
    ({"model":"Inception-V3","method":"Integer-Only [16]","weight_bits":"7","activation_bits":"7","notes":"Weight compression 4.57×. MP denotes mixed precision."}, "75.00"),
    ({"model":"Inception-V3","method":"RVQuant [26]","weight_bits":"3 MP","activation_bits":"3 MP","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "74.14"),
    ({"model":"Inception-V3","method":"Direct","weight_bits":"2 MP","activation_bits":"4 MP","notes":"Weight compression 15.88×. MP denotes mixed precision."}, "69.76"),
    ({"model":"Inception-V3","method":"HAWQ","weight_bits":"2 MP","activation_bits":"4 MP","notes":"Weight compression 12.04×. MP denotes mixed precision."}, "75.52"),
])

table(6, "Table III", [
    {"benchmark":"ImageNet","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"ResNet50","method":"Baseline","weight_bits":"32","activation_bits":"32","notes":"Weight compression 1.00×. MP denotes mixed precision."}, "77.39"),
    ({"model":"ResNet50","method":"Dorefa [43]","weight_bits":"2","activation_bits":"2","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "67.10"),
    ({"model":"ResNet50","method":"Dorefa [43]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "69.90"),
    ({"model":"ResNet50","method":"PACT [2]","weight_bits":"2","activation_bits":"2","notes":"Weight compression 16.00×. MP denotes mixed precision."}, "72.20"),
    ({"model":"ResNet50","method":"PACT [2]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "75.30"),
    ({"model":"ResNet50","method":"LQ-Nets [40]","weight_bits":"3","activation_bits":"3","notes":"Weight compression 10.67×. MP denotes mixed precision."}, "74.20"),
    ({"model":"ResNet50","method":"Deep Comp. [8]","weight_bits":"3","activation_bits":"MP","notes":"Weight compression 10.41×. MP denotes mixed precision."}, "75.10"),
    ({"model":"ResNet50","method":"HAQ [35]","weight_bits":"MP","activation_bits":"MP","notes":"Weight compression 10.57×. MP denotes mixed precision."}, "75.30"),
    ({"model":"ResNet50","method":"HAWQ","weight_bits":"2 MP","activation_bits":"4 MP","notes":"Weight compression 12.28×. MP denotes mixed precision."}, "75.48"),
])

table(6, "Table IV", [
    {"benchmark":"ImageNet","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"SqueezeNext","method":"Baseline","weight_bits":"32","activation_bits":"32","notes":"Weight compression 1.00×. MP denotes mixed precision."}, "69.38"),
    ({"model":"ResNet18","method":"ResNet18 [27]","weight_bits":"32","activation_bits":"32","notes":"Weight compression 1.00×. MP denotes mixed precision."}, "69.76"),
    ({"model":"SqueezeNext","method":"HAWQ","weight_bits":"8","activation_bits":"8","notes":"Weight compression 4.00×. MP denotes mixed precision."}, "69.34"),
    ({"model":"SqueezeNext","method":"Direct","weight_bits":"3 MP","activation_bits":"8","notes":"Weight compression 9.04×. MP denotes mixed precision."}, "65.39"),
    ({"model":"SqueezeNext","method":"HAWQ","weight_bits":"3 MP","activation_bits":"8","notes":"Weight compression 9.25×. MP denotes mixed precision."}, "68.02"),
])

coverage("Tables I–IV include classification scores. The mixed-precision notation is retained and weight compression distinguishes the two DNAS configurations. Size and ablation measurements are omitted.")
