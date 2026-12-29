# Q273  Focused Quantization for Sparse CNNs

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-1 delta","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 delta","direction":"higher","unit":"%"},
    {"metric":"Sparsity","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Compression ratio","direction":"higher","unit":"×"},
], [
    ({"method":"Dense","weight_bits":"32"}, "68.94 — 88.67 — 0.00 46.76 —"),
    ({"method":"Pruned"}, "69.24 0.30 89.05 0.38 74.86 8.31 5.69"),
    ({"method":"Focused compression","weight_bits":"5"}, "68.36 -0.58 88.45 -0.22 74.86 2.86 16.33"),
    ({"method":"Focused compression","weight_bits":"7"}, "68.57 -0.37 88.53 -0.14 74.86 2.94 15.92"),
],
    model="ResNet-18",
    benchmark="ImageNet")

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-1 delta","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 delta","direction":"higher","unit":"%"},
    {"metric":"Sparsity","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Compression ratio","direction":"higher","unit":"×"},
], [
    ({"method":"Dense","weight_bits":"32"}, "75.58 — 92.83 — 0.00 93.82 —"),
    ({"method":"Pruned"}, "75.10 -0.48 92.58 -0.25 82.70 11.76 7.98"),
    ({"method":"Focused compression","weight_bits":"5"}, "74.86 -0.72 92.59 -0.24 82.70 5.19 18.08"),
    ({"method":"Focused compression","weight_bits":"7"}, "74.99 -0.59 92.59 -0.24 82.70 5.22 17.98"),
],
    model="ResNet-50",
    benchmark="ImageNet")

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-1 delta","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 delta","direction":"higher","unit":"%"},
    {"metric":"Sparsity","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Compression ratio","direction":"higher","unit":"×"},
], [
    ({"method":"Dense","weight_bits":"32"}, "70.77 — 89.48 — 0.00 16.84 —"),
    ({"method":"Pruned"}, "70.03 -0.74 89.13 -0.35 33.80 6.89 2.44"),
    ({"method":"Focused compression","weight_bits":"7"}, "69.13 -1.64 88.61 -0.87 33.80 2.13 7.90"),
],
    model="MobileNet-V1",
    benchmark="ImageNet")

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-1 delta","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 delta","direction":"higher","unit":"%"},
    {"metric":"Sparsity","unit":"%"},
    {"metric":"Size","direction":"lower","unit":"MB"},
    {"metric":"Compression ratio","direction":"higher","unit":"×"},
], [
    ({"method":"Dense","weight_bits":"32"}, "71.65 — 90.44 — 0.00 13.88 —"),
    ({"method":"Pruned"}, "71.24 -0.41 90.31 -0.13 31.74 5.64 2.46"),
    ({"method":"Focused compression","weight_bits":"7"}, "70.05 -1.60 89.55 -0.89 31.74 1.71 8.14"),
],
    model="MobileNet-V2",
    benchmark="ImageNet")

table(7, "Table 2", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"TTQ [27]","model":"ResNet-18"}, "66.00 87.10"),
    ({"method":"INQ (2 bits) [26]","model":"ResNet-18"}, "66.60 87.20"),
    ({"method":"INQ (3 bits) [26]","model":"ResNet-18"}, "68.08 88.36"),
    ({"method":"ADMM (2 bits) [14]","model":"ResNet-18"}, "67.0 87.5"),
    ({"method":"ADMM (3 bits) [14]","model":"ResNet-18"}, "68.0 88.3"),
    ({"method":"ABC-Net (5 bases, or 5 bits) [15]","model":"ResNet-18"}, "67.30 87.90"),
    ({"method":"LQ-Net (preact, 2 bits) [23]","model":"ResNet-18"}, "68.00 88.00"),
    ({"method":"D&Q (large) [20]","model":"ResNet-18"}, "73.10 91.17"),
    ({"method":"Coreset [3]","model":"ResNet-18"}, "68.00 —"),
    ({"method":"Focused compression (5 bits, sparse)","model":"ResNet-18"}, "68.36 88.45"),
    ({"method":"INQ (5 bits) [26]","model":"ResNet-50"}, "74.81 92.45"),
    ({"method":"ADMM (3 bits) [14]","model":"ResNet-50"}, "74.0 91.6"),
    ({"method":"ThiNet [17]","model":"ResNet-50"}, "72.04 90.67"),
    ({"method":"Clip-Q [22]","model":"ResNet-50"}, "73.70 —"),
    ({"method":"Coreset [3]","model":"ResNet-50"}, "74.00 —"),
    ({"method":"Focused compression (5 bits, sparse)","model":"ResNet-50"}, "74.86 92.59"),
],
    benchmark="ImageNet")

coverage("Table 1 includes accuracy and resources. Table 2 includes top-1 and top-5 accuracy. Other resource estimates and appendix panels are omitted.")
