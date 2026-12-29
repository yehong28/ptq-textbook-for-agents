# Q302  S$^3$: Sign-Sparse-Shift Reparametrization for Effective Training of Low-bit Shift Networks

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"FP32","format":"32 bits","training":"Random"}, "69.6 89.2"),
    ({"method":"TTQ","format":"2 bits","training":"Pre-trained"}, "66.6 87.2"),
    ({"method":"Lq-Net [29]","format":"2 bits","training":"Random"}, "68.0 88.0"),
    ({"method":"Lq-Net [29]","format":"3 bits","training":"Random"}, "69.3 88.8"),
    ({"method":"Lq-Net [29]","format":"4 bits","training":"Random"}, "70.0 89.1"),
    ({"method":"BWN [22]","format":"1 bits","training":"Random"}, "60.8 83.0"),
    ({"method":"HWGQ [4]","format":"1 bits","training":"Random"}, "61.3 83.2"),
    ({"method":"BWHN [14]","format":"1 bits","training":"Random"}, "64.3 85.9"),
    ({"method":"IR-net [21]","format":"1 bits","training":"Random"}, "66.5 86.8"),
    ({"method":"TWN [15]","format":"2 bits","training":"Random"}, "61.8 84.2"),
    ({"method":"LR-net [23]","format":"2 bits","training":"Random"}, "63.5 84.8"),
    ({"method":"SQ-TWN [8]","format":"2 bits","training":"Random"}, "63.8 85.7"),
    ({"method":"INQ [30]","format":"2 bits","training":"Pre-trained"}, "66.02 87.13"),
    ({"method":"Ours","format":"2 bits","training":"Random"}, "66.37 87.18"),
    ({"method":"INQ [30]","format":"3 bits","training":"Pre-trained"}, "68.08 88.36"),
    ({"method":"INQ [30]","format":"4 bits","training":"Pre-trained"}, "68.89 89.01"),
    ({"method":"INQ [30]","format":"5 bits","training":"Pre-trained"}, "68.98 89.10"),
    ({"method":"DeepShift [9]","format":"6 bits","training":"Random"}, "65.63 86.33"),
    ({"method":"DeepShift [9]","format":"6 bits","training":"Pre-trained"}, "68.32 88.41"),
    ({"method":"Ours","format":"3 bits","training":"Random"}, "69.82 89.23"),
    ({"method":"Ours","format":"4 bits","training":"Random"}, "70.47 89.93"),
],
    model="ResNet-18",
    benchmark="ImageNet")

table(7, "Table 2", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Second accuracy column (also labeled Top-1)","direction":"higher","unit":"%"},
], [
    ({"method":"FP32","format":"32 bits","training":"Random"}, "76.00 93.00"),
    ({"method":"INQ [30]","format":"5 bits","training":"Pre-trained"}, "74.81 92.45"),
    ({"method":"DeepShift [9]","format":"6 bits","training":"Pre-trained"}, "75.29 92.55"),
    ({"method":"Ours","format":"3 bits","training":"Random"}, "75.75 92.80"),
],
    model="ResNet-50",
    benchmark="ImageNet")

coverage("Both main ImageNet comparisons included. Table 2 repeats the Top-1 header, so the second score is distinguished by column. Training ablations are excluded.")
