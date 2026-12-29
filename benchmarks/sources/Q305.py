# Q305  Post-Training Quantization for Vision Transformer

table(8, "Table 1", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
], [
    ({"benchmark":"CIFAR-10","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "344 98.13"),
    ({"benchmark":"CIFAR-10","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "64.5 93.48"),
    ({"benchmark":"CIFAR-10","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "64.6 96.83"),
    ({"benchmark":"CIFAR-10","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "86.2 95.72"),
    ({"benchmark":"CIFAR-10","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "86.0 97.79"),
    ({"benchmark":"CIFAR-100","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "344 87.13"),
    ({"benchmark":"CIFAR-100","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "64.5 80.56"),
    ({"benchmark":"CIFAR-100","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "64.4 83.99"),
    ({"benchmark":"CIFAR-100","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "86.2 83.28"),
    ({"benchmark":"CIFAR-100","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "86.5 85.76"),
    ({"benchmark":"ImageNet","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "344 77.91"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "64.5 71.58"),
    ({"benchmark":"ImageNet","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "64.8 75.26"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "86.2 74.10"),
    ({"benchmark":"ImageNet","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "86.5 76.98"),
],
    model="ViT-B")

table(8, "Table 1", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
], [
    ({"benchmark":"CIFAR-10","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "1228 97.86"),
    ({"benchmark":"CIFAR-10","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "230.2 93.27"),
    ({"benchmark":"CIFAR-10","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "232 96.09"),
    ({"benchmark":"CIFAR-10","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "307 94.19"),
    ({"benchmark":"CIFAR-10","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "305.8 97.90"),
    ({"benchmark":"CIFAR-100","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "1228 86.35"),
    ({"benchmark":"CIFAR-100","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "230.2 80.54"),
    ({"benchmark":"CIFAR-100","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "231 83.69"),
    ({"benchmark":"CIFAR-100","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "307 83.01"),
    ({"benchmark":"CIFAR-100","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "307.8 85.83"),
    ({"benchmark":"ImageNet","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "1228 76.53"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Percentile"}, "230.2 71.48"),
    ({"benchmark":"ImageNet","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "231.6 75.46"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Percentile"}, "307 75.17"),
    ({"benchmark":"ImageNet","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "306.4 76.41"),
],
    model="ViT-L")

table(8, "Table 1", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
], [
    ({"benchmark":"ImageNet","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "88 79.8"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Percentile [18]"}, "16.5 70.49"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"EasyQuant [30]"}, "16.5 73.26"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Bit-Split [28]"}, "16.5 74.04"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Ours"}, "16.5 74.58"),
    ({"benchmark":"ImageNet","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "16.6 75.10"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Percentile [18]"}, "22.0 73.98"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"EasyQuant [30]"}, "22.0 76.59"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Bit-Split [28]"}, "22.0 77.06"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Ours"}, "22.0 77.47"),
    ({"benchmark":"ImageNet","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "22.2 78.09"),
],
    model="DeiT-S")

table(8, "Table 1", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
], [
    ({"benchmark":"ImageNet","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "344 81.8"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Percentile [18]"}, "64.5 73.99"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"EasyQuant [30]"}, "64.5 75.86"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Bit-Split [28]"}, "64.5 76.39"),
    ({"benchmark":"ImageNet","weight_bits":"4 MP","activation_bits":"4 MP","method":"Ours"}, "43.6 75.94"),
    ({"benchmark":"ImageNet","weight_bits":"6","activation_bits":"6","method":"Ours"}, "64.5 77.02"),
    ({"benchmark":"ImageNet","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "64.3 77.47"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Percentile [18]"}, "86.0 75.21"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"EasyQuant [30]"}, "86.0 79.36"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Bit-Split [28]"}, "86.0 79.42"),
    ({"benchmark":"ImageNet","weight_bits":"8","activation_bits":"8","method":"Ours"}, "86.0 80.48"),
    ({"benchmark":"ImageNet","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "86.8 81.29"),
],
    model="DeiT-B")

table(9, "Table 2", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"mAP","direction":"higher"},
], [
    ({"benchmark":"COCO2017","weight_bits":"32","activation_bits":"32","method":"Baseline"}, "164 42.0"),
    ({"benchmark":"COCO2017","weight_bits":"6","activation_bits":"6","method":"Percentile [18]"}, "30.75 37.5"),
    ({"benchmark":"COCO2017","weight_bits":"6","activation_bits":"6","method":"EasyQuant [30]"}, "30.75 39.0"),
    ({"benchmark":"COCO2017","weight_bits":"6","activation_bits":"6","method":"Bit-Split [28]"}, "30.75 38.9"),
    ({"benchmark":"COCO2017","weight_bits":"6","activation_bits":"6","method":"Ours"}, "30.75 40.1"),
    ({"benchmark":"COCO2017","weight_bits":"6 MP","activation_bits":"6 MP","method":"Ours"}, "30.98 40.5"),
    ({"benchmark":"COCO2017","weight_bits":"8","activation_bits":"8","method":"Percentile [18]"}, "41.00 38.6"),
    ({"benchmark":"COCO2017","weight_bits":"8","activation_bits":"8","method":"EasyQuant [30]"}, "41.00 40.4"),
    ({"benchmark":"COCO2017","weight_bits":"8","activation_bits":"8","method":"Bit-Split [28]"}, "41.00 40.6"),
    ({"benchmark":"COCO2017","weight_bits":"8","activation_bits":"8","method":"Ours"}, "41.00 41.2"),
    ({"benchmark":"COCO2017","weight_bits":"8 MP","activation_bits":"8 MP","method":"Ours"}, "41.64 41.7"),
],
    model="DETR")

coverage("Tables 1 and 2 include classification and detection scores with model size and mixed-precision labels. Ablations and supplementary tables are excluded.")
