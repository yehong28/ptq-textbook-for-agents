# 1807.10029  LQ-Nets: Learned Quantization for Highly

table(11, "Table 3", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"Uniform–DoReFa-Net [53]","weight_bits":"1","activation_bits":"4"}, "59.2 -"),
    ({"method":"Half-wave Gaussian–HWGQ [3]","weight_bits":"1","activation_bits":"2"}, "59.6 82.2"),
    ({"method":"Ours","weight_bits":"1","activation_bits":"2"}, "62.6 84.3"),
],
    model="ResNet-18",
    benchmark="ImageNet")

coverage("Table 3 includes all ImageNet top-1 and top-5 comparisons. Optimization settings, iteration sweeps and remaining experiments are omitted.")
