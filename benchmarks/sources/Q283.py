# Q283  FleXOR: Trainable Fractional Quantization

table(8, "Table 3", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"Full Precision [10]","effective_bits":"32"}, "69.6 89.2"),
    ({"method":"BWN [20]","effective_bits":"1"}, "60.8 83.0"),
    ({"method":"ABC-Net [18]","effective_bits":"1"}, "62.8 84.4"),
    ({"method":"BinaryRelax [26]","effective_bits":"1"}, "63.2 85.1"),
    ({"method":"DSQ [7]","effective_bits":"1"}, "63.7 -"),
    ({"method":"FleXOR (Nout = 20)","effective_bits":"0.8"}, "63.8 84.8"),
    ({"method":"FleXOR (Nout = 20)","effective_bits":"0.63","mixed_precision":"mixed"}, "63.3 84.5"),
    ({"method":"FleXOR (Nout = 20)","effective_bits":"0.6"}, "62.0 83.7"),
],
    model="ResNet-18",
    benchmark="ImageNet")

coverage("Table 3 includes top-1 and top-5 accuracies for ImageNet. Storage ratios, CIFAR and layer-allocation studies remain outside this extraction.")
