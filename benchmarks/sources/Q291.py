# Q291  Bayesian Bits: Unifying Quantization and Pruning

table(7, "Table 1", [
    {"model":"LeNet-5","benchmark":"MNIST","metric":"Accuracy","direction":"higher","unit":"%"},
    {"model":"LeNet-5","benchmark":"MNIST","metric":"Relative GBOPs","direction":"lower","unit":"%"},
    {"model":"VGG-7","benchmark":"CIFAR10","metric":"Accuracy","direction":"higher","unit":"%"},
    {"model":"VGG-7","benchmark":"CIFAR10","metric":"Relative GBOPs","direction":"lower","unit":"%"},
], [
    ({"method":"FP32","format":"32/32","weight_bits":"32","activation_bits":"32"}, "99.36 100 93.05 100"),
    ({"method":"TWN","format":"2/32","weight_bits":"2","activation_bits":"32"}, "99.35 5.74 92.56 6.22"),
    ({"method":"LR-Net","format":"1/32","weight_bits":"1","activation_bits":"32"}, "99.47 2.99 93.18 3.11"),
    ({"method":"RQ","format":"8/8","weight_bits":"8","activation_bits":"8"}, "- - 93.80 6.25"),
    ({"method":"RQ","format":"4/4","weight_bits":"4","activation_bits":"4"}, "- - 92.04 1.56"),
    ({"method":"RQ","format":"2/8","weight_bits":"2","activation_bits":"8"}, "99.37 0.52 - -"),
    ({"method":"WAGE","format":"2/8","weight_bits":"2","activation_bits":"8"}, "99.60 1.56 93.22 1.56"),
    ({"method":"DQ*","format":"Mixed"}, "- - 91.59 0.48"),
    ({"method":"DQ - restricted*","format":"Mixed"}, "- - 91.59 0.54"),
    ({"method":"Bayesian Bits µ = 0.01","format":"Mixed"}, "99.30±0.03 0.36±0.01 93.23±0.10 0.51±0.03"),
    ({"method":"Bayesian Bits µ = 0.1","format":"Mixed"}, "- - 91.96±0.04 0.29±0.00"),
],
    split="test",
    notes="Mean and standard error over three runs where given. * indicates results run by the authors.")

coverage("Table 1 includes test accuracy and relative GBOPs. Figure and appendix results are outside the extraction.")
