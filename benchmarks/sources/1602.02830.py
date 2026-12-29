# 1602.02830  Binarized Neural Networks: Training Neural Networks with Weights and

table(5, "Table 1", [
    {"benchmark":"MNIST","model":"MLP"},
    {"benchmark":"SVHN","model":"ConvNet"},
    {"benchmark":"CIFAR-10","model":"ConvNet","protocol":"Without data augmentation"},
], [
    ({"method":"BNN (Torch7)"}, "1.40 2.53 10.15"),
    ({"method":"BNN (Theano)"}, "0.96 2.80 11.40"),
    ({"method":"Committee Machines’ Array (Baldassi et al., 2015)"}, "1.35 - -"),
    ({"method":"BinaryConnect (Courbariaux et al., 2015)"}, "1.29±0.08 2.30 9.90"),
    ({"method":"EBP (Cheng et al., 2015)"}, "2.2±0.1 - -"),
    ({"method":"Bitwise DNNs (Kim & Smaragdis, 2016)"}, "1.33 - -"),
    ({"method":"(Hwang & Sung, 2014)"}, "1.45 - -"),
    ({"method":"Maxout Networks (Goodfellow et al.)"}, "0.94 2.47 11.68"),
    ({"method":"Network in Network (Lin et al.)"}, "- 2.35 10.41"),
    ({"method":"Gated pooling (Lee et al., 2015)"}, "- 1.69 7.62"),
],
    metric="Test error",
    direction="lower",
    unit="%")

coverage("Table 1 includes all reported classification errors and comparator rows. Model labels denote architecture families only. Energy estimates and plots are excluded.")
