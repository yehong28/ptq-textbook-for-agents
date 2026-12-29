# 1810.01875  Preprint

table(7, "Table 1", [
    {"model":"LeNet5-Caffe","benchmark":"MNIST"},
    {"model":"VGG-7","benchmark":"CIFAR-10"},
], [
    ({"method":"Original","weight_bits":"32","activation_bits":"32"}, "0.64 6.95"),
    ({"method":"SR+DR","weight_bits":"8","activation_bits":"8"}, "0.58 7.06"),
    ({"method":"SR+DR","weight_bits":"4","activation_bits":"4"}, "0.66 -"),
    ({"method":"SR+DR","weight_bits":"2","activation_bits":"2"}, "1.03 -"),
    ({"method":"Deep Comp. (Han et al., 2015)","weight_bits":"(5-8)","activation_bits":"32"}, "0.74 -"),
    ({"method":"TWN (Li et al., 2016)","weight_bits":"2","activation_bits":"32","notes":"MNIST footnote a indicates batch normalization after convolution."}, "0.65 7.44"),
    ({"method":"BWN (Rastegari et al., 2016)","weight_bits":"1","activation_bits":"32"}, "- 9.88"),
    ({"method":"XNOR-net (Rastegari et al., 2016)","weight_bits":"1","activation_bits":"1"}, "- 10.17"),
    ({"method":"SWS (Ullrich et al., 2017)","weight_bits":"3","activation_bits":"32"}, "0.97 -"),
    ({"method":"Bayesian Comp. (Louizos et al., 2017a)","weight_bits":"(7-18)","activation_bits":"32"}, "1.00 -"),
    ({"method":"VNQ (Achterhold et al., 2018)","weight_bits":"2","activation_bits":"32"}, "0.73 -"),
    ({"method":"WAGE (Wu et al., 2018)","weight_bits":"2","activation_bits":"8"}, "0.40 6.78"),
    ({"method":"LR Net (Shayer et al., 2018)b","weight_bits":"1","activation_bits":"32","notes":"MNIST footnote a indicates batch normalization after convolution."}, "0.53 6.82"),
    ({"method":"LR Net (Shayer et al., 2018)b","weight_bits":"2","activation_bits":"32","notes":"MNIST footnote a indicates batch normalization after convolution."}, "0.50 6.74"),
    ({"method":"RQ (ours)","weight_bits":"8","activation_bits":"8"}, "0.55 6.70"),
    ({"method":"RQ (ours)","weight_bits":"4","activation_bits":"4"}, "0.58 8.43"),
    ({"method":"RQ (ours)","weight_bits":"2","activation_bits":"2"}, "0.76 11.75"),
    ({"method":"RQ ST (ours)","weight_bits":"8","activation_bits":"8"}, "0.56 6.72"),
    ({"method":"RQ ST (ours)","weight_bits":"4","activation_bits":"4"}, "0.61 7.96"),
    ({"method":"RQ ST (ours)","weight_bits":"2","activation_bits":"2"}, "0.63 9.08"),
],
    metric="Test error",
    direction="lower",
    unit="%")

coverage("Table 1 includes both test-error columns and all bit settings. ImageNet and other experiments are omitted.")
