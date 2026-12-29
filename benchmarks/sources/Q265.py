# Q265  Heterogeneous Bitwidth Binarization in Convolutional Neural Networks

table(7, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"SQ-BWN (Dong et al., 2017)","model":"AlexNet","format":"full precision / 1-bit","weight_bits":"1","activation_bits":"full precision"}, "51.2 75.1"),
    ({"method":"SQ-TWN (Dong et al., 2017)","model":"AlexNet","format":"full precision / 2-bit","weight_bits":"2","activation_bits":"full precision"}, "55.3 78.6"),
    ({"method":"TWN (our implementation)","model":"AlexNet","format":"full precision / 1-bit","weight_bits":"1","activation_bits":"full precision"}, "48.3 71.4"),
    ({"method":"TWN","model":"AlexNet","format":"full precision / 2-bit","weight_bits":"2","activation_bits":"full precision"}, "54.2 77.9"),
    ({"method":"HBNN (our results)","model":"AlexNet","format":"full precision / 1.4-bit","weight_bits":"1.4","activation_bits":"full precision"}, "55.2 78.4"),
    ({"method":"HBNN","model":"MobileNet","format":"full precision / 1.4-bit","weight_bits":"1.4","activation_bits":"full precision"}, "65.1 87.2"),
    ({"method":"BNN (Courbariaux et al., 2015)","model":"AlexNet","format":"1-bit / 1-bit","weight_bits":"1","activation_bits":"1"}, "27.9 50.4"),
    ({"method":"Xnor-Net (Rastegari et al., 2016)","model":"AlexNet","format":"1-bit / 1-bit","weight_bits":"1","activation_bits":"1"}, "44.2 69.2"),
    ({"method":"DoReFaNet (Zhou et al., 2016)","model":"AlexNet","format":"2-bit / 1-bit","weight_bits":"1","activation_bits":"2"}, "50.7 72.6"),
    ({"method":"QNN (Hubara et al., 2016)","model":"AlexNet","format":"2-bit / 1-bit","weight_bits":"1","activation_bits":"2"}, "51.0 73.7"),
    ({"method":"our implementation","model":"AlexNet","format":"2-bit / 2-bit","weight_bits":"2","activation_bits":"2"}, "52.2 74.5"),
    ({"method":"our implementation","model":"AlexNet","format":"3-bit / 3-bit","weight_bits":"3","activation_bits":"3"}, "54.2 78.1"),
    ({"method":"HBNN","model":"AlexNet","format":"1.4-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"1.4"}, "53.2 77.1"),
    ({"method":"HBNN","model":"AlexNet","format":"1-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"1"}, "49.4 72.1"),
    ({"method":"HBNN","model":"AlexNet","format":"1.4-bit / 1-bit","weight_bits":"1","activation_bits":"1.4"}, "51.5 74.2"),
    ({"method":"HBNN","model":"AlexNet","format":"2-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"2"}, "52.0 74.5"),
    ({"method":"our implementation","model":"MobileNet","format":"1-bit / 1-bit","weight_bits":"1","activation_bits":"1"}, "52.9 75.1"),
    ({"method":"our implementation","model":"MobileNet","format":"2-bit / 1-bit","weight_bits":"1","activation_bits":"2"}, "61.3 80.1"),
    ({"method":"our implementation","model":"MobileNet","format":"2-bit / 2-bit","weight_bits":"2","activation_bits":"2"}, "63.0 81.8"),
    ({"method":"our implementation","model":"MobileNet","format":"3-bit / 3-bit","weight_bits":"3","activation_bits":"3"}, "65.9 86.7"),
    ({"method":"HBNN","model":"MobileNet","format":"1-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"1"}, "60.1 78.7"),
    ({"method":"HBNN","model":"MobileNet","format":"1.4-bit / 1-bit","weight_bits":"1","activation_bits":"1.4"}, "62.0 81.3"),
    ({"method":"HBNN","model":"MobileNet","format":"1.4-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"1.4"}, "64.7 84.9"),
    ({"method":"HBNN","model":"MobileNet","format":"2-bit / 1.4-bit","weight_bits":"1.4","activation_bits":"2"}, "63.6 82.2"),
    ({"method":"Unbinarized (Krizhevsky et al., 2012)","model":"AlexNet","format":"full precision / full precision","weight_bits":"full precision","activation_bits":"full precision"}, "56.5 80.1"),
    ({"method":"Unbinarized (Howard et al., 2017)","model":"MobileNet","format":"full precision / full precision","weight_bits":"full precision","activation_bits":"full precision"}, "68.8 89.0"),
],
    benchmark="ImageNet",
    notes="Format order is inputs / weights.")

coverage("Table 1 includes all 26 accuracy rows and nominal input and weight settings. Hardware implementation metrics are omitted.")
