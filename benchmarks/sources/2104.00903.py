# 2104.00903  Network Quantization with Element-wise Gradient Scaling

table(6, "Table 1", [
    {"weight_bits":"1","activation_bits":"1"},
    {"weight_bits":"1","activation_bits":"2"},
    {"weight_bits":"2","activation_bits":"2"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"4","activation_bits":"4"},
    {"weight_bits":"1","activation_bits":"32"},
    {"weight_bits":"2","activation_bits":"32"},
    {"weight_bits":"32","activation_bits":"32"},
], [
    ({"method":"XNOR [34]"}, "51.2 - - - - 60.8 - 69.3"),
    ({"method":"PACT [7]"}, "- - 64.4 68.1 69.2 - - 70.2"),
    ({"method":"LQ-Net [42]"}, "- 62.6 64.9 68.2 69.3 - 68.0 70.3"),
    ({"method":"QIL [21]"}, "- - 65.7 69.2 70.1 - 68.1 70.2"),
    ({"method":"QuantNet [39]"}, "53.6 63.4 - - - 66.5 69.1 70.3"),
    ({"method":"DSQ [14]","notes":"† denotes quantizing all layers, including first and last."}, "- - 65.2 68.7 69.6 63.7 - 69.9"),
    ({"method":"LSQ [4, 12]"}, "- - 66.7 69.4 70.7 - - 70.1"),
    ({"method":"LSQ+ [4]"}, "- - 66.8 69.3 70.8 - - 70.1"),
    ({"method":"IRNet [33]"}, "- - - - - 66.5 - 69.6"),
    ({"method":"Ours"}, "55.3 64.4 67.0 69.7 70.6 67.3 69.6 69.9"),
],
    model="ResNet-18",
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    split="validation")

table(7, "Table 2", [
    {"weight_bits":"1","activation_bits":"1"},
    {"weight_bits":"1","activation_bits":"2"},
    {"weight_bits":"2","activation_bits":"2"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"4","activation_bits":"4"},
    {"weight_bits":"1","activation_bits":"32"},
    {"weight_bits":"32","activation_bits":"32"},
], [
    ({"method":"LSQ [12]"}, "- - 71.6 73.4 74.1 - 74.1"),
    ({"method":"ABC-Net [26]"}, "52.4 - - 66.7 - - 73.3"),
    ({"method":"LQ-Net [42]"}, "- 66.6 69.8 71.9 - - 73.8"),
    ({"method":"QIL [21]"}, "- - 70.6 73.1 73.7 - 73.7"),
    ({"method":"DSQ [14]","notes":"† denotes quantizing all layers, including first and last."}, "- - 70.0 72.5 72.8 - 73.8"),
    ({"method":"IR-Net [33]"}, "- - - - - 70.4 73.3"),
    ({"method":"Ours"}, "61.5 69.6 71.4 73.3 73.9 72.2 73.3"),
],
    model="ResNet-34",
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    split="validation")

table(7, "Table 3", [
    {"weight_bits":"4","activation_bits":"4"},
    {"weight_bits":"32","activation_bits":"32"},
], [
    ({"method":"PACT [7, 37]"}, "61.4 71.8"),
    ({"method":"DSQ [14]"}, "64.8 71.9"),
    ({"method":"PROFIT [31]","notes":"† denotes quantizing all layers, including first and last."}, "71.6 71.9"),
    ({"method":"Ours","notes":"† denotes quantizing all layers, including first and last."}, "70.3 71.9"),
],
    model="MobileNet-V2",
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    split="validation")

coverage("Tables 1–3 include every reported absolute validation accuracy and corresponding full-precision value. Relative changes and scaling-factor experiments are excluded.")
