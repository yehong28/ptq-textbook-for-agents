# 2203.11086  Overcoming Oscillations in Quantization-Aware Training

table(8, "Table 6", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","split":"validation"},
], [
    ({"method":"Full-precision","weight_bits":"32","activation_bits":"32"}, "71.7"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"4","activation_bits":"4"}, "69.5"),
    ({"method":"PACT (Choi et al., 2018)","weight_bits":"4","activation_bits":"4"}, "61.4"),
    ({"method":"DSQ (Gong et al., 2019)","weight_bits":"4","activation_bits":"4"}, "64.8"),
    ({"method":"EWGS (J. Lee, 2021)","weight_bits":"4","activation_bits":"4"}, "70.3"),
    ({"method":"LSQ + BR (Han et al., 2021)","weight_bits":"4","activation_bits":"4"}, "70.4"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"4","activation_bits":"4"}, "70.5"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"4","activation_bits":"4"}, "70.6"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"3","activation_bits":"3"}, "65.3"),
    ({"method":"LSQ + BR (Han et al., 2021)","weight_bits":"3","activation_bits":"3"}, "67.4"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"3","activation_bits":"3"}, "67.8"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"3","activation_bits":"3"}, "67.6"),
],
    model="MobileNetV2")

table(8, "Table 7", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","split":"validation"},
], [
    ({"method":"Full-precision","weight_bits":"32","activation_bits":"32"}, "65.1"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"4","activation_bits":"4"}, "61.0"),
    ({"method":"LSQ + BR (Han et al., 2021)","weight_bits":"4","activation_bits":"4"}, "61.5"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"4","activation_bits":"4"}, "63.7"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"4","activation_bits":"4"}, "63.6"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"3","activation_bits":"3"}, "52.0"),
    ({"method":"LSQ + BR (Han et al., 2021)","weight_bits":"3","activation_bits":"3"}, "56.0"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"3","activation_bits":"3"}, "59.0"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"3","activation_bits":"3"}, "58.9"),
],
    model="MobileNetV3-Small")

table(8, "Table 8", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher","split":"validation"},
], [
    ({"method":"Full-precision","weight_bits":"32","activation_bits":"32"}, "75.4"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"4","activation_bits":"4"}, "72.3"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"4","activation_bits":"4"}, "73.5"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"4","activation_bits":"4"}, "73.5"),
    ({"method":"LSQ* (Esser et al., 2020)","weight_bits":"3","activation_bits":"3"}, "69.7"),
    ({"method":"LSQ + Dampen (ours)","weight_bits":"3","activation_bits":"3"}, "71.1"),
    ({"method":"LSQ + Freeze (ours)","weight_bits":"3","activation_bits":"3"}, "71.0"),
],
    model="EfficientNet-lite")

coverage("Tables 6–8 include all validation accuracies. Relative changes, oscillation analysis and other sensitivity panels are omitted.")
