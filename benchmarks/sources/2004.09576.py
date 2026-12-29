# 2004.09576  LSQ+: Improving low-bit quantization through learnable offsets and better

table(5, "Table 2", [
    {},
], [
    ({"method":"FP"}, "76.1"),
],
    model="EfficientNet-B0",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(5, "Table 2", [
    {"weight_bits":"2","activation_bits":"2"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"Conﬁg 1 : LSQ (Unsigned + Symmetric)"}, "43.5 67.5 71.9"),
    ({"method":"Conﬁg 2 : Signed + Symmetric"}, "23.7 54.8 68.8"),
    ({"method":"Conﬁg 3 : Signed + Asymmetric"}, "49.1 69.9 73.5"),
    ({"method":"Conﬁg 4 : Unsigned + Asymmetric"}, "48.7 69.3 73.8"),
],
    model="EfficientNet-B0",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(5, "Table 3", [
    {},
], [
    ({"method":"FP"}, "75.9"),
],
    model="MixNet-S",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(5, "Table 3", [
    {"weight_bits":"2","activation_bits":"2"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"Conﬁg 1 : LSQ (Unsigned + Symmetric)"}, "39.9 64.3 70.4"),
    ({"method":"Conﬁg 2 : Signed + Symmetric"}, "23.4 62.1 67.2"),
    ({"method":"Conﬁg 3 : Signed + Asymmetric"}, "42.5 66.7 71.6"),
    ({"method":"Conﬁg 4 : Unsigned + Asymmetric"}, "42.8 66.1 71.7"),
],
    model="MixNet-S",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(6, "Table 4", [
    {},
], [
    ({"method":"FP"}, "70.1"),
],
    model="ResNet18",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(6, "Table 4", [
    {"weight_bits":"2","activation_bits":"2"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"PACT [5]"}, "64.4 68.1 69.2"),
    ({"method":"DSQ [8]"}, "65.2 68.7 69.6"),
    ({"method":"QIL [14]"}, "65.7 69.2 70.1"),
    ({"method":"Conﬁg 1 : LSQ (Unsigned + Symmetric)"}, "66.7 69.4 70.7"),
    ({"method":"Conﬁg 2 : Signed + Symmetric"}, "64.7 66.1 69.2"),
    ({"method":"Conﬁg 3 : Signed + Asymmetric"}, "66.7 69.4 70.7"),
    ({"method":"Conﬁg 4 : Unsigned + Asymmetric"}, "66.8 69.3 70.8"),
],
    model="ResNet18",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(6, "Table 5", [
    {"weight_bits":"4","activation_bits":"4"},
    {"weight_bits":"2","activation_bits":"2"},
], [
    ({"method":"Mix-max"}, "71.3±2.2 43.8±4.7"),
    ({"method":"LSQ"}, "72.0±1.6 44.4±2.9"),
    ({"method":"LSQ+"}, "73.0±0.9 46.8±1.9"),
],
    model="EfficientNet",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    protocol="Config 4",
    notes="Mean ± Δacc over five training runs")

table(6, "Table 6", [
    {"weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"Fixed β = 0 (LSQ)"}, "71.9"),
    ({"method":"Fixed β = xmin"}, "72.5"),
    ({"method":"Learned β"}, "73.8"),
],
    model="EfficientNet",
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    protocol="Config 4")

coverage("Tables 2–6 include the FP caption baselines, bit sweeps, initialization uncertainty and offset study. Parameterization formulas are omitted.")
