# Q328  Hierarchical Vector Quantized Transformer for Multi-class Unsupervised Anomaly Detection

table(9, "Table 3", [
    {"method":"US[46]","model":"US[46]"},
    {"method":"FCDD[56]","model":"FCDD[56]"},
    {"method":"FCDD+OE[56]","model":"FCDD+OE[56]"},
    {"method":"PANDA[57]","model":"PANDA[57]"},
    {"method":"MKD[49]","model":"MKD[49]"},
    {"method":"UniAD[10]","model":"UniAD[10]"},
    {"method":"Ours","model":"Ours"},
], [
    ({"split":"Normal indices {01234}"}, "51.3 55.0 71.8 66.6 64.2 84.4 82.6±0.02"),
    ({"split":"Normal indices {56789}"}, "51.3 50.3 73.7 73.2 69.3 80.9 84.3±0.03"),
    ({"split":"Normal indices {02468}"}, "63.9 59.2 85.3 77.1 76.4 93.0 92.4±0.10"),
    ({"split":"Normal indices {13579}"}, "56.8 58.5 85.0 72.9 78.7 90.6 91.9±0.06"),
    ({"split":"Normal indices Mean"}, "55.9 55.8 78.9 72.4 72.1 87.2 87.8±0.04"),
],
    benchmark="CIFAR-10",
    protocol="One-for-all anomaly detection",
    metric="AUROC",
    direction="higher")

coverage("Table 3 includes all four normal-class sets and the published mean. Detection and localization comparisons on other datasets and ablations remain outstanding.")
