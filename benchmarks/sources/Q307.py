# Q307  Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning

table(9, "Table 4", [
    {"model":"ResNet18"},
    {"model":"ResNet50"},
], [
    ({"method":"Reference"}, "69.76 76.13"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher")

table(9, "Table 4", [
    {"model":"ResNet18","weight_bits":"4"},
    {"model":"ResNet18","weight_bits":"3"},
    {"model":"ResNet18","weight_bits":"2"},
    {"model":"ResNet50","weight_bits":"4"},
    {"model":"ResNet50","weight_bits":"3"},
    {"model":"ResNet50","weight_bits":"2"},
], [
    ({"method":"AdaRound"}, "69.34 68.37 63.37 75.84 75.14 71.58"),
    ({"method":"AdaQuant"}, "68.12 59.21 00.10 74.68 64.98 00.10"),
    ({"method":"BRECQ"}, "69.37 68.47 64.70 75.88 75.32 72.41"),
    ({"method":"OBQ"}, "69.56 68.69 64.04 75.72 75.24 70.71"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    protocol="Asymmetric per-channel weight quantization of all layers")

coverage("Table 4 includes both header references and all post-training weight quantization results. Pruning and appendix tables are excluded.")
