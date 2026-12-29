# Q277  Post training 4-bit quantization of convolutional networks for rapid-deployment

table(8, "Table 1", [
    {"model":"VGG"},
    {"model":"VGG-BN"},
    {"model":"IncepV3"},
    {"model":"Res18"},
    {"model":"Res50"},
    {"model":"Res101"},
], [
    ({"method":"Baseline","weight_bits":"8","activation_bits":"4"}, "68.8 70.6 70.9 61.5 68.3 66.5"),
    ({"method":"ACIQ","weight_bits":"8","activation_bits":"4"}, "70.1 72.0 72.7 66.6 71.8 72.6"),
    ({"method":"Per-channel bit allocation","weight_bits":"8","activation_bits":"4"}, "69.7 72.6 74.3 65.0 71.3 70.8"),
    ({"method":"ACIQ + Per-channel bit allocation","weight_bits":"8","activation_bits":"4"}, "70.7 72.8 75.1 68.0 73.6 75.6"),
    ({"method":"Reference (FP32)","weight_bits":"32","activation_bits":"32"}, "71.6 73.4 77.2 69.7 76.1 77.3"),
    ({"method":"Baseline","weight_bits":"4","activation_bits":"8"}, "70.5 68.5 38.4 59.7 72.5 74.6"),
    ({"method":"Bias-Correction","weight_bits":"4","activation_bits":"8"}, "71.0 71.7 59.5 67.4 74.8 76.3"),
    ({"method":"Per-channel bit-allocation","weight_bits":"4","activation_bits":"8"}, "71.0 71.9 61.4 66.7 75.0 76.4"),
    ({"method":"Bias-Corr + Per-channel bit-allocation","weight_bits":"4","activation_bits":"8"}, "71.2 72.4 68.2 68.3 75.3 76.9"),
    ({"method":"Baseline","weight_bits":"4","activation_bits":"4"}, "67.2 64.5 30.6 51.6 62.0 62.6"),
    ({"method":"All methods combined","weight_bits":"4","activation_bits":"4"}, "70.5 71.8 66.4 67.0 73.8 75.0"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    split="validation",
    notes="Bit allocation uses the average four-bit budget.")

coverage("Table 1 covers all activation-only, weight-only and joint panels with the repeated FP32 reference once. Appendix and figures are omitted.")
