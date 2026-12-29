# Q209  ECO: Quantized Training without Full-Precision Master Weights

table(7, "Table 1", [
    {"model":"30M"},
    {"model":"50M"},
    {"model":"100M"},
    {"model":"200M"},
    {"model":"430M"},
    {"model":"800M"},
], [
    ({"method":"BF16 w/ MW"}, "3.3238 3.1616 2.9811 2.8157 2.6464 2.5306"),
    ({"method":"FP8 w/ MW + RTN"}, "3.3248 3.1668 2.9846 2.8194 2.6490 2.5343"),
    ({"method":"FP8 w/ MW + SR"}, "3.3309 3.1719 2.9884 2.8231 2.6500 N/A∗"),
    ({"method":"FP8 w/o MW + RTN"}, "dvg dvg dvg dvg dvg dvg"),
    ({"method":"FP8 w/o MW + SR"}, "3.4008 3.2563 3.1006 2.9684 2.8378 2.9471"),
    ({"method":"FP8 w/o MW ECO + RTN"}, "3.3640 3.1862 3.0025 2.8776 2.7237 2.6046"),
    ({"method":"FP8 w/o MW ECO + SR"}, "3.3317 3.1695 2.9888 2.8241 2.6544 2.5399"),
],
    benchmark="C4",
    split="validation",
    metric="Loss",
    direction="lower",
    training="100N tokens",
    notes="Model denotes parameter count. dvg marks divergence. N/A∗ marks lost data.")

table(8, "Table 2", [
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Base"}, "47.53 73.06 16.15 77.34 80.36 37.64"),
    ({"method":"INT4 w/ MW + RTN"}, "48.29 71.38 16.68 78.76 80.69 37.87"),
    ({"method":"INT4 w/ MW + SR"}, "48.55 71.13 16.15 78.78 80.90 38.57"),
    ({"method":"INT4 w/o MW ECO + RTN"}, "49.15 71.59 16.30 78.88 81.34 38.63"),
    ({"method":"INT4 w/o MW ECO + SR"}, "48.55 71.17 16.00 78.84 81.50 38.41"),
],
    model="DeepSeek-MoE-16B",
    shots="0")

coverage("Validation loss and fine-tuned MoE performance from Tables 1 and 2 are included. Quantization-scheme ablations and appendix panels are omitted.")
