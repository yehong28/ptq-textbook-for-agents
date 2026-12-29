# Q290  Robust Quantization: One Model to Rule Them All

table(7, "Table 1", [
    {"format":"FP"},
    {"format":"4 / FP"},
    {"format":"3 / FP"},
    {"format":"2 / FP"},
    {"format":"6 / 6"},
    {"format":"5 / 5"},
    {"format":"4 / 4"},
    {"format":"3 / 3"},
], [
    ({"model":"ResNet-50","method":"No regularization"}, "76.1 71.8 62.9 10.3 74.8 72.9 70 38.4"),
    ({"model":"ResNet-50","method":"KURE regularization"}, "76.3 75.6 73.6 64.2 76.2 75.8 74.3 66.5"),
    ({"model":"ResNet-18","method":"No regularization"}, "69.7 62.6 52.4 0.5 68.6 65.4 59.8 44.3"),
    ({"model":"ResNet-18","method":"KURE regularization"}, "70.3 68.3 62.6 40.2 70 69.7 66.9 57.3"),
    ({"model":"MobileNet-V2","method":"No regularization"}, "71.8 60.4 31.8 – 69.7 64.6 48.1 3.7"),
    ({"model":"MobileNet-V2","method":"KURE regularization"}, "71.3 67.6 56.6 – 70 66.9 59 24.4"),
],
    benchmark="ImageNet",
    metric="Accuracy",
    unit="%",
    direction="higher",
    notes="Format is the W/A configuration.")

coverage("Table 1 includes every ImageNet W/A configuration. The robustness comparison and training curves are omitted.")
