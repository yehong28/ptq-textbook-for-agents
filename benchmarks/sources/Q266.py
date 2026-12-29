# Q266  Training Deep Neural Networks with 8-bit Floating Point Numbers

table(7, "Table 2", [
    {"protocol":"FP32 reference"},
    {"protocol":"Reduced precision"},
], [
    ({"method":"DoReFa-Net [22]","format":"W/x/dW/dx/acc 1/2/32/6/32"}, "55.9 46.1"),
    ({"method":"WAGE [19]","format":"W/x/dW/dx/acc 2/8/8/8/32"}, "N/A 51.6"),
    ({"method":"DFP [4]","format":"W/x/dW/dx/acc 16/16/16/16/32"}, "57.4 56.9"),
    ({"method":"MPT [16]","format":"W/x/dW/dx/acc 16/16/16/16/32"}, "56.8 56.9"),
    ({"method":"Proposed FP8 training","format":"W/x/dW/dx/acc 8/8/8/8/16"}, "58.0 57.5"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    model="AlexNet")

table(7, "Table 3", [
    {"metric":"Test error","direction":"lower","unit":"%"},
    {"metric":"Accuracy degradation","direction":"lower","unit":"%"},
], [
    ({"method":"Last layer FP16/FP16/FP16/FP16"}, "42.30 0.34"),
    ({"method":"Last layer FP8/FP8/FP8/FP8"}, "52.12 10.16"),
    ({"method":"Last layer FP8/FP8/FP8/FP16"}, "42.37 0.41"),
],
    benchmark="ImageNet",
    model="AlexNet",
    notes="Forward / backward / gradient / softmax input.")

coverage("Tables 2 and 3 capture AlexNet accuracy and last-layer precision. Cross-model configurations and rounding ablations are omitted.")
