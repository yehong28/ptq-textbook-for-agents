# 2308.07662  Gradient-Based Post-Training Quantization: Challenging the Status Quo

table(7, "Table 10", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"ResNet 50","method":"fp32"}, "76.150"),
    ({"model":"ResNet 50","method":"AdaRound","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "61.318"),
    ({"model":"ResNet 50","method":"AdaRound","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "65.107"),
    ({"model":"ResNet 50","method":"BrecQ","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "63.644"),
    ({"model":"ResNet 50","method":"BrecQ","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "66.253"),
    ({"model":"ResNet 50","method":"NUPES","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "68.546"),
    ({"model":"ResNet 50","method":"NUPES","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "70.298"),
    ({"model":"MobileNet v2","method":"fp32"}, "72.074"),
    ({"model":"MobileNet v2","method":"AdaRound","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"8"}, "65.314"),
    ({"model":"MobileNet v2","method":"AdaRound","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"8"}, "68.380"),
    ({"model":"MobileNet v2","method":"BrecQ","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"8"}, "50.130"),
    ({"model":"MobileNet v2","method":"BrecQ","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"8"}, "56.756"),
    ({"model":"MobileNet v2","method":"NUPES","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"8"}, "66.014"),
    ({"model":"MobileNet v2","method":"NUPES","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"8"}, "67.344"),
    ({"model":"ViT b16","method":"fp32"}, "80.978"),
    ({"model":"ViT b16","method":"AdaRound","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "31.256"),
    ({"model":"ViT b16","method":"AdaRound","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "38.075"),
    ({"model":"ViT b16","method":"BrecQ","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "57.952"),
    ({"model":"ViT b16","method":"BrecQ","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "59.895"),
    ({"model":"ViT b16","method":"NUPES","protocol":"Before proposed changes","weight_bits":"4","activation_bits":"4"}, "79.578"),
    ({"model":"ViT b16","method":"NUPES","protocol":"With proposed best practices","weight_bits":"4","activation_bits":"4"}, "80.201"),
],
    notes="Average over ten runs. All standard deviations below 0.5% accuracy.")

coverage("Table 10 includes initial and improved accuracy and the FP32 reference. Individual technique and optimization sweeps are omitted.")
