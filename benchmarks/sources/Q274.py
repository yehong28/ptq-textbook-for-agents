# Q274  Hybrid 8-bit Floating Point (HFP8) Training and Inference for Deep Neural Networks

table(7, "Table 1", [
    {"method":"Baseline (FP32)"},
    {"method":"1-4-3 Inference"},
    {"method":"1-5-2 Inference"},
], [
    ({"model":"ResNet18","benchmark":"ImageNet","metric":"Accuracy","direction":"higher"}, "69.32 68.99 68.93"),
    ({"model":"ResNet50","benchmark":"ImageNet","metric":"Accuracy","direction":"higher"}, "76.44 76.46 75.89"),
    ({"model":"DenseNet121","benchmark":"ImageNet","metric":"Accuracy","direction":"higher"}, "74.76 74.78 74.40"),
    ({"model":"AlexNet","benchmark":"ImageNet","metric":"Accuracy","direction":"higher"}, "57.10 57.07 56.87"),
    ({"model":"MobileNetV2","benchmark":"ImageNet","metric":"Accuracy","direction":"higher"}, "71.81 71.37 70.31"),
    ({"model":"4-bidirectional-LSTM Speech","benchmark":"SWB300","metric":"Word error rate","direction":"lower"}, "9.90 9.90 10.10"),
    ({"model":"Transformer-base","benchmark":"WMT14 En-De","metric":"BLEU","direction":"higher"}, "27.53 27.47 27.06"),
    ({"model":"SSD-Lite","benchmark":"VOC","metric":"mAP","direction":"higher"}, "68.79 68.22 67.40"),
],
    training="FP32, BN re-tuned where applicable")

table(7, "Table 1", [
    {"method":"Baseline (FP32)","metric":"Box AP"},
    {"method":"Baseline (FP32)","metric":"Mask AP"},
    {"method":"1-4-3 Inference","metric":"Box AP"},
    {"method":"1-4-3 Inference","metric":"Mask AP"},
    {"method":"1-5-2 Inference","metric":"Box AP"},
    {"method":"1-5-2 Inference","metric":"Mask AP"},
], [
    ({"model":"MaskRCNN"}, "33.58 29.27 33.43 29.10 32.83 28.65"),
],
    benchmark="COCO",
    direction="higher")

coverage("Table 1 includes all inference settings for vision, speech and translation. Communication schemes and training comparisons are omitted.")
