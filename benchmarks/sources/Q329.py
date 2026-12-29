# Q329 | PackQViT: Faster Sub-8-bit Vision Transformers via Full and Packed Quantization on the Mobile

table(
    9, "Table 1",
    [
        {"model": "DeiT-T"},
        {"model": "DeiT-S"},
        {"model": "DeiT-B"},
        {"model": "Swin-T"},
        {"model": "Swin-S"},
    ],
    [
        ({"method": "Full Precision","weight_bits": "32","activation_bits": "32","format": "32/32/32","protocol": "Weights/activations/attention"}, "72.21 79.85 81.85 81.35 83.2"),
        ({"method": "MinMax","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "70.94 75.05 78.02 64.38 74.37"),
        ({"method": "EMA","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "71.17 75.71 78.82 70.81 75.05"),
        ({"method": "Percentile","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "71.47 76.57 78.37 78.78 78.12"),
        ({"method": "OMSE","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "71.3 75.03 79.57 79.3 78.96"),
        ({"method": "Bit-Split","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "- 77.06 79.42 - -"),
        ({"method": "PTQ for ViT","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "- 77.47 80.48 - -"),
        ({"method": "FQ-ViT","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "PTQ"}, "71.61 79.17 81.2 80.51 82.71"),
        ({"method": "Q-ViT","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "QAT"}, "73.6 80.2 82.4 81.8 83.6"),
        ({"method": "PackQViT","weight_bits": "8","activation_bits": "8","format": "8/8/8","protocol": "Weights/activations/attention","training": "QAT"}, "74.6 80.8 82.9 82.4 84.1"),
        ({"method": "PackQViT","weight_bits": "8","activation_bits": "8","format": "8/8/4","protocol": "Weights/activations/attention","training": "QAT"}, "74.5 80.8 82.9 82.3 84.1"),
        ({"method": "LSQ","weight_bits": "4","activation_bits": "4","format": "4/4/4","protocol": "Weights/activations/attention","training": "QAT"}, "70.5 77.8 79 78.7 80.5"),
        ({"method": "Q-ViT","weight_bits": "4","activation_bits": "4","format": "4/4/4","protocol": "Weights/activations/attention","training": "QAT"}, "72.1 79.1 81.1 81 82.4"),
        ({"method": "PackQViT","weight_bits": "4","activation_bits": "4","format": "4/4/4","protocol": "Weights/activations/attention","training": "QAT"}, "72.7 79.6 81.5 81.5 82.8"),
    ],
    metric="Top-1 accuracy",
    direction="higher",
    unit="%",
    benchmark="ImageNet",
)

table(
    9, "Table 2",
    [
        {"metric": "mAP","direction": "higher"},
        {"metric": "AP50","direction": "higher"},
        {"metric": "AP75","direction": "higher"},
    ],
    [
        ({"method": "FP32","format": "32 bit"}, "59.5 83.3 64.7"),
        ({"method": "VT-PTQ","format": "8 bit"}, "57.6 82.3 63.1"),
        ({"method": "PackQViT","format": "8 bit"}, "58.3 82.9 63.9"),
        ({"method": "PackQViT","format": "4 bit"}, "55.6 82.2 60"),
    ],
    model="DETR-50",
    benchmark="COCO",
    split="val2017",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 9). Classification and detection panels. Component and runtime studies remain outside this extract. Other tables, figures and appendix results remain outside this extraction.")
