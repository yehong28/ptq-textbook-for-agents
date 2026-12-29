# BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction
image = dict(benchmark="ImageNet", metric="accuracy", direction="higher")
table(6, "Table 1", [dict(method=m + " reconstruction") for m in ["Layer", "Block", "Stage", "Net"]], [
    (dict(model="ResNet-18"), "65.19 66.39 66.01 54.15"),
    (dict(model="MobileNetV2"), "52.13 59.67 54.23 40.76"),
], weight_bits="2", mixed_precision="First and last layers excepted", **image)
models = [dict(model=m) for m in ["ResNet-18", "ResNet-50", "MobileNetV2", "RegNet-600MF", "RegNet-3.2GF", "MnasNet-2.0"]]
table(7, "Table 2", models, [
    (dict(method="Full Prec.", weight_bits="32", activation_bits="32"), "71.08 77.00 72.49 73.71 78.36 76.68"),
    (dict(method="Bias Correction", weight_bits="4", activation_bits="32", notes="Authors’ implementation"), "50.43 64.64 62.82 67.09 71.73 72.31"),
    (dict(method="OMSE", weight_bits="4", activation_bits="32"), "67.12 74.67 - - - -"),
    (dict(method="AdaRound", weight_bits="4", activation_bits="32", notes="Authors’ implementation for the two RegNet models and MnasNet"), "68.71 75.23 69.78 71.97 77.12 74.87"),
    (dict(method="AdaQuant", weight_bits="4", activation_bits="32"), "68.82 75.22 44.78 - - -"),
    (dict(method="Bit-Split", weight_bits="4", activation_bits="32"), "69.11 75.58 - - - -"),
    (dict(method="BRECQ", weight_bits="4", activation_bits="32"), "70.70±0.07 76.29±0.04 71.66±0.04 73.02±0.09 78.04±0.04 76.00±0.02"),
    (dict(method="Bias Correction", weight_bits="3", activation_bits="32", notes="Authors’ implementation"), "12.85 7.97 10.89 28.82 17.95 40.72"),
    (dict(method="AdaRound", weight_bits="3", activation_bits="32", notes="Authors’ implementation"), "68.07 73.42 64.33 67.71 72.31 69.33"),
    (dict(method="AdaQuant", weight_bits="3", activation_bits="32", notes="Authors’ implementation"), "58.12 67.61 12.56 - - -"),
    (dict(method="Bit-Split", weight_bits="3", activation_bits="32"), "66.75 73.24 - - - -"),
    (dict(method="BRECQ", weight_bits="3", activation_bits="32"), "69.81±0.05 75.61±0.09 69.50±0.12 71.48±0.07 77.22±0.04 74.58±0.08"),
    (dict(method="Bias Correction", weight_bits="2", activation_bits="32", notes="Authors’ implementation"), "0.13 0.12 0.14 0.18 0.11 0.11"),
    (dict(method="AdaRound", weight_bits="2", activation_bits="32", notes="Authors’ implementation"), "55.96 47.95 32.54 25.66 24.70 30.60"),
    (dict(method="AdaQuant", weight_bits="2", activation_bits="32", notes="Authors’ implementation"), "0.30 0.49 0.11 - - -"),
    (dict(method="BRECQ", weight_bits="2", activation_bits="32"), "66.30±0.12 72.40±0.12 59.67±0.13 65.83±0.13 73.88±0.14 67.13±0.13"),
], protocol="Weight-only comparison", **image)
table(7, "Table 3", models, [
    (dict(method="Full Prec.", weight_bits="32", activation_bits="32"), "71.08 77.00 72.49 73.71 78.36 76.68"),
    (dict(method="ACIQ-Mix", weight_bits="4", activation_bits="4"), "67.0 73.8 - - - -"),
    (dict(method="ZeroQ", weight_bits="4", activation_bits="4", notes="Authors’ implementation"), "21.71 2.94 26.24 28.54 12.24 3.89"),
    (dict(method="LAPQ", weight_bits="4", activation_bits="4", notes="Authors’ implementation for the two RegNet models and MnasNet"), "60.3 70.0 49.7 57.71 55.89 65.32"),
    (dict(method="AdaQuant", weight_bits="4", activation_bits="4", notes="Authors’ implementation for MobileNetV2"), "67.5 73.7 34.95 - - -"),
    (dict(method="Bit-Split", weight_bits="4", activation_bits="4"), "67.56 73.71 - - - -"),
    (dict(method="BRECQ", weight_bits="4", activation_bits="4"), "69.60±0.04 75.05±0.09 66.57±0.67 68.33±0.28 74.21±0.19 73.56±0.24"),
    (dict(method="ZeroQ", weight_bits="2", activation_bits="4", notes="Authors’ implementation"), "0.08 0.08 0.10 0.10 0.05 0.12"),
    (dict(method="LAPQ", weight_bits="2", activation_bits="4", notes="Authors’ implementation"), "0.18 0.14 0.13 0.17 0.12 0.18"),
    (dict(method="AdaQuant", weight_bits="2", activation_bits="4", notes="Authors’ implementation"), "0.21 0.12 0.10 - - -"),
    (dict(method="BRECQ", weight_bits="2", activation_bits="4"), "64.80±0.08 70.29±0.23 53.34±0.15 59.31±0.49 67.15±0.11 63.01±0.35"),
], protocol="Fully quantized comparison", **image)
table(7, "Table 4", [dict(model="ResNet-18"), dict(model="MobileNetV2")], [
    (dict(method="FP"), "71.08 72.49"),
], **image)
table(7, "Table 4", [
    dict(metric="accuracy", direction="higher"), dict(metric="model size", unit="MB", direction="lower"),
    dict(metric="training cost", unit="GPU hours", direction="lower"),
], [
    (dict(model="ResNet-18", method="ZEROQ", weight_bits="4", activation_bits="4", training="0 training data"), "21.20 5.81 0.008"),
    (dict(model="ResNet-18", method="BRECQ", weight_bits="4", activation_bits="4", training="1024 training data"), "69.60 5.81 0.4"),
    (dict(model="ResNet-18", method="BRECQ (W/ DISTILLED DATA)", weight_bits="4", activation_bits="4", training="0 training data"), "69.32 5.81 0.4"),
    (dict(model="ResNet-18", method="PACT", weight_bits="4", activation_bits="4", training="1.2 M training data"), "69.2 5.81 100"),
    (dict(model="ResNet-18", method="DSQ", weight_bits="4", activation_bits="4", training="1.2 M training data"), "69.56 5.81 100"),
    (dict(model="ResNet-18", method="LSQ", weight_bits="4", activation_bits="4", training="1.2 M training data"), "71.1 5.81 100"),
    (dict(model="MobileNetV2", method="BRECQ", weight_bits="4", activation_bits="4", training="1024 training data"), "66.57 2.26 0.8"),
    (dict(model="MobileNetV2", method="PACT", weight_bits="4", activation_bits="4", training="1.2 M training data"), "61.40 2.26 192"),
    (dict(model="MobileNetV2", method="DSQ", weight_bits="4", activation_bits="4", training="1.2 M training data"), "64.80 2.26 192"),
    (dict(model="MobileNetV2", method="BRECQ", weight_bits="Mixed", activation_bits="8", training="1024 training data"), "70.74 1.38 3.2"),
    (dict(model="MobileNetV2", method="HAQ", weight_bits="Mixed", activation_bits="8", training="1.2 M training data"), "70.90 1.38 384"),
], benchmark="ImageNet")
det = [dict(method=m, weight_bits=w, activation_bits=a) for m, w, a in [
    ("Full Prec.", "32", "32"), ("Bias Correction*", "8", "8"), ("Bias Correction*", "4", "8"),
    ("AdaRound*", "4", "8"), ("AdaRound*", "2", "8"), ("ZeroQ", "4MP", "8"),
    ("BRECQ", "8", "8"), ("BRECQ", "4", "8"), ("BRECQ", "2", "8")]]
table(8, "Table 5", det, [
    (dict(model="Faster RCNN / ResNet-18"), "34.55 34.30 0.84 33.96 23.01 - 34.53 34.34 31.82"),
    (dict(model="Faster RCNN / ResNet-50"), "38.55 38.25 0.25 37.58 19.63 - 38.54 38.29 34.23"),
    (dict(model="Faster RCNN / MobileNetV2"), "33.44 33.24 18.39 32.77 16.35 - 33.40 33.18 27.54"),
    (dict(model="RetinaNet / ResNet-18"), "33.20 33.00 0.04 32.59 19.93 - 33.14 33.01 31.42"),
    (dict(model="RetinaNet / ResNet-50"), "36.82 36.68 0.07 36.00 19.97 33.7 36.73 36.65 34.75"),
    (dict(model="RetinaNet / MobileNetV2"), "32.63 32.60 18.47 31.89 14.10 - 32.57 32.31 27.59"),
], benchmark="MS COCO", metric="bounding box mAP", direction="higher")
coverage("Main-body Tables 1–5. Preserves reported uncertainty and implementation markers. Missing trailing cells in Tables 2 and 3 stay missing. §4.2 exempts the first and last layers from low-bit weights, keeping them at 8 bits. Excludes figures and appendices.")
