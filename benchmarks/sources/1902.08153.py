# Learned Step Size Quantization (2019)
image = dict(benchmark="ImageNet", direction="higher")
table(2, "Table 1", [dict(metric="top-1 accuracy"), dict(metric="top-5 accuracy")], [
    (dict(model="ResNet-18"), "70.5 89.6"),
    (dict(model="ResNet-34"), "74.1 91.8"),
    (dict(model="ResNet-50"), "76.9 93.4"),
    (dict(model="ResNet-101"), "78.2 94.1"),
    (dict(model="ResNet-152"), "78.9 94.3"),
    (dict(model="VGG-16bn"), "73.4 91.5"),
    (dict(model="SqueezeNext-23-2x"), "67.3 87.8"),
], method="Full precision", **image)
bits = ["2", "3", "4", "8"]
metrics = ["top-1 accuracy", "top-5 accuracy"]
table(2, "Table 1", [dict(metric=m, weight_bits=b, activation_bits=b) for m in metrics for b in bits], [
    (dict(model="ResNet-18", method="LSQ"), "67.6 70.2 71.1 71.1 87.6 89.4 90.0 90.1"),
    (dict(model="ResNet-18", method="QIL"), "65.7 69.2 70.1 - - - - -"),
    (dict(model="ResNet-18", method="FAQ"), "- - 69.8 70.0 - - 89.1 89.3"),
    (dict(model="ResNet-18", method="LQ-Nets"), "64.9 68.2 69.3 - 85.9 87.9 88.8 -"),
    (dict(model="ResNet-18", method="PACT"), "64.4 68.1 69.2 - 85.6 88.2 89.0 -"),
    (dict(model="ResNet-18", method="NICE"), "- 67.7 69.8 - - 87.9 89.21 -"),
    (dict(model="ResNet-18", method="Regularization"), "61.7 - 67.3 68.1 84.4 - 87.9 88.2"),
    (dict(model="ResNet-34", method="LSQ"), "71.6 73.4 74.1 74.1 90.3 91.4 91.7 91.8"),
    (dict(model="ResNet-34", method="QIL"), "70.6 73.1 73.7 - - - - -"),
    (dict(model="ResNet-34", method="LQ-Nets"), "69.8 71.9 - - 89.1 90.2 - -"),
    (dict(model="ResNet-34", method="NICE"), "- 71.7 73.5 - - 90.8 91.4 -"),
    (dict(model="ResNet-34", method="FAQ"), "- - 73.3 73.7 - - 91.3 91.6"),
    (dict(model="ResNet-50", method="LSQ"), "73.7 75.8 76.7 76.8 91.5 92.7 93.2 93.4"),
    (dict(model="ResNet-50", method="PACT"), "72.2 75.3 76.5 - 90.5 92.6 93.2 -"),
    (dict(model="ResNet-50", method="NICE"), "- 75.1 76.5 - - 92.3 93.3 -"),
    (dict(model="ResNet-50", method="FAQ"), "- - 76.3 76.5 - - 92.9 93.1"),
    (dict(model="ResNet-50", method="LQ-Nets"), "71.5 74.2 75.1 - 90.3 91.6 92.4 -"),
    (dict(model="ResNet-101", method="LSQ"), "76.1 77.5 78.3 78.1 92.8 93.6 94.0 94.0"),
    (dict(model="ResNet-152", method="LSQ"), "76.9 78.2 78.5 78.5 93.2 93.9 94.1 94.2"),
    (dict(model="ResNet-152", method="FAQ"), "- - 78.4 78.5 - - 94.1 94.1"),
    (dict(model="VGG-16bn", method="LSQ"), "71.4 73.4 74.0 73.5 90.4 91.5 92.0 91.6"),
    (dict(model="VGG-16bn", method="FAQ"), "- - 73.9 73.7 - - 91.7 91.6"),
    (dict(model="SqueezeNext-23-2x", method="LSQ"), "53.3 63.7 67.4 67.0 77.5 85.4 87.8 87.7"),
], notes="§3.2 permits higher precision in first and last layers.", **image)
ablation = dict(model="ResNet-18", method="LSQ", metric="top-1 accuracy", **image)
table(5, "Table 2", [dict(weight_bits=b, activation_bits=b) for b in bits], [
    (dict(training="Weight decay 10⁻⁴"), "66.9 70.1 71.0 71.1"),
    (dict(training="Weight decay 0.5 × 10⁻⁴"), "67.3 70.2 70.9 71.1"),
    (dict(training="Weight decay 0.25 × 10⁻⁴"), "67.6 70.0 70.9 71.0"),
    (dict(training="Weight decay 0.125 × 10⁻⁴"), "67.4 66.9 70.8 71.0"),
], **ablation)
table(7, "Table 3", [dict(weight_bits="2", activation_bits="2")], [
    (dict(training="Scale 1/√(N QP), learning rate 0.01"), "67.6"),
    (dict(training="Scale 1/√N, learning rate 0.01"), "67.3"),
    (dict(training="Scale 1, learning rate 0.01", notes="Did not converge"), "-"),
    (dict(training="Scale 1, learning rate 0.0001"), "64.2"),
    (dict(training="Scale 10/√(N QP), learning rate 0.01"), "67.4"),
    (dict(training="Scale 1/(10√(N QP)), learning rate 0.01"), "67.3"),
], **ablation)
table(8, "Table 4", [dict(method="Full precision" if b == "32" else "LSQ with knowledge distillation", metric=m,
                          weight_bits=b, activation_bits=b) for m in metrics for b in bits + ["32"]], [
    (dict(model="ResNet-18"), "67.9 70.6 71.2 71.1 70.5 88.1 89.7 90.1 90.1 89.6"),
    (dict(model="ResNet-34"), "72.4 74.3 74.8 74.1 74.1 90.8 91.8 92.1 91.7 91.8"),
    (dict(model="ResNet-50"), "74.6 76.9 77.6 76.8 76.9 92.1 93.4 93.7 93.3 93.4"),
], **image)
coverage("Main-body Tables 1–4. Checked the 2/3/4/8-bit column positions against the PDF, preserving blanks. Table 3 records one nonconvergent run in notes. Excludes figures and appendix data.")
