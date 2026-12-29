# HAWQ-V2
wcomp = dict(metric="weight compression ratio", unit="×", direction="higher")
size = dict(metric="model size", unit="MB", direction="lower")
image = [dict(metric="top-1 accuracy", direction="higher"), wcomp, size]
table(8, "Table 1", image, [
    (dict(method="Baseline", weight_bits="32", activation_bits="32"), "77.45 1.00 91.2"),
    (dict(method="Integer-Only", weight_bits="8", activation_bits="8"), "75.40 4.00 22.8"),
    (dict(method="Integer-Only", weight_bits="7", activation_bits="7"), "75.00 4.57 20.0"),
    (dict(method="RVQuant", weight_bits="3 MP", activation_bits="3 MP"), "74.14 10.67 8.55"),
    (dict(method="Direct", weight_bits="2 MP", activation_bits="4 MP"), "69.76 15.88 5.74"),
    (dict(method="HAWQ", weight_bits="2 MP", activation_bits="4 MP"), "75.52 12.04 7.57"),
    (dict(method="HAWQ-V2", weight_bits="2 MP", activation_bits="4 MP"), "75.68 12.04 7.57"),
], model="Inception-V3", benchmark="ImageNet")
table(8, "Table 2", image, [
    (dict(method="Baseline", weight_bits="32", activation_bits="32"), "77.39 1.00 97.8"),
    (dict(method="Dorefa", weight_bits="2", activation_bits="2"), "67.10 16.00 6.11"),
    (dict(method="Dorefa", weight_bits="3", activation_bits="3"), "69.90 10.67 9.17"),
    (dict(method="PACT", weight_bits="2", activation_bits="2"), "72.20 16.00 6.11"),
    (dict(method="PACT", weight_bits="3", activation_bits="3"), "75.30 10.67 9.17"),
    (dict(method="LQ-Nets", weight_bits="3", activation_bits="3"), "74.20 10.67 9.17"),
    (dict(method="Deep Comp.", weight_bits="3", activation_bits="MP"), "75.10 10.41 9.36"),
    (dict(method="HAQ", weight_bits="MP", activation_bits="MP"), "75.30 10.57 9.22"),
    (dict(method="HAWQ", weight_bits="2 MP", activation_bits="4 MP"), "75.48 12.28 7.96"),
    (dict(method="HAWQ-V2", weight_bits="2 MP", activation_bits="4 MP"), "75.76 12.24 7.99"),
], model="ResNet50", benchmark="ImageNet")
table(9, "Table 3", image, [
    (dict(method="Baseline", weight_bits="32", activation_bits="32"), "69.38 1.00 10.1"),
    (dict(method="Direct", weight_bits="3 MP", activation_bits="8"), "65.39 9.04 1.12"),
    (dict(method="HAWQ", weight_bits="3 MP", activation_bits="8"), "68.02 9.26 1.09"),
    (dict(method="HAWQ-V2", weight_bits="3 MP", activation_bits="8"), "68.38 9.40 1.07"),
], model="SqueezeNext", benchmark="ImageNet")
table(9, "Table 4", [
    dict(metric="mAP", direction="higher"), wcomp, dict(metric="activation compression ratio", unit="×", direction="higher"), size,
], [
    (dict(method="Baseline", weight_bits="32", activation_bits="32"), "35.6 1.00 1.00 145"),
    (dict(method="Direct", weight_bits="4", activation_bits="4"), "31.5 8.00 8.00 18.13"),
    (dict(method="FQN", weight_bits="4", activation_bits="4"), "32.5 8.00 8.00 18.13"),
    (dict(method="HAWQ-V2", weight_bits="3 MP", activation_bits="4"), "34.1 8.10 8.00 17.90"),
    (dict(method="HAWQ-V2", weight_bits="3 MP", activation_bits="4 MP"), "34.4 8.10 7.62 17.90"),
    (dict(method="HAWQ-V2", weight_bits="3 MP", activation_bits="6"), "34.8 8.10 5.33 17.90"),
], model="RetinaNet / ResNet50", benchmark="Microsoft COCO", benchmark_version="2017")
coverage("Main-body Tables 1–4. Preserves the authors’ MP labels for mixed precision. ResNet50 model sizes and ratios follow Table 2, including the 7.99 MB HAWQ-V2 entry. Excludes figures and appendices.")
