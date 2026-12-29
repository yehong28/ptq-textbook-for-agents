# Q179  Precision-Induced Miscalibration: Understanding and Correcting Confidence Distortion in Quantized Neural Networks

table(5, "Table 3", [
    {"metric":"Acc@1","direction":"higher","unit":"%"},
    {"metric":"ECE","direction":"lower","unit":"%"},
    {"metric":"MCE","direction":"lower","unit":"%"},
    {"metric":"NLL","direction":"lower"},
], [
    ({"method":"Standard FP16","training":"Retrain ✗","notes":"Calibration data –, cost 1.0×"}, "76.13 5.82 18.3 0.943"),
    ({"method":"Label Smoothing†","training":"Retrain ✓","notes":"Calibration data ✗, cost 1.0×"}, "76.52 3.21 12.1 0.912"),
    ({"method":"Focal Loss†","training":"Retrain ✓","notes":"Calibration data ✗, cost 1.0×"}, "75.89 4.15 14.8 0.958"),
    ({"method":"Mixup†","training":"Retrain ✓","notes":"Calibration data ✗, cost 1.0×"}, "77.31 3.87 13.2 0.891"),
    ({"method":"Temp Scaling","training":"Retrain ✗","notes":"Calibration data ✓, cost 1.0×"}, "76.13 2.14 8.9 0.887"),
    ({"method":"PTS","training":"Retrain ✗","notes":"Calibration data ✓, cost 1.3×"}, "76.13 2.08 8.5 0.881"),
    ({"method":"LN","training":"Retrain ✗","notes":"Calibration data ✓, cost 1.2×"}, "76.13 2.05 8.2 0.879"),
    ({"method":"Unit Scaling†","training":"Retrain ✓","notes":"Calibration data ✗, cost retrain"}, "76.45 5.65 17.8 0.938"),
    ({"method":"PACS","training":"Retrain ✗","notes":"Calibration data ✗, cost 1.0004×"}, "76.13 1.92 7.6 0.871"),
    ({"method":"PACS + LS†","training":"Retrain ✓","notes":"Calibration data ✗, cost 1.0004×"}, "76.52 1.54 6.2 0.852"),
    ({"method":"PACS + LN","training":"Retrain ✗","notes":"Calibration data ✓, cost 1.2×"}, "76.13 1.75 6.8 0.862"),
],
    model="ResNet-50",
    benchmark="ImageNet")

table(6, "Table 4", [
    {"method":"Standard"},
    {"method":"PTS"},
    {"method":"LN"},
    {"method":"PACS"},
], [
    ({"model":"ResNet-50"}, "5.82 2.08 2.05 1.92"),
    ({"model":"ResNet-101"}, "5.21 1.92 1.89 1.78"),
    ({"model":"ViT-B/16"}, "7.34 2.41 2.34 2.15"),
    ({"model":"DeiT-Small"}, "6.89 2.28 2.21 2.03"),
    ({"model":"Swin-T"}, "5.67 1.98 1.95 1.85"),
],
    benchmark="ImageNet",
    metric="ECE",
    direction="lower",
    unit="%")

table(6, "Table 5", [
    {"method":"Standard"},
    {"method":"LN"},
    {"method":"PACS"},
], [
    ({"format":"FP32"}, "3.21 3.18 3.18"),
    ({"format":"BF16"}, "8.12 3.05 2.87"),
    ({"format":"FP16"}, "5.82 2.05 1.92"),
    ({"format":"INT8 (PTQ)"}, "12.34 5.23 4.56"),
],
    model="ResNet-50",
    benchmark="ImageNet",
    metric="ECE",
    direction="lower",
    unit="%")

table(6, "Table 6", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"metric":"ECE","direction":"lower","unit":"%"},
], [
    ({"method":"Standard BF16","training":"✗"}, "8.34 12.3"),
    ({"method":"Soft-Prompt","training":"✓"}, "8.25 7.6"),
    ({"method":"PACS","training":"✗"}, "8.31 7.8"),
    ({"method":"PACS + Soft-Prompt","training":"✓"}, "8.23 6.5"),
],
    model="LLaMA-7B",
    benchmark="C4",
    format="BF16")

coverage("Tables 3–6 include predictions, calibration errors and perplexity. Relative changes, preliminary diagnostics and Tables 7–8 ablations are excluded. The dagger identifies separate checkpoints.")
