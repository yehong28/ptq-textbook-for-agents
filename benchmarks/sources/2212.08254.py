# 2212.08254  RepQ-ViT: Scale Reparameterization for Post-Training Quantization of

table(7, "Table 1", [
    {"model":"ViT-S"},
    {"model":"ViT-B"},
    {"model":"DeiT-T"},
    {"model":"DeiT-S"},
    {"model":"DeiT-B"},
    {"model":"Swin-S"},
    {"model":"Swin-B"},
], [
    ({"method":"Full-Precision","weight_bits":"32","activation_bits":"32"}, "81.39 84.54 72.21 79.85 81.80 83.23 85.27"),
    ({"method":"FQ-ViT [22]","weight_bits":"4","activation_bits":"4"}, "0.10 0.10 0.10 0.10 0.10 0.10 0.10"),
    ({"method":"PTQ4ViT [35]","weight_bits":"4","activation_bits":"4"}, "42.57 30.69 36.96 34.08 64.39 76.09 74.02"),
    ({"method":"APQ-ViT [4]","weight_bits":"4","activation_bits":"4"}, "47.95 41.41 47.94 43.55 67.48 77.15 76.48"),
    ({"method":"RepQ-ViT (ours)","weight_bits":"4","activation_bits":"4"}, "65.05 68.48 57.43 69.03 75.61 79.45 78.32"),
    ({"method":"FQ-ViT [22]","weight_bits":"6","activation_bits":"6"}, "4.26 0.10 58.66 45.51 64.63 66.50 52.09"),
    ({"method":"PSAQ-ViT [19]","weight_bits":"6","activation_bits":"6"}, "37.19 41.52 57.58 63.61 67.95 72.86 76.44"),
    ({"method":"Ranking [24]","weight_bits":"6","activation_bits":"6"}, "- 75.26 - 74.58 77.02 - -"),
    ({"method":"PTQ4ViT [35]","weight_bits":"6","activation_bits":"6"}, "78.63 81.65 69.68 76.28 80.25 82.38 84.01"),
    ({"method":"APQ-ViT [4]","weight_bits":"6","activation_bits":"6"}, "79.10 82.21 70.49 77.76 80.42 82.67 84.18"),
    ({"method":"RepQ-ViT (ours)","weight_bits":"6","activation_bits":"6"}, "80.43 83.62 70.76 78.90 81.27 82.79 84.57"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher")

table(7, "Table 2", [
    {"model":"Mask R-CNN w. Swin-T","metric":"APbox","direction":"higher"},
    {"model":"Mask R-CNN w. Swin-T","metric":"APmask","direction":"higher"},
    {"model":"Mask R-CNN w. Swin-S","metric":"APbox","direction":"higher"},
    {"model":"Mask R-CNN w. Swin-S","metric":"APmask","direction":"higher"},
    {"model":"Cascade Mask R-CNN w. Swin-T","metric":"APbox","direction":"higher"},
    {"model":"Cascade Mask R-CNN w. Swin-T","metric":"APmask","direction":"higher"},
    {"model":"Cascade Mask R-CNN w. Swin-S","metric":"APbox","direction":"higher"},
    {"model":"Cascade Mask R-CNN w. Swin-S","metric":"APmask","direction":"higher"},
], [
    ({"method":"Full-Precision","weight_bits":"32","activation_bits":"32"}, "46.0 41.6 48.5 43.3 50.4 43.7 51.9 45.0"),
    ({"method":"PTQ4ViT [35]","weight_bits":"4","activation_bits":"4"}, "6.9 7.0 26.7 26.6 14.7 13.5 0.5 0.5"),
    ({"method":"APQ-ViT [4]","weight_bits":"4","activation_bits":"4"}, "23.7 22.6 44.7 40.1 27.2 24.4 47.7 41.1"),
    ({"method":"RepQ-ViT (ours)","weight_bits":"4","activation_bits":"4"}, "36.1 36.0 44.2 40.2 47.0 41.4 49.3 43.1"),
    ({"method":"PTQ4ViT [35]","weight_bits":"6","activation_bits":"6"}, "5.8 6.8 6.5 6.6 14.7 13.6 12.5 10.8"),
    ({"method":"APQ-ViT [4]","weight_bits":"6","activation_bits":"6"}, "45.4 41.2 47.9 42.9 48.6 42.5 50.5 43.9"),
    ({"method":"RepQ-ViT (ours)","weight_bits":"6","activation_bits":"6"}, "45.1 41.2 47.8 43.0 50.0 43.5 51.4 44.6"),
],
    benchmark="COCO")

coverage("Tables 1–2 include all ImageNet top-1 and COCO detection and segmentation comparisons. Quantizer ablations and calibration costs are excluded.")
