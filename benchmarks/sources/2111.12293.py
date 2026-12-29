# PTQ4ViT
top = dict(metric="top-1 accuracy", direction="higher")
fp = dict(method="FP32", format="FP32", **top)
reported = [fp]
for name in ("Base PTQ", "PTQ4ViT"):
    for width in ("8", "6"):
        details = dict(method=name, weight_bits=width, activation_bits=width, calibration="32 ImageNet training images")
        reported += [dict(**details, **top), dict(**details, metric="accuracy drop vs FP32", direction="lower")]
table(11, "Table 1", reported, [
    (dict(model="ViT-S/224/32"), "75.99 73.61 2.38 60.14 15.8 75.58 0.41 71.90 4.08"),
    (dict(model="ViT-S/224"), "81.39 80.46 0.91 70.24 11.1 81.00 0.38 78.63 2.75"),
    (dict(model="ViT-B/224"), "84.54 83.89 0.64 75.66 8.87 84.25 0.29 81.65 2.89"),
    (dict(model="ViT-B/384"), "86.00 85.35 0.64 46.88 39.1 85.82 0.17 83.34 2.65"),
    (dict(model="DeiT-S/224"), "79.80 77.65 2.14 72.26 7.53 79.47 0.32 76.28 3.51"),
    (dict(model="DeiT-B/224"), "81.80 80.94 0.85 78.78 3.01 81.48 0.31 80.25 1.55"),
    (dict(model="DeiT-B/384"), "83.11 82.33 0.77 68.44 14.6 82.97 0.13 81.55 1.55"),
    (dict(model="Swin-T/224"), "81.39 80.96 0.42 78.45 2.92 81.24 0.14 80.47 0.91"),
    (dict(model="Swin-S/224"), "83.23 82.75 0.46 81.74 1.48 83.10 0.12 82.38 0.84"),
    (dict(model="Swin-B/224"), "85.27 84.79 0.47 83.35 1.91 85.14 0.12 84.01 1.25"),
    (dict(model="Swin-B/384"), "86.44 86.16 0.26 85.22 1.21 86.39 0.04 85.38 1.04"),
], benchmark="ImageNet")
table(12, "Table 2", [dict(model="DeiT-S/224"), dict(model="DeiT-B")], [
    (fp, "79.80 81.80"),
], benchmark="ImageNet")
table(12, "Table 2", [dict(metric="size", direction="lower"), top], [
    (dict(model="DeiT-S/224", method="EasyQuant [27]", weight_bits="8", activation_bits="8", calibration="1024 images"), "22.0 76.59"),
    (dict(model="DeiT-S/224", method="Liu [16]", weight_bits="8", activation_bits="8", calibration="1024 images"), "22.0 77.47"),
    (dict(model="DeiT-S/224", method="Liu [16]", weight_bits="8", activation_bits="8", calibration="1024 images", mixed_precision="MP"), "22.2 78.09"),
    (dict(model="DeiT-S/224", method="PTQ4ViT", weight_bits="8", activation_bits="8", calibration="32 images"), "22.0 79.47"),
    (dict(model="DeiT-S/224", method="EasyQuant [27]", weight_bits="6", activation_bits="6", calibration="1024 images"), "16.5 73.26"),
    (dict(model="DeiT-S/224", method="Liu [16]", weight_bits="6", activation_bits="6", calibration="1024 images"), "16.5 74.58"),
    (dict(model="DeiT-S/224", method="Liu [16]", weight_bits="6", activation_bits="6", calibration="1024 images", mixed_precision="MP"), "16.6 75.10"),
    (dict(model="DeiT-S/224", method="PTQ4ViT", weight_bits="6", activation_bits="6", calibration="32 images"), "16.5 76.28"),
    (dict(model="DeiT-B", method="EasyQuant [27]", weight_bits="8", activation_bits="8", calibration="1024 images"), "86.0 79.36"),
    (dict(model="DeiT-B", method="Liu [16]", weight_bits="8", activation_bits="8", calibration="1024 images"), "86.0 80.48"),
    (dict(model="DeiT-B", method="Liu [16]", weight_bits="8", activation_bits="8", calibration="1024 images", mixed_precision="MP"), "86.8 81.29"),
    (dict(model="DeiT-B", method="PTQ4ViT", weight_bits="8", activation_bits="8", calibration="32 images"), "86.0 81.48"),
    (dict(model="DeiT-B", method="EasyQuant [27]", weight_bits="6", activation_bits="6", calibration="1024 images"), "64.5 75.86"),
    (dict(model="DeiT-B", method="Liu [16]", weight_bits="6", activation_bits="6", calibration="1024 images"), "64.5 77.02"),
    (dict(model="DeiT-B", method="Liu [16]", weight_bits="6", activation_bits="6", calibration="1024 images", mixed_precision="MP"), "64.3 77.47"),
    (dict(model="DeiT-B", method="PTQ4ViT", weight_bits="6", activation_bits="6", calibration="32 images"), "64.5 80.25"),
    (dict(model="DeiT-B", method="Liu [16]", weight_bits="4", activation_bits="4", calibration="1024 images", mixed_precision="MP"), "43.6 75.94"),
    (dict(model="DeiT-B", method="PTQ4ViT", weight_bits="4", activation_bits="4", calibration="32 images"), "43.0 60.91"),
    (dict(model="DeiT-B", method="PTQ4ViT+BC", weight_bits="4", activation_bits="4", calibration="32 images"), "43.0 64.39"),
], benchmark="ImageNet")
table(13, "Table 3", [dict(model=m) for m in ["ViT-S/224", "ViT-B/224", "ViT-B/384"]], [
    (fp, "81.39 84.54 86.00"),
], benchmark="ImageNet")
precisions = [dict(weight_bits=b, activation_bits=b, **top) for b in ("8", "6")]
table(13, "Table 3", precisions, [
    (dict(model="ViT-S/224", method="Base"), "80.47 70.24"),
    (dict(model="ViT-S/224", method="Hessian Guided"), "80.93 77.20"),
    (dict(model="ViT-S/224", method="Hessian Guided + Softmax Twin"), "81.11 78.57"),
    (dict(model="ViT-S/224", method="Hessian Guided + GELU Twin"), "80.84 76.93"),
    (dict(model="ViT-S/224", method="Softmax Twin + GELU Twin"), "79.25 74.07"),
    (dict(model="ViT-S/224", method="Hessian Guided + Softmax Twin + GELU Twin"), "81.00 78.63"),
    (dict(model="ViT-B/224", method="Base"), "83.90 75.67"),
    (dict(model="ViT-B/224", method="Hessian Guided"), "83.97 79.90"),
    (dict(model="ViT-B/224", method="Hessian Guided + Softmax Twin"), "84.07 80.76"),
    (dict(model="ViT-B/224", method="Hessian Guided + GELU Twin"), "84.10 80.82"),
    (dict(model="ViT-B/224", method="Softmax Twin + GELU Twin"), "83.40 78.86"),
    (dict(model="ViT-B/224", method="Hessian Guided + Softmax Twin + GELU Twin"), "84.25 81.65"),
    (dict(model="ViT-B/384", method="Base"), "85.35 46.89"),
    (dict(model="ViT-B/384", method="Hessian Guided"), "85.42 79.99"),
    (dict(model="ViT-B/384", method="Hessian Guided + Softmax Twin"), "85.67 82.01"),
    (dict(model="ViT-B/384", method="Hessian Guided + GELU Twin"), "85.60 82.21"),
    (dict(model="ViT-B/384", method="Softmax Twin + GELU Twin"), "84.35 80.86"),
    (dict(model="ViT-B/384", method="Hessian Guided + Softmax Twin + GELU Twin"), "85.89 83.19"),
], benchmark="ImageNet")
timed = [dict(calibration=n + " images", **col) for n in ("32", "128") for col in precisions + [dict(metric="quantization time", direction="lower", unit="min")]]
table(14, "Table 4", timed, [
    (dict(model="ViT-S/224/32"), "75.58 71.91 2 75.54 72.29 5"),
    (dict(model="ViT-S/224"), "81.00 78.63 3 80.99 78.44 7"),
    (dict(model="ViT-B/224"), "84.25 81.65 4 84.27 81.84 13"),
    (dict(model="ViT-B/384"), "85.83 83.35 12 85.81 83.84 43"),
    (dict(model="DeiT-S/224"), "79.47 76.28 3 79.41 76.51 7"),
    (dict(model="DeiT-B/224"), "81.48 80.25 4 81.54 80.30 16"),
    (dict(model="DeiT-B/384"), "82.97 81.55 14 83.01 81.67 52"),
    (dict(model="Swin-T/224"), "81.25 80.47 3 81.27 80.30 9"),
    (dict(model="Swin-S/224"), "83.11 82.38 8 83.15 82.38 17"),
    (dict(model="Swin-B/224"), "85.15 84.01 10 85.17 84.15 23"),
    (dict(model="Swin-B/384"), "86.39 85.39 25 86.36 85.45 69"),
], method="PTQ4ViT", hardware="Nvidia Tesla V100", benchmark="ImageNet")
coverage("Main-body Tables 1–4. Table 1 separates the reported accuracy drop from top-1 accuracy. Table 2 gives no unit for size. Checked Table 3 checkmark alignment against the PDF. Table 4 reports one time per calibration count. Excludes figures and appendix data.")
