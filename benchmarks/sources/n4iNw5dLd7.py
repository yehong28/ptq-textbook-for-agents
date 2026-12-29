# Restoring Minority Generation in Low-Bit Diffusion Models with a Plug-in Repair
metrics = [dict(metric=m, direction=d) for m,d in (("cFID","lower"), ("sFID","lower"), ("precision","higher"), ("recall","higher"))] + [dict(metric="size", unit="MB", direction="lower")]
table(8, "Table 1", metrics, [
    (dict(method="Full Precision + SGMS"), "19.80 8.90 0.851 0.551 1179.7"),
    (dict(method="TFMQ + SGMS", weight_bits="6", activation_bits="6"), "27.89 9.38 0.775 0.511 221.2"),
    (dict(method="TFMQ + SGMS + Ours", weight_bits="6", activation_bits="6"), "19.46 7.93 0.781 0.548 240.7"),
    (dict(method="TFMQ + SGMS", weight_bits="4", activation_bits="8"), "16.07 8.21 0.774 0.574 147.4"),
    (dict(method="TFMQ + SGMS + Ours", weight_bits="4", activation_bits="8"), "15.56 7.48 0.788 0.584 166.9"),
], model="ADM", benchmark="CelebA", protocol="Minority generation at 64 × 64")
table(8, "Table 1", metrics, [
    (dict(method="Full Precision + SGMS"), "23.31 17.17 0.801 0.400 2210.1"),
    (dict(method="TFMQ + SGMS", weight_bits="6", activation_bits="6"), "36.84 23.73 0.652 0.224 414.4"),
    (dict(method="TFMQ + SGMS + Ours", weight_bits="6", activation_bits="6"), "28.33 20.69 0.752 0.304 441.4"),
    (dict(method="TFMQ + SGMS", weight_bits="4", activation_bits="8"), "28.60 18.58 0.701 0.280 276.2"),
    (dict(method="TFMQ + SGMS + Ours", weight_bits="4", activation_bits="8"), "25.42 17.49 0.782 0.348 303.2"),
], model="ADM", benchmark="LSUN Bedrooms", protocol="Minority generation at 256 × 256")
table(8, "Table 1", metrics, [
    (dict(method="Full Precision + SGMS"), "56.40 8.21 0.966 0.181 1560.8"),
    (dict(method="DMQ + SGMS", weight_bits="4", activation_bits="6"), "58.94 8.79 0.960 0.174 195.1"),
    (dict(method="DMQ + SGMS + Ours", weight_bits="4", activation_bits="6"), "52.14 5.39 0.955 0.195 218.5"),
    (dict(method="DMQ + SGMS", weight_bits="4", activation_bits="8"), "58.27 9.44 0.962 0.165 195.1"),
    (dict(method="DMQ + SGMS + Ours", weight_bits="4", activation_bits="8"), "55.40 8.58 0.961 0.175 218.5"),
], model="LDM-4", benchmark="ImageNet", protocol="Minority generation at 256 × 256")
table(8, "Table 1", metrics, [
    (dict(method="Full Precision + MG"), "37.26 13.72 0.902 0.302 1784.0"),
    (dict(method="TQ-DiT + MG", weight_bits="6", activation_bits="6"), "42.04 15.07 0.858 0.255 334.5"),
    (dict(method="TQ-DiT + MG + Ours", weight_bits="6", activation_bits="6"), "38.38 14.15 0.872 0.317 352.0"),
    (dict(method="TQ-DiT + MG", weight_bits="8", activation_bits="8"), "37.72 13.90 0.887 0.324 446.0"),
    (dict(method="TQ-DiT + MG + Ours", weight_bits="8", activation_bits="8"), "37.24 13.65 0.896 0.335 463.5"),
], model="DiT-XL/2", benchmark="ImageNet", protocol="Minority generation at 256 × 256")

table(9, "Table 2", [dict(metric=m, direction="lower" if m=="LL" else "higher") for m in ["CLIPScore", "PickScore", "ImageReward", "precision", "recall", "density", "coverage", "LL"]], [
    (dict(method="Full Precision + BnS"), "0.3143 21.310 0.261 0.676 0.711 0.734 0.1625 0.7636"),
    (dict(method="DMQ + BnS", weight_bits="4", activation_bits="6"), "0.3113 20.982 0.085 0.610 0.728 0.643 0.1369 0.7285"),
    (dict(method="DMQ + Ours + BnS", weight_bits="4", activation_bits="6"), "0.3139 21.032 0.178 0.698 0.701 0.760 0.1439 0.7195"),
    (dict(method="DMQ + BnS", weight_bits="4", activation_bits="8"), "0.3138 21.284 0.260 0.669 0.587 0.759 0.1519 0.7883"),
    (dict(method="DMQ + Ours + BnS", weight_bits="4", activation_bits="8"), "0.3148 21.303 0.263 0.682 0.601 0.767 0.1534 0.7876"),
], benchmark="MS-COCO", model="Stable Diffusion v1.4")

table(9, "Table 4", [dict(metric="sampling time", unit="s/image", direction="lower"), dict(metric="speedup", unit="×", direction="higher"), dict(metric="peak memory", unit="GB", direction="lower")], [
    (dict(method="Full precision", hardware="NVIDIA RTX A6000 48GB"), "1.290 1.00 2.45"),
    (dict(method="DMQ", hardware="NVIDIA RTX A6000 48GB", weight_bits="4", activation_bits="8"), "0.486 2.65 1.43"),
    (dict(method="DMQ + Ours", hardware="NVIDIA RTX A6000 48GB", weight_bits="4", activation_bits="8"), "0.487 2.65 1.76"),
    (dict(method="Full precision", hardware="Jetson Orin Nano 8GB"), "17.888 1.00 2.44"),
    (dict(method="DMQ", hardware="Jetson Orin Nano 8GB", weight_bits="4", activation_bits="8"), "5.155 3.47 1.42"),
    (dict(method="DMQ + Ours", hardware="Jetson Orin Nano 8GB", weight_bits="4", activation_bits="8"), "5.213 3.43 1.78"),
], model="LDM-4", benchmark="ImageNet", protocol="SGMS")
coverage("Main Tables 1, 2 and 4. Size of the repaired model includes the adapter. Grid and adapter ablation in Table 3, figures and appendix excluded.")
