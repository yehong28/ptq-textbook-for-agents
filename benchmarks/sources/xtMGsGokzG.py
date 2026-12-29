# Rotation Is Token-Blind: A Structural Criterion for Post-Training Quantization of Feed-Forward Geometry Transformers
avg = "ETH3D, SN++v2 and TAV2 average"
table(7, "Table 1", [dict(protocol=f"{n} frames") for n in [2,8,16]], [
    (dict(method="Full Prec.", weight_bits="16", activation_bits="16"), "98.9 99.2 98.8"),
    (dict(method="RTN", weight_bits="4", activation_bits="8"), "91.8 89.2 88.1"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="8"), "96.9 94.9 94.1"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="8"), "98.5 98.5 98.1"),
    (dict(method="QMapAnything", weight_bits="4", activation_bits="8"), "98.6 98.6 98.1"),
    (dict(method="RTN", weight_bits="4", activation_bits="4"), "71.8 55.3 51.0"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4"), "73.5 56.2 51.4"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4"), "88.0 84.8 83.7"),
    (dict(method="QMapAnything", weight_bits="4", activation_bits="4"), "92.8 87.4 86.5"),
], model="MapAnything", benchmark=avg, metric="Pose AUC@30°", direction="higher")
table(8, "Table 2", [dict(metric=m,direction="higher" if i in [2,4,6] else "lower") for i,m in enumerate([
        "Scale rel", "Points rel", "Points τ", "Pose ATE", "Pose AUC", "Depth rel", "Depth τ", "Rays err °"])], [
    (dict(method="Full Prec.", weight_bits="16", activation_bits="16"), "0.05 0.06 60.3 0.01 98.9 0.06 57.3 0.19"),
    (dict(method="RTN", weight_bits="4", activation_bits="8"), "0.10 0.09 43.1 0.02 91.8 0.08 37.4 0.57"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="8"), "0.06 0.07 52.5 0.02 96.9 0.06 48.1 0.34"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="8"), "0.05 0.06 59.1 0.01 98.5 0.06 55.2 0.22"),
    (dict(method="QMapAnything", weight_bits="4", activation_bits="8"), "0.05 0.06 59.2 0.01 98.6 0.06 56.0 0.19"),
    (dict(method="RTN", weight_bits="4", activation_bits="4"), "0.48 0.30 13.0 0.11 73.3 0.29 9.2 5.86"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4"), "0.35 0.32 10.1 0.09 73.5 0.29 8.7 3.05"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4"), "0.20 0.18 33.2 0.05 83.1 0.15 34.5 0.71"),
    (dict(method="QMapAnything", weight_bits="4", activation_bits="4"), "0.12 0.09 43.4 0.02 92.7 0.07 41.0 0.45"),
], model="MapAnything", benchmark=avg, protocol="Two-view reconstruction")
table(9, "Table 4", [dict(metric="Latency relative to FP32",unit="×",direction="lower"),
                     dict(metric="Pose AUC@30°",direction="higher")], [
    (dict(method="Baseline", format="FP32"), "1.00 98.9"),
    (dict(method="AMP", format="BF16"), "0.52 98.7"),
    (dict(method="Naive", weight_bits="8", activation_bits="8"), "0.32 91.9"),
    (dict(method="QMapAnything", weight_bits="8", activation_bits="8"), "0.32 98.9"),
], model="MapAnything", benchmark="TAV2", protocol="Two-view 518×518")
coverage("Tables 1, 2 and 4. Pose AUC entries differ across camera pose and reconstruction tables and are preserved as printed. Component and audit tables excluded.")
