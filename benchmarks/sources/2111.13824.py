# FQ-ViT
def scheme(method, width):
    w, a, attn = width.split("/")
    return dict(method=method, weight_bits=w, activation_bits=a, format=width,
                protocol="Attention maps " + attn + " bits" if "∗" not in method else "LayerNorm and Softmax not quantized")


table(5, "Table 1", [dict(model=m) for m in "DeiT-T DeiT-S DeiT-B ViT-B ViT-L Swin-T Swin-S Swin-B".split()], [
    (scheme("Full Precision", "32/32/32"), "72.21 79.85 81.85 84.53 85.81 81.35 83.20 83.60"),
    (scheme("MinMax", "8/8/8"), "70.94 75.05 78.02 23.64 3.37 64.38 74.37 25.58"),
    (scheme("EMA", "8/8/8"), "71.17 75.71 78.82 30.30 3.53 70.81 75.05 28.00"),
    (scheme("Percentile", "8/8/8"), "71.47 76.57 78.37 46.69 5.85 78.78 78.12 40.93"),
    (scheme("OMSE", "8/8/8"), "71.30 75.03 79.57 73.39 11.32 79.30 78.96 48.55"),
    (scheme("Bit-Split∗", "8/8/8"), "- 77.06 79.42 - - - - -"),
    (scheme("PTQ for ViT∗", "8/8/8"), "- 77.47 80.48 - - - - -"),
    (scheme("FQ-ViT", "8/8/8"), "71.61 79.17 81.20 83.31 85.03 80.51 82.71 82.97"),
    (scheme("FQ-ViT", "8/8/4"), "71.07 78.40 80.85 82.68 84.89 80.04 82.47 82.38"),
], benchmark="ImageNet", metric="top-1 accuracy", direction="higher")
table(6, "Table 2", [dict(model=m + " / Swin-S") for m in ["Mask R-CNN", "Cascade Mask R-CNN"]], [
    (scheme("Full Precision", "32/32/32"), "48.5 52.0"),
    (scheme("MinMax", "8/8/8"), "32.8 35.2"),
    (scheme("EMA", "8/8/8"), "37.9 40.4"),
    (scheme("Percentile", "8/8/8"), "41.6 44.7"),
    (scheme("OMSE", "8/8/8"), "42.6 44.9"),
    (scheme("FQ-ViT", "8/8/8"), "47.8 51.4"),
    (scheme("FQ-ViT", "8/8/4"), "47.2 50.8"),
], benchmark="COCO", metric="bbox mAP", direction="higher")
table(6, "Table 3", [dict(metric="BitOPs", direction="lower", unit="G"), dict(metric="accuracy", direction="higher", unit="%")], [
    (dict(method="Full Precision"), "- 84.53"),
    (scheme("Baseline #8", "8/8/8"), "1118.51 23.64"),
    (scheme("Baseline #8 + PTF", "8/8/8"), "1118.52 83.31"),
    (scheme("Baseline #4 + PTF", "8/8/4"), "1118.34 7.96"),
    (scheme("Baseline #4 + PTF + LIS", "8/8/4"), "1117.76 82.68"),
], model="ViT-B", benchmark="ImageNet", split="validation")
coverage("Main-body Tables 1–3. Format triples are W/A/Attn, where Attn refers to attention maps. The asterisk exempts LayerNorm and Softmax. Excludes plots and appendix data.")
