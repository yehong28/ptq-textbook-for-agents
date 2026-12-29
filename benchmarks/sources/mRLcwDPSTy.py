# Chameleon: Dynamic Format Adapter for Efficient Diffusion
metrics = [
    dict(metric="Clean-FID", direction="lower", split="val2014 reference"),
    dict(metric="CLIP score", direction="higher", evaluator="ViT-L/14", unit="cosine ×100"),
]
common = dict(benchmark="COCO-2014", notes="24,576 prompts, one image per caption.")
fp = dict(method="FP16 baseline", weight_bits="16", activation_bits="16", mixed_precision=None)

def q(method, w):
    return dict(method=method, weight_bits=w, activation_bits="8")

table(8, "Table 1", metrics, [
    (fp, "16.16 26.88"),
    (q("Q-Diffusion", "8"), "14.70 26.77"),
    (q("PTQ4DM", "8"), "14.65 26.68"),
    (q("Chameleon", "8"), "14.23 26.70"),
    (q("Q-Diffusion", "4"), "21.41 26.27"),
    (q("PTQ4DM", "4"), "21.82 26.21"),
    (q("Chameleon", "4"), "14.43 26.64"),
], model="SDXL", protocol="50 steps, CFG 7.5, 1024 × 1024", **common)
table(8, "Table 1", metrics, [
    (fp, "21.63 26.63"),
    (q("MixDQ", "8"), "21.43 26.64"),
    (q("Chameleon", "8"), "20.93 26.62"),
    (q("MixDQ", "4"), "24.50 25.88"),
    (q("Chameleon", "4"), "21.29 26.85"),
], model="SDXL-Turbo", protocol="1 step, no CFG, 512 × 512", mixed_precision="Nine up-block conv shortcut layers stay FP16", **common)
table(8, "Table 1", metrics, [
    (fp, "27.63 25.99"),
    (q("Q-DiT", "8"), "27.69 25.99"),
    (dict(q("Chameleon", "8"), group_size="32"), "24.33 25.81"),
    (q("Q-DiT", "4"), "23.53 25.73"),
    (dict(q("Chameleon", "4"), group_size="32"), "22.24 26.09"),
], model="PixArt-α", protocol="20 steps, CFG 4.5, 1024 × 1024", **common)
coverage("All three backbones in main Table 1 including FP16 and PTQ baselines. Other inline analysis, figures and appendix excluded.")
