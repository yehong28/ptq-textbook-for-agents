# Q462 | Vector Quantization in the Brain: Grid-like Codes in World Models

table(
    8, "Table 1",
    [
        {"metric": "FID reconstruction","direction": "lower"},
        {"metric": "FID prediction","direction": "lower"},
        {"metric": "PSNR reconstruction","direction": "higher"},
        {"metric": "PSNR prediction","direction": "higher"},
    ],
    [
        ({"model": "Resnet","method": "GCQ","protocol": "3 × 80 × 40, 330M parameters"}, "48.05 48.57 25.70 25.59"),
        ({"model": "Hybrid","method": "GCQ","protocol": "3 × 80 × 40, 64M parameters"}, "21.29 22.31 29.07 28.54"),
        ({"model": "Hybrid","method": "GCQ","protocol": "3 × 128 × 128, 140M parameters"}, "41.55 41.91 26.31 25.59"),
        ({"model": "ViT","method": "GCQ","protocol": "3 × 80 × 40, 90M parameters"}, "13.27 13.92 31.32 31.34"),
        ({"model": "ViT","method": "GCQ","protocol": "3 × 128 × 128, 112M parameters"}, "42.56 43.41 27.82 27.77"),
    ],
    benchmark="Street View",
)

table(
    8, "Table 2",
    [
        {"metric": "FID prediction","direction": "lower"},
        {"metric": "PSNR prediction","direction": "higher"},
    ],
    [
        ({"method": "GCQ (fixed)"}, "43.41 27.77"),
        ({"method": "GCQ (learnable)"}, "47.76 24.48"),
    ],
    benchmark="Street View",
    model="GCQ",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Image model comparisons and fixed versus learnable codes. Horizon and planning plots are excluded. Other tables, figures and appendix results remain outside this extraction.")
