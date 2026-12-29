# arXiv | 2610.36587

table(
    7, "TABLE I",
    [
        {"metric": "Final validation loss","direction": "lower"},
    ],
    [
        ({"method": "BF16","training": "AdamW, best LR 6 × 10−4"}, "4.892±0.015"),
        ({"method": "INT8 RTNE","training": "AdamW, best LR 6 × 10−4"}, "5.106±0.013"),
        ({"method": "Independent SR","training": "AdamW, best LR 6 × 10−4"}, "4.929±0.019"),
        ({"method": "S3R (Φ2D)","training": "AdamW, best LR 3 × 10−4"}, "5.055±0.017"),
        ({"method": "S3R-EC, dX-only (Φ2D)","training": "AdamW, best LR 6 × 10−4"}, "4.924±0.021"),
        ({"method": "S3R-EC, two-way (Φ2D)","training": "AdamW, best LR 6 × 10−4"}, "4.919±0.022"),
        ({"method": "S3R (Φbcast)","training": "AdamW, best LR 3.75 × 10−5 †"}, "6.239±0.026"),
        ({"method": "S3R-EC, dX-only (Φbcast)","training": "AdamW, best LR 6 × 10−4"}, "5.094±0.018"),
        ({"method": "S3R-EC, two-way (Φbcast)","training": "AdamW, best LR 6 × 10−4"}, "5.002±0.024"),
    ],
    benchmark="English C4",
    split="validation",
    model="12-layer Llama-style decoder",
    hardware="TPU v5p",
    notes="Mean ± sample std over three seeds at 2,000 steps. Best LR selected on seed 0.",
)

table(
    9, "TABLE IV",
    [
        {"model": "Llama 3.1-8B"},
        {"model": "Qwen3-8B"},
        {"model": "Gemma 3-12B"},
        {"model": "Qwen3-30B-A3B"},
        {"model": "DeepSeek-V2-Lite (16B)"},
    ],
    [
        ({"method": "BF16"}, "3862 4018 6550 6454 3659"),
        ({"method": "INT8 RTNE"}, "2926 3110 4822 7305 3842"),
        ({"method": "Independent SR (Threefry)"}, "3350 3607 5526 7914 4269"),
        ({"method": "S3R (Φ2D)"}, "2903 3104 4853 7286 3840"),
        ({"method": "S3R-EC, two-way"}, "3008 3243 4961 7621 4029"),
        ({"method": "S3R-EC, dX-only"}, "2935 3160 4911 7548 3984"),
    ],
    metric="Median step time",
    direction="lower",
    unit="ms",
    benchmark="Full training step",
    hardware="TPU v5p",
    protocol="20 steps after 12 warm-up steps, per-device batch 4, S=4096",
    notes="Forward, backward and AdamW update.",
)

coverage("Extracted TABLE I (p. 7), TABLE IV (p. 9). Validation loss and full training step times. Relative gradient error, FFN microbenchmarks and speed ratios are omitted. Other tables, figures and appendix results remain outside this extraction.")
