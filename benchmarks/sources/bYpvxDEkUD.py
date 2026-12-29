# ICLR | bYpvxDEkUD

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "IS","direction": "higher"},
        {"metric": "PSNR","direction": "higher"},
        {"metric": "SSIM","direction": "higher"},
        {"metric": "LPIPS","direction": "lower"},
    ],
    [
        ({"method": "FP16 Reference","format": "16/16","weight_bits": "16","activation_bits": "16","model": "DiT-XL/2","benchmark": "ImageNet (50,000 samples)"}, "2.27 4.60 278.24 - - -"),
        ({"method": "ViDiT-Q Host","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "DiT-XL/2","benchmark": "ImageNet (50,000 samples)"}, "5.32 6.48 248.50 19.59 0.680 0.286"),
        ({"method": "ViDiT-Q Host + TeleQuant","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "DiT-XL/2","benchmark": "ImageNet (50,000 samples)"}, "4.65 5.82 254.10 19.91 0.708 0.262"),
        ({"method": "FP16 Reference","format": "16/16","weight_bits": "16","activation_bits": "16","model": "PixArt-Σ","benchmark": "coco_1024"}, "7.24 7.65 238.50 - - -"),
        ({"method": "ViDiT-Q Host","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "PixArt-Σ","benchmark": "coco_1024"}, "8.42 9.15 224.60 15.25 0.590 0.448"),
        ({"method": "ViDiT-Q Host + TeleQuant","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "PixArt-Σ","benchmark": "coco_1024"}, "7.55 8.48 229.80 16.88 0.611 0.400"),
        ({"method": "FP16 Reference","format": "16/16","weight_bits": "16","activation_bits": "16","model": "SDXL","benchmark": "MJHQ (5,000 prompts)"}, "12.54 9.42 214.60 - - -"),
        ({"method": "SVDQuant Host","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "SDXL","benchmark": "MJHQ (5,000 prompts)"}, "14.86 11.70 195.42 21.02 0.745 0.288"),
        ({"method": "SVDQuant Host + TeleQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "SDXL","benchmark": "MJHQ (5,000 prompts)"}, "13.95 11.02 200.18 22.46 0.808 0.264"),
    ],

)

table(
    7, "Table 2",
    [
        {"metric": "Imaging","direction": "higher"},
        {"metric": "Motion","direction": "higher"},
        {"metric": "Background","direction": "higher"},
        {"metric": "Subject","direction": "higher"},
        {"metric": "Human","direction": "higher"},
        {"metric": "Overall","direction": "higher"},
    ],
    [
        ({"method": "FP16 Reference","format": "16/16","weight_bits": "16","activation_bits": "16"}, "63.68 96.28 96.13 90.28 88.50 26.21"),
        ({"method": "ViDiT-Q Baseline","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "63.48 96.14 95.84 90.24 88.10 26.06"),
        ({"method": "ViDiT-Q Host","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "61.07 95.69 95.23 88.72 85.40 25.94"),
        ({"method": "ViDiT-Q + TeleQuant","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "62.42 96.15 96.10 90.15 87.12 26.05"),
    ],
    benchmark="VBench",
    model="Open-Sora 1.2",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7). Image generation compares the baseline host and the same host with TeleQuant. Trajectory fidelity is omitted. Other tables, figures and appendix results remain outside this extraction.")
