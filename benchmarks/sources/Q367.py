# Q367 | StepbaQ: Stepping backward as Correction for Quantized Diffusion Models

table(
    8, "Table 1",
    [
        {"metric": "FID","direction": "lower","benchmark": "MS-COCO","model": "SD v1.5"},
        {"metric": "CLIP","direction": "higher","benchmark": "MS-COCO","model": "SD v1.5"},
        {"metric": "FID","direction": "lower","benchmark": "SDprompts","model": "SD v1.5"},
        {"metric": "CLIP","direction": "higher","benchmark": "SDprompts","model": "SD v1.5"},
        {"metric": "FID","direction": "lower","benchmark": "MS-COCO","model": "SDXL-Turbo"},
        {"metric": "CLIP","direction": "higher","benchmark": "MS-COCO","model": "SDXL-Turbo"},
        {"metric": "FID","direction": "lower","benchmark": "SDprompts","model": "SDXL-Turbo"},
        {"metric": "CLIP","direction": "higher","benchmark": "SDprompts","model": "SDXL-Turbo"},
    ],
    [
        ({"method": "Naive PTQ","format": "8/8","weight_bits": "8","activation_bits": "8"}, "16.69 26.93 23.66 28.16 10.48 26.93 10.12 28.05"),
        ({"method": "PTQD","format": "8/8","weight_bits": "8","activation_bits": "8"}, "16.36 26.93 23.50 28.49 9.58 27.20 10.67 28.20"),
        ({"method": "StepbaQ","format": "8/8","weight_bits": "8","activation_bits": "8"}, "12.34 27.01 16.36 28.69 9.53 27.08 9.72 28.64"),
        ({"method": "Naive PTQ","format": "4/8","weight_bits": "4","activation_bits": "8"}, "95.51 23.27 134.91 19.95 44.76 26.19 45.45 28.12"),
        ({"method": "PTQD","format": "4/8","weight_bits": "4","activation_bits": "8"}, "94.55 23.47 134.62 19.77 27.77 26.70 32.38 27.98"),
        ({"method": "StepbaQ","format": "4/8","weight_bits": "4","activation_bits": "8"}, "69.43 24.12 101.31 21.71 23.92 26.74 28.14 28.46"),
    ],

)

table(
    9, "Table 3",
    [
        {"metric": "FID","direction": "lower","benchmark": "MS-COCO"},
        {"metric": "CLIP","direction": "higher","benchmark": "MS-COCO"},
        {"metric": "FID","direction": "lower","benchmark": "SDprompts"},
        {"metric": "CLIP","direction": "higher","benchmark": "SDprompts"},
    ],
    [
        ({"method": "Q-Diffusion","format": "8/8","weight_bits": "8","activation_bits": "8"}, "8.74 26.63 9.54 29.20"),
        ({"method": "PTQD","format": "8/8","weight_bits": "8","activation_bits": "8"}, "9.07 26.58 10.22 29.18"),
        ({"method": "TFMQ-DM","format": "8/8","weight_bits": "8","activation_bits": "8"}, "8.63 26.60 9.41 29.21"),
        ({"method": "StepbaQ","format": "8/8","weight_bits": "8","activation_bits": "8"}, "8.23 26.73 8.81 29.24"),
        ({"method": "Q-Diffusion","format": "4/8","weight_bits": "4","activation_bits": "8"}, "10.04 26.59 12.50 28.93"),
        ({"method": "PTQD","format": "4/8","weight_bits": "4","activation_bits": "8"}, "10.23 26.51 11.82 28.92"),
        ({"method": "TFMQ-DM","format": "4/8","weight_bits": "4","activation_bits": "8"}, "10.37 26.48 12.73 28.76"),
        ({"method": "StepbaQ","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.61 26.68 11.19 29.02"),
    ],
    model="SD v1.4",
)

coverage("Extracted Table 1 (p. 8), Table 3 (p. 9). SD v1.4, v1.5 and SDXL-Turbo task comparisons. The component ablation remains untranscribed. Other tables, figures and appendix results remain outside this extraction.")
