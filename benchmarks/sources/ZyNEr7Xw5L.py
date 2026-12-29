# ICLR | ZyNEr7Xw5L

table(
    8, "Table 2",
    [
        {"metric": "IS","direction": "higher","benchmark": "MS-COCO"},
        {"metric": "FID","direction": "lower","benchmark": "MS-COCO"},
        {"metric": "CLIP","direction": "higher","benchmark": "MS-COCO"},
        {"benchmark": "PartiPrompts","metric": "CLIP","direction": "higher"},
    ],
    [
        ({"method": "Full Precision","format": "32/32","weight_bits": "32","activation_bits": "32","model": "SD v1.4"}, "36.52 14.44 0.298 0.293"),
        ({"method": "Q-Diff","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SD v1.4"}, "27.65 26.12 0.273 0.275"),
        ({"method": "TFMQ","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SD v1.4"}, "32.79 18.85 0.286 0.286"),
        ({"method": "DGQ (#groups=8)","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SD v1.4"}, "35.38 13.26 0.297 0.292"),
        ({"method": "DGQ (#groups=16)","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SD v1.4"}, "35.22 13.15 0.297 0.292"),
        ({"method": "Q-Diff","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SD v1.4"}, "4.12 221.76 0.080 0.120"),
        ({"method": "TFMQ","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SD v1.4"}, "6.57 175.16 0.146 0.178"),
        ({"method": "DGQ (#groups=8)","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SD v1.4"}, "22.65 37.76 0.268 0.277"),
        ({"method": "DGQ (#groups=16)","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SD v1.4"}, "24.77 31.36 0.273 0.279"),
        ({"method": "Q-Diff","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SD v1.4"}, "26.52 28.06 0.269 0.271"),
        ({"method": "TFMQ","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SD v1.4"}, "30.85 19.98 0.281 0.281"),
        ({"method": "DGQ (#groups=8)","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SD v1.4"}, "33.91 13.28 0.294 0.289"),
        ({"method": "DGQ (#groups=16)","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SD v1.4"}, "33.56 13.74 0.294 0.288"),
        ({"method": "Q-Diff","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SD v1.4"}, "3.37 242.75 0.072 0.108"),
        ({"method": "TFMQ","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SD v1.4"}, "5.24 229.64 0.127 0.155"),
        ({"method": "DGQ (#groups=8)","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SD v1.4"}, "20.14 51.94 0.257 0.272"),
        ({"method": "DGQ (#groups=16)","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SD v1.4"}, "22.17 43.66 0.263 0.274"),
        ({"method": "Full Precision","format": "32/32","weight_bits": "32","activation_bits": "32","model": "SDXL Turbo (4 steps)"}, "35.97 21.25 0.308 0.309"),
        ({"method": "TFMQ","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SDXL Turbo (4 steps)"}, "12.24 111.69 0.067 0.069"),
        ({"method": "DGQ (#groups=8)","format": "8/8","weight_bits": "8","activation_bits": "8","model": "SDXL Turbo (4 steps)"}, "34.79 22.46 0.299 0.294"),
        ({"method": "TFMQ","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SDXL Turbo (4 steps)"}, "4.27 163.02 -0.002 0.025"),
        ({"method": "DGQ (#groups=8)","format": "8/6","weight_bits": "8","activation_bits": "6","model": "SDXL Turbo (4 steps)"}, "28.56 34.31 0.251 0.223"),
        ({"method": "TFMQ","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SDXL Turbo (4 steps)"}, "13.00 109.56 0.068 0.069"),
        ({"method": "DGQ (#groups=8)","format": "4/8","weight_bits": "4","activation_bits": "8","model": "SDXL Turbo (4 steps)"}, "28.33 29.22 0.289 0.291"),
        ({"method": "TFMQ","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SDXL Turbo (4 steps)"}, "1.99 270.45 0.022 0.049"),
        ({"method": "DGQ (#groups=8)","format": "4/6","weight_bits": "4","activation_bits": "6","model": "SDXL Turbo (4 steps)"}, "22.93 45.00 0.245 0.226"),
    ],

)

coverage("Extracted Table 2 (p. 8). The model panels retain the reported group labels. Model size, BOPs and component comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
