# 0d1gQI114C  Published as a conference paper at ICLR 2024

table(7, "Table 3", [
    {"protocol":"Mean (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Mean (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAPH","direction":"higher"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "65.78 60.32 65.92 65.42 65.65 55.23 - -"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "61.73 56.27 61.87 61.36 61.59 51.18 - -"),
    ({"method":"QDrop","weight_bits":"8","activation_bits":"8"}, "63.60 58.14 63.74 63.23 63.46 53.04 - -"),
    ({"method":"PD-Quant","weight_bits":"8","activation_bits":"8"}, "64.59 59.06 64.87 64.21 64.32 53.91 - -"),
    ({"method":"QAT ‡","weight_bits":"8","activation_bits":"8"}, "65.56 60.08 65.69 65.17 65.44 54.99 - -"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "65.60 60.12 65.64 65.14 65.55 55.11 - -"),
],
    benchmark="Waymo",
    split="val",
    model="CP-Pillar")

table(7, "Table 3", [
    {"protocol":"Mean (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Mean (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAPH","direction":"higher"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "67.67 65.25 66.29 65.79 68.04 62.35 68.69 67.61"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "63.15 60.71 62.53 62.03 63.22 57.49 63.71 62.60"),
    ({"method":"QDrop","weight_bits":"8","activation_bits":"8"}, "64.70 62.23 63.97 63.38 64.90 59.17 65.24 64.13"),
    ({"method":"PD-Quant","weight_bits":"8","activation_bits":"8"}, "66.45 64.00 65.11 64.56 66.91 61.18 67.32 66.25"),
    ({"method":"QAT ‡","weight_bits":"8","activation_bits":"8"}, "67.63 65.20 66.28 65.76 67.98 62.28 68.62 67.55"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "67.60 65.18 66.27 65.78 67.95 62.24 68.60 67.52"),
],
    benchmark="Waymo",
    split="val",
    model="CP-Voxel")

table(8, "Table 4", [
    {"protocol":"Mean (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Mean (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Cyclist (L2)","metric":"mAPH","direction":"higher"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "73.01 70.94 70.34 69.98 73.95 69.16 74.75 73.69"),
    ({"method":"Entropy","weight_bits":"8","activation_bits":"8"}, "10.54 9.44 0.06 0.06 21.88 18.86 9.69 9.41"),
    ({"method":"Max-min","weight_bits":"8","activation_bits":"8"}, "71.24 69.37 68.42 68.18 72.09 67.60 73.22 72.34"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "72.84 70.73 69.95 69.62 73.85 68.95 74.71 73.63"),
],
    benchmark="Waymo",
    split="val",
    model="FSD")

table(8, "Table 5", [
    {"protocol":"Mean (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Mean (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Vehicle (L2)","metric":"mAPH","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAP","direction":"higher"},
    {"protocol":"Pedestrian (L2)","metric":"mAPH","direction":"higher"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "65.78 60.32 65.92 65.42 65.65 55.23"),
    ({"method":"Max-min","weight_bits":"8","activation_bits":"8"}, "57.33 52.91 55.64 55.37 59.02 50.45"),
    ({"method":"+GridS","weight_bits":"8","activation_bits":"8"}, "63.66 58.39 63.37 62.87 63.96 53.91"),
    ({"method":"+TGPL","weight_bits":"8","activation_bits":"8"}, "64.81 59.40 65.12 64.53 64.50 54.27"),
    ({"method":"+Round","weight_bits":"8","activation_bits":"8"}, "65.60 60.12 65.64 65.14 65.55 55.11"),
],
    benchmark="Waymo",
    split="val",
    model="CP-Pillar")

coverage("Tables 3–5 cover the Waymo validation comparisons and component ablation. Missing cyclist entries are retained. Earlier range and design studies and inference speed are excluded.")
