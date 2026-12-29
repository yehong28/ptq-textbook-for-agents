# 3AnRMvlVDw  Published as a conference paper at ICLR 2026

table(7, "Table 1", [
    {"metric":"Aesthetic Quality","direction":"higher"},
    {"metric":"Imaging Quality","direction":"higher"},
    {"metric":"Overall Consist.","direction":"higher"},
    {"metric":"Scene Consist.","direction":"higher"},
    {"metric":"BG. Consist.","direction":"higher"},
    {"metric":"Subject. Consist.","direction":"higher"},
    {"metric":"Dynamic Degree","direction":"higher"},
    {"metric":"Motion Smooth.","direction":"higher"},
], [
    ({"method":"BF16","weight_bits":"16","activation_bits":"16"}, "62.53 64.78 25.86 42.81 97.01 96.05 51.39 99.30"),
    ({"method":"MinMax (Jacob et al., 2018)","weight_bits":"4","activation_bits":"8"}, "59.44 60.62 25.78 36.41 97.61 95.83 52.78 98.89"),
    ({"method":"SmoothQuant (Xiao et al., 2023)","weight_bits":"4","activation_bits":"8"}, "60.50 64.47 25.56 28.85 97.72 96.29 51.39 99.05"),
    ({"method":"Quarot (Ashkboos et al., 2024)","weight_bits":"4","activation_bits":"8"}, "58.80 56.86 25.33 34.30 98.10 95.72 55.56 99.03"),
    ({"method":"ViDiT-Q (Zhao et al., 2025)","weight_bits":"4","activation_bits":"8"}, "57.01 59.74 24.77 27.11 97.37 95.16 48.61 99.06"),
    ({"method":"DVD-Quant","weight_bits":"4","activation_bits":"6"}, "62.27 64.22 25.83 33.07 97.89 96.57 58.33 99.05"),
    ({"method":"MinMax (Jacob et al., 2018)","weight_bits":"4","activation_bits":"4"}, "24.20 24.78 4.27 0.00 98.05 96.27 0.00 99.03"),
    ({"method":"SmoothQuant (Xiao et al., 2023)","weight_bits":"4","activation_bits":"4"}, "48.41 59.46 21.09 7.84 96.72 94.97 1.39 98.79"),
    ({"method":"Quarot (Ashkboos et al., 2024)","weight_bits":"4","activation_bits":"4"}, "44.85 54.30 17.33 0.94 97.69 92.64 87.5 92.22"),
    ({"method":"ViDiT-Q (Zhao et al., 2025)","weight_bits":"4","activation_bits":"4"}, "45.36 40.10 19.66 7.85 97.19 97.29 0.00 99.43"),
    ({"method":"DVD-Quant","weight_bits":"4","activation_bits":"4"}, "61.96 61.82 25.68 29.94 97.82 96.61 56.94 99.15"),
],
    model="HunyuanVideo",
    benchmark="VBench")

coverage("Table 1 includes all eight VBench metrics, the 16/16 reference, W4A8 baselines, the W4A6 proposal and W4A4 panel. Additional models, ablations and speed comparisons are omitted.")
