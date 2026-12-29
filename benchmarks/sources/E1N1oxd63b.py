# E1N1oxd63b  Published as a conference paper at ICLR 2025

table(8, "Table 1", [
    {"metric":"Imaging Quality","direction":"higher"},
    {"metric":"Aesthetic Quality","direction":"higher"},
    {"metric":"Motion Smooth.","direction":"higher"},
    {"metric":"Dynamic Degree","direction":"higher"},
    {"metric":"BG. Consist.","direction":"higher"},
    {"metric":"Subject Consist.","direction":"higher"},
    {"metric":"Scene Consist.","direction":"higher"},
    {"metric":"Overall Consist.","direction":"higher"},
], [
    ({"method":"FP16","weight_bits":"16","activation_bits":"16"}, "63.68 57.12 96.28 56.94 96.13 90.28 39.61 26.21"),
    ({"method":"Q-Diffusion","weight_bits":"8","activation_bits":"8"}, "60.38 55.15 94.44 68.05 94.17 87.74 36.62 25.66"),
    ({"method":"Q-DiT","weight_bits":"8","activation_bits":"8"}, "60.35 55.80 93.64 68.05 94.70 86.94 32.34 26.09"),
    ({"method":"PTQ4DiT","weight_bits":"8","activation_bits":"8"}, "56.88 55.53 95.89 63.88 96.02 91.26 34.52 25.32"),
    ({"method":"SmoothQuant","weight_bits":"8","activation_bits":"8"}, "62.22 55.90 95.96 68.05 94.17 87.71 36.66 25.66"),
    ({"method":"Quarot","weight_bits":"8","activation_bits":"8"}, "60.14 53.21 94.98 66.21 95.03 85.35 35.65 25.43"),
    ({"method":"ViDiT-Q","weight_bits":"8","activation_bits":"8"}, "63.48 56.95 96.14 61.11 95.84 90.24 38.22 26.06"),
    ({"method":"Q-DiT","weight_bits":"4","activation_bits":"8"}, "23.30 29.61 97.89 4.166 97.02 91.51 0.00 4.985"),
    ({"method":"PTQ4DiT","weight_bits":"4","activation_bits":"8"}, "37.97 31.15 92.56 9.722 98.18 93.59 3.561 11.46"),
    ({"method":"SmoothQuant","weight_bits":"4","activation_bits":"8"}, "46.98 44.38 94.59 21.67 94.36 82.79 26.41 18.25"),
    ({"method":"Quarot","weight_bits":"4","activation_bits":"8"}, "44.25 43.78 92.57 66.21 94.25 84.55 28.43 18.43"),
    ({"method":"ViDiT-Q","weight_bits":"4","activation_bits":"8","mixed_precision":"Yes"}, "61.07 55.37 95.69 58.33 95.23 88.72 36.19 25.94"),
],
    model="OpenSORA",
    benchmark="VBench")

coverage("Table 1 covers all published methods and eight VBench dimensions. The authors omit failed W4A8 baselines. Figure 5 prompt results and ablations are excluded.")
