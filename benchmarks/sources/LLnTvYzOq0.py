# LLnTvYzOq0  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"metric":"Imaging Quality","direction":"higher"},
    {"metric":"Aesthetic Quality","direction":"higher"},
    {"metric":"Overall Consistency","direction":"higher"},
    {"metric":"Motion Smoothness","direction":"higher"},
    {"metric":"Dynamic Degree","direction":"higher"},
    {"metric":"BG. Consist.","direction":"higher"},
    {"metric":"Subject Consist.","direction":"higher"},
    {"metric":"Scene Consist.","direction":"higher"},
], [
    ({"method":"BF16","weight_bits":"16","activation_bits":"16"}, "68.33 67.97 27.18 98.27 68.89 95.82 96.24 57.21"),
    ({"method":"PTQ4DiT","weight_bits":"4","activation_bits":"4"}, "56.52 46.31 19.43 94.31 9.72 94.54 91.62 18.75"),
    ({"method":"Q-DiT","weight_bits":"4","activation_bits":"4"}, "63.96 61.20 25.81 96.80 45.56 95.41 91.93 52.33"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4"}, "67.71 67.12 27.00 97.50 61.11 95.24 95.51 56.76"),
    ({"method":"ConvRot","weight_bits":"4","activation_bits":"4"}, "66.31 65.84 27.31 96.74 62.50 94.94 93.99 58.64"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "67.92 67.42 27.32 98.07 61.11 94.63 95.65 59.88"),
],
    model="SANA-Video",
    benchmark="VBench")

coverage("Table 2 covers eight VBench dimensions for SANA-Video. Image generation, efficiency and ablation panels are omitted.")
