# CtFSOlrjth  Published as a conference paper at ICLR 2026

table(7, "Table 1", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
], [
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"32"}, "5.65 -"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"32"}, "5.08 4.98"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"32"}, "4.73 -"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"32"}, "4.28 4.56"),
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"8"}, "5.14 -"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"8"}, "4.98 5.68"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"8"}, "4.78 -"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "4.32 4.61"),
],
    model="DDIM",
    benchmark="CIFAR-10 32 × 32")

table(7, "Table 2", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"Precision","direction":"higher"},
    {"metric":"Recall","direction":"higher"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "2.98 7.09 – –"),
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"32"}, "4.83 7.94 – –"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"32"}, "4.20 7.66 – –"),
    ({"method":"PTQD (He et al., 2023b)","weight_bits":"4","activation_bits":"32"}, "4.42 7.88 – –"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"32"}, "3.60 7.61 65.92 44.88"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"32"}, "3.14 7.22 66.11 45.50"),
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"8"}, "20.72 54.30 – –"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"8"}, "6.40 17.93 – –"),
    ({"method":"PTQD (He et al., 2023b)","weight_bits":"4","activation_bits":"8"}, "5.94 15.16 – –"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"8"}, "3.68 7.65 65.89 44.99"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "3.26 7.40 66.05 45.20"),
],
    model="LDM-4",
    benchmark="LSUN-Bedrooms 256 × 256")

coverage("Table 1 and the LSUN-Bedrooms half of Table 2 are included. The ImageNet half has interleaved FID and sFID cells and was excluded along with the later ablations.")
