# FDdOD3qwS7  Published as a conference paper at ICLR 2026

table(8, "Table 1", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
], [
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"32"}, "5.65 -"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"32"}, "5.08 4.98"),
    ({"method":"APQ-DM (Wang et al., 2024)","weight_bits":"4","activation_bits":"32"}, "9.96 7.63"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"32"}, "4.73 -"),
    ({"method":"TCAQ-DM (Huang et al., 2025)","weight_bits":"4","activation_bits":"32"}, "4.28 -"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"32"}, "4.21 4.47"),
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"4","activation_bits":"8"}, "5.14 -"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"4","activation_bits":"8"}, "4.98 5.68"),
    ({"method":"APQ-DM (Wang et al., 2024)","weight_bits":"4","activation_bits":"8"}, "12.2 7.66"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"4","activation_bits":"8"}, "4.78 -"),
    ({"method":"TCAQ-DM (Huang et al., 2025)","weight_bits":"4","activation_bits":"8"}, "4.59 -"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "4.25 4.46"),
    ({"method":"PTQ4DM (Shang et al., 2023)","weight_bits":"8","activation_bits":"8"}, "5.69 -"),
    ({"method":"Q-Diffusion (Li et al., 2023)","weight_bits":"8","activation_bits":"8"}, "4.78 4.75"),
    ({"method":"APQ-DM (Wang et al., 2024)","weight_bits":"8","activation_bits":"8"}, "6.34 4.44"),
    ({"method":"TFMQ-DM (Huang et al., 2024)","weight_bits":"8","activation_bits":"8"}, "4.24 -"),
    ({"method":"TCAQ-DM (Huang et al., 2025)","weight_bits":"8","activation_bits":"8"}, "4.09 -"),
    ({"method":"Ours","weight_bits":"8","activation_bits":"8"}, "4.15 4.36"),
],
    benchmark="CIFAR-10 32 × 32",
    model="DDIM")

coverage("Table 1 includes the three precision panels on CIFAR-10. The additional unconditional and class-conditional comparisons and ablations are omitted.")
