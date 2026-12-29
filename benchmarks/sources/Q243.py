# Q243  Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models

table(8, "Table 1", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"CLIP","direction":"higher"},
    {"metric":"IR","direction":"higher"},
    {"metric":"PSNR","direction":"higher"},
], [
    ({"method":"FP16","format":"FP16"}, "11.49 9.99 104.74 31.91 0.134 -"),
    ({"method":"Q-Diffusion","weight_bits":"4","activation_bits":"8"}, "10.68 13.71 101.95 31.97 -0.014 22.84"),
    ({"method":"Q-Diffusion w/PTQD","weight_bits":"4","activation_bits":"8"}, "10.32 12.39 100.84 31.89 -0.031 23.13"),
    ({"method":"Q-Diffusion w/ours (DNS)","weight_bits":"4","activation_bits":"8"}, "9.81 9.42 102.40 31.91 0.015 23.10"),
],
    benchmark="ImageNet",
    model="LDM-4",
    protocol="Class-conditional generation, 30,000 images")

table(8, "Table 1", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"CLIP","direction":"higher"},
    {"metric":"IR","direction":"higher"},
    {"metric":"PSNR","direction":"higher"},
], [
    ({"method":"FP16","format":"FP16"}, "9.81 21.11 76.09 29.84 -0.349 -"),
    ({"method":"PTQ4DiT","weight_bits":"4","activation_bits":"8"}, "9.83 17.52 70.79 29.92 -0.508 17.42"),
    ({"method":"PTQ4DiT w/PTQD","weight_bits":"4","activation_bits":"8"}, "14.01 17.13 64.67 29.73 -0.609 16.32"),
    ({"method":"PTQ4DiT w/ours (DNS)","weight_bits":"4","activation_bits":"8"}, "8.51 16.64 72.65 30.01 -0.484 17.43"),
],
    benchmark="ImageNet",
    model="DiT-XL",
    protocol="Class-conditional generation, 30,000 images")

table(8, "Table 1", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"CLIP","direction":"higher"},
    {"metric":"IR","direction":"higher"},
    {"metric":"PSNR","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16"}, "22.64 54.23 24.15 29.30 0.900 -"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4","mixed_precision":"W16A16 LoRA"}, "22.95 53.64 23.80 29.21 0.877 22.21"),
    ({"method":"SVDQuant w/ours (DNS)","weight_bits":"4","activation_bits":"4","mixed_precision":"W16A16 LoRA"}, "22.78 53.15 24.01 29.21 0.890 21.92"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4","mixed_precision":"W6A16 LoRA"}, "27.16 58.15 22.68 28.89 0.693 16.17"),
    ({"method":"SVDQuant w/ours (DNS)","weight_bits":"4","activation_bits":"4","mixed_precision":"W6A16 LoRA"}, "26.22 57.36 23.58 29.01 0.709 15.87"),
],
    benchmark="MJHQ-30K",
    model="FLUX.1",
    protocol="Text-to-image generation, 10,000 images")

coverage("All six metrics in Table 1 are included, retaining negative image rewards and the separate LoRA precisions. Figures and supplementary evaluations are excluded.")
