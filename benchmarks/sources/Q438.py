# Q438 | AccuQuant: Simulating Multiple Denoising Steps for Quantizing Diffusion Models

table(
    7, "Table 1",
    [
        {"metric": "IS","direction": "higher"},
        {"metric": "FID","direction": "lower"},
        {"metric": "FID2FP32","direction": "lower"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "9.09 4.26 0.00"),
        ({"method": "Q-Diffusion [25]","format": "6/6","weight_bits": "6","activation_bits": "6"}, "8.63 30.46 35.24"),
        ({"method": "TFMQ-DM† [19]","format": "6/6","weight_bits": "6","activation_bits": "6"}, "8.94 7.84 3.64"),
        ({"method": "Ours","format": "6/6","weight_bits": "6","activation_bits": "6"}, "9.18 5.79 3.30"),
        ({"method": "Q-Diffusion [25]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.12 4.93 3.26"),
        ({"method": "TFMQ-DM† [19]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "8.89 5.52 1.52"),
        ({"method": "TAC [54]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.15 4.89 -"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.06 4.75 1.15"),
        ({"method": "Q-Diffusion [25]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "9.47 25.35 30.66"),
        ({"method": "TFMQ-DM† [19]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "9.15 11.04 7.39"),
        ({"method": "Ours","format": "4/6","weight_bits": "4","activation_bits": "6"}, "8.99 7.07 3.94"),
        ({"method": "Q-Diffusion [25]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "8.53 17.31 13.94"),
        ({"method": "TFMQ-DM† [19]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "8.40 28.47 26.96"),
        ({"method": "TAC [54]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "8.86 9.55 -"),
        ({"method": "Ours","format": "3/8","weight_bits": "3","activation_bits": "8"}, "8.76 9.03 5.15"),
        ({"method": "Q-Diffusion [25]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "7.51 40.94 42.74"),
        ({"method": "TFMQ-DM† [19]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "8.34 29.29 27.11"),
        ({"method": "TAC [54]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "8.27 31.88 -"),
        ({"method": "Ours","format": "3/6","weight_bits": "3","activation_bits": "6"}, "8.65 9.89 6.69"),
    ],
    model="DDIM",
    benchmark="CIFAR-10",
    protocol="(steps=100)",
)

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "FID2FP32","direction": "lower"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "3.91 10.10 0.00"),
        ({"method": "Q-Diffusion [25]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "4.49 10.36 0.79"),
        ({"method": "TFMQ-DM† [19]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "8.43 19.83 10.14"),
        ({"method": "TAC [54]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "3.81 - -"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8"}, "3.99 10.67 0.66"),
        ({"method": "Q-Diffusion [25]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "45.24 25.96 40.58"),
        ({"method": "TFMQ-DM† [19]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "8.60 20.77 10.07"),
        ({"method": "Ours","format": "4/6","weight_bits": "4","activation_bits": "6"}, "7.47 11.07 4.84"),
        ({"method": "Q-Diffusion [25]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "5.68 11.25 1.49"),
        ({"method": "TFMQ-DM† [19]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "9.03 21.77 10.48"),
        ({"method": "TAC [54]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "7.78 - -"),
        ({"method": "Ours","format": "3/8","weight_bits": "3","activation_bits": "8"}, "5.04 10.95 1.26"),
        ({"method": "Q-Diffusion [25]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "47.49 27.97 42.27"),
        ({"method": "TFMQ-DM† [19]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "9.84 14.20 10.19"),
        ({"method": "Ours","format": "3/6","weight_bits": "3","activation_bits": "6"}, "8.91 12.58 5.79"),
    ],
    model="LDM-8",
    benchmark="LSUN-Churches",
    protocol="(steps=500)",
)

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "FID2FP32","direction": "lower"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "3.04 7.07 0.00"),
        ({"method": "Q-Diffusion [25]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "5.46 7.92 1.92"),
        ({"method": "TFMQ-DM† [19]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "7.33 12.68 4.59"),
        ({"method": "TAC [54]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "4.94 - -"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8"}, "4.03 7.81 1.07"),
        ({"method": "Q-Diffusion [25]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "11.98 14.02 7.54"),
        ({"method": "TFMQ-DM† [19]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "11.32 11.62 7.64"),
        ({"method": "TAC [54]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "5.14 - -"),
        ({"method": "Ours","format": "3/8","weight_bits": "3","activation_bits": "8"}, "4.18 10.45 1.14"),
    ],
    model="LDM-4",
    benchmark="LSUN-Bedrooms",
    protocol="(steps=200)",
)

table(
    8, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "IS","direction": "higher"},
        {"metric": "FID2FP32","direction": "lower"},
        {"metric": "LPIPS","direction": "lower"},
        {"metric": "PSNR","direction": "higher"},
        {"metric": "SSIM","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "11.13 7.85 368.19 0.00 0.00 0.00 0.00"),
        ({"method": "Q-Diffusion [25]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.55 13.50 339.44 1.71 0.1912 23.6703 0.8391"),
        ({"method": "PTQD [14]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.99 8.43 361.95 0.84 0.1598 24.0672 0.8614"),
        ({"method": "TFMQ-DM [19]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.80 7.19 358.38 1.25 0.1702 23.6309 0.8567"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8"}, "9.39 7.41 356.48 0.65 0.1585 24.4338 0.8713"),
        ({"method": "Q-Diffusion [25]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "7.57 12.43 266.65 11.26 0.3741 18.4588 0.6532"),
        ({"method": "PTQD [14]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "7.75 9.51 308.47 6.30 0.3446 19.2485 0.6728"),
        ({"method": "TFMQ-DM [19]","format": "3/8","weight_bits": "3","activation_bits": "8"}, "7.96 8.77 295.46 4.47 0.3942 16.8180 0.7200"),
        ({"method": "Ours","format": "3/8","weight_bits": "3","activation_bits": "8"}, "6.61 8.65 301.06 3.86 0.2937 19.9392 0.7649"),
        ({"method": "Q-Diffusion [25]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "28.83 39.30 99.55 41.25 0.4666 17.9855 0.6358"),
        ({"method": "PTQD [14]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "9.15 11.42 244.43 13.85 0.3852 18.1508 0.6662"),
        ({"method": "TFMQ-DM [19]","format": "3/6","weight_bits": "3","activation_bits": "6"}, "8.17 10.71 237.32 10.06 0.3928 17.4886 0.7183"),
        ({"method": "Ours","format": "3/6","weight_bits": "3","activation_bits": "6"}, "5.95 8.61 282.87 6.31 0.3296 19.0135 0.7296"),
    ],
    model="LDM-4",
    benchmark="ImageNet",
    protocol="(steps=20)",
)

table(
    8, "Table 3",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "FID2FP32","direction": "lower"},
        {"metric": "CLIP Score","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","format": "32/32","weight_bits": "32","activation_bits": "32"}, "27.50 0.00 26.46"),
        ({"method": "Q-Diffusion [25]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "27.87 20.42 26.15"),
        ({"method": "PTQ4DM [45]","format": "4/8","weight_bits": "4","activation_bits": "8"}, "25.64 17.73 26.25"),
        ({"method": "PCR [50]","format": "4/8.1 (MP)"}, "23.86 14.39 26.35"),
        ({"method": "PCR [50]","format": "4/8.4 (MP)"}, "22.04 14.25 26.48"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8"}, "22.73 10.99 26.85"),
    ],
    model="Stable Diffusion v1.4",
    benchmark="MS-COCO",
    protocol="(steps=50)",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8), Table 3 (p. 8). The dagger on TFMQ-DM identifies the modified comparison. Mixed-precision PCR labels are literal. Later ablations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
