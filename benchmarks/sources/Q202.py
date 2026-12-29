# Q202  Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion Models

table(7, "Table 1", [
    {"benchmark":"MJHQ","metric":"FID","direction":"lower"},
    {"benchmark":"MJHQ","metric":"IR","direction":"higher"},
    {"benchmark":"MJHQ","metric":"LPIPS","direction":"lower"},
    {"benchmark":"MJHQ","metric":"PSNR","direction":"higher"},
    {"benchmark":"sDCI","metric":"FID","direction":"lower"},
    {"benchmark":"sDCI","metric":"IR","direction":"higher"},
    {"benchmark":"sDCI","metric":"LPIPS","direction":"lower"},
    {"benchmark":"sDCI","metric":"PSNR","direction":"higher"},
], [
    ({"method":"FP16"}, "16.6 0.729 - - 22.5 0.573 - -"),
    ({"method":"TensorRT","weight_bits":"8","activation_bits":"8"}, "20.2 0.591 0.247 22.0 25.4 0.453 0.265 21.7"),
    ({"method":"SVDQuant","weight_bits":"8","activation_bits":"8"}, "16.6 0.718 0.119 26.4 22.4 0.574 0.129 25.9"),
    ({"method":"SVDQuant + TCEC","weight_bits":"8","activation_bits":"8"}, "16.0 0.728 0.092 27.3 22.0 0.580 0.103 26.7"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4"}, "20.6 0.601 0.288 21.0 26.3 0.477 0.307 20.7"),
    ({"method":"SVDQuant + TCEC","weight_bits":"4","activation_bits":"4"}, "18.1 0.652 0.249 21.9 23.4 0.513 0.259 21.9"),
],
    model="SDXL")

table(7, "Table 1", [
    {"benchmark":"MJHQ","metric":"FID","direction":"lower"},
    {"benchmark":"MJHQ","metric":"IR","direction":"higher"},
    {"benchmark":"MJHQ","metric":"LPIPS","direction":"lower"},
    {"benchmark":"MJHQ","metric":"PSNR","direction":"higher"},
    {"benchmark":"sDCI","metric":"FID","direction":"lower"},
    {"benchmark":"sDCI","metric":"IR","direction":"higher"},
    {"benchmark":"sDCI","metric":"LPIPS","direction":"lower"},
    {"benchmark":"sDCI","metric":"PSNR","direction":"higher"},
], [
    ({"method":"FP16"}, "24.3 0.845 - - 24.7 0.705 - -"),
    ({"method":"MixDQ","weight_bits":"8","activation_bits":"8"}, "24.1 0.834 0.147 21.7 25.0 0.690 0.157 21.6"),
    ({"method":"SVDQuant","weight_bits":"8","activation_bits":"8"}, "24.3 0.845 0.100 24.0 24.8 0.701 0.110 23.7"),
    ({"method":"SVDQuant + TCEC","weight_bits":"8","activation_bits":"8"}, "24.5 0.849 0.083 24.9 23.9 0.720 0.098 24.5"),
    ({"method":"MixDQ","weight_bits":"4","activation_bits":"8"}, "27.7 0.708 0.402 15.7 25.9 0.610 0.415 15.7"),
    ({"method":"MixDQ","weight_bits":"4","activation_bits":"4"}, "353 -2.26 0.685 11.0 373 -2.28 0.686 11.3"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4"}, "24.6 0.816 0.262 18.1 26.0 0.671 0.272 18.0"),
    ({"method":"SVDQuant + TCEC","weight_bits":"4","activation_bits":"4"}, "23.9 0.833 0.230 19.0 25.1 0.691 0.232 19.3"),
],
    model="SDXL-Turbo")

table(7, "Table 1", [
    {"benchmark":"MJHQ","metric":"FID","direction":"lower"},
    {"benchmark":"MJHQ","metric":"IR","direction":"higher"},
    {"benchmark":"MJHQ","metric":"LPIPS","direction":"lower"},
    {"benchmark":"MJHQ","metric":"PSNR","direction":"higher"},
    {"benchmark":"sDCI","metric":"FID","direction":"lower"},
    {"benchmark":"sDCI","metric":"IR","direction":"higher"},
    {"benchmark":"sDCI","metric":"LPIPS","direction":"lower"},
    {"benchmark":"sDCI","metric":"PSNR","direction":"higher"},
], [
    ({"method":"FP16"}, "16.6 0.944 - - 24.8 0.966 - -"),
    ({"method":"ViDiT-Q","weight_bits":"8","activation_bits":"8"}, "15.7 0.944 0.137 22.5 23.5 0.974 0.163 20.4"),
    ({"method":"SVDQuant","weight_bits":"8","activation_bits":"8"}, "16.3 0.955 0.109 23.7 24.2 0.969 0.129 21.8"),
    ({"method":"SVDQuant + TCEC","weight_bits":"8","activation_bits":"8"}, "16.2 0.964 0.098 24.5 23.4 0.952 0.118 22.6"),
    ({"method":"ViDiT-Q","weight_bits":"4","activation_bits":"4"}, "412 -2.27 0.854 6.44 425 -2.28 0.838 6.70"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4"}, "19.2 0.878 0.323 17.6 25.9 0.918 0.352 16.5"),
    ({"method":"SVDQuant + TCEC","weight_bits":"4","activation_bits":"4"}, "18.1 0.903 0.285 18.3 25.3 0.934 0.304 16.9"),
],
    model="PixArt-P")

table(8, "Table 2", [
    {"metric":"Imaging Quality"},
    {"metric":"Aesthetic Quality"},
    {"metric":"Motion Smooth."},
    {"metric":"Dynamic Degree"},
    {"metric":"BG. Consist."},
    {"metric":"Subject Consist."},
    {"metric":"Scene Consist."},
    {"metric":"Overall Consist."},
], [
    ({"method":"16/16 baseline","weight_bits":"16","activation_bits":"16"}, "63.68 57.12 96.28 56.94 96.13 90.28 39.61 26.21"),
    ({"method":"Q-Diffusion","weight_bits":"8","activation_bits":"8"}, "60.38 55.15 94.44 68.05 94.17 87.74 36.62 25.66"),
    ({"method":"Q-DiT","weight_bits":"8","activation_bits":"8"}, "60.35 55.80 93.64 68.05 94.70 86.94 32.34 26.09"),
    ({"method":"PTQ4DiT","weight_bits":"8","activation_bits":"8"}, "56.88 55.53 95.89 63.88 96.02 91.26 34.52 25.32"),
    ({"method":"SmoothQuant","weight_bits":"8","activation_bits":"8"}, "62.22 55.90 95.96 68.05 94.17 87.71 36.66 25.66"),
    ({"method":"Quarot","weight_bits":"8","activation_bits":"8"}, "60.14 53.21 94.98 66.21 95.03 85.35 35.65 25.43"),
    ({"method":"ViDiT-Q","weight_bits":"8","activation_bits":"8"}, "63.48 56.95 96.14 61.11 95.84 90.24 38.22 26.06"),
    ({"method":"ViDiT-Q + TCEC","weight_bits":"8","activation_bits":"8"}, "65.56 57.12 96.27 61.09 96.23 91.34 39.58 26.20"),
    ({"method":"Q-DiT","weight_bits":"4","activation_bits":"8"}, "23.30 29.61 97.89 4.166 97.02 91.51 0.00 4.985"),
    ({"method":"PTQ4DiT","weight_bits":"4","activation_bits":"8"}, "37.97 31.15 92.56 9.722 98.18 93.59 3.561 11.46"),
    ({"method":"SmoothQuant","weight_bits":"4","activation_bits":"8"}, "46.98 44.38 94.59 21.67 94.36 82.79 26.41 18.25"),
    ({"method":"Quarot","weight_bits":"4","activation_bits":"8"}, "44.25 43.78 92.57 66.21 94.25 84.55 28.43 18.43"),
    ({"method":"ViDiT-Q","weight_bits":"4","activation_bits":"8"}, "61.07 55.37 95.69 58.33 95.23 88.72 36.19 25.94"),
    ({"method":"ViDiT-Q + TCEC","weight_bits":"4","activation_bits":"8"}, "64.97 56.90 96.01 59.42 97.01 90.05 37.20 26.20"),
],
    benchmark="Vbench eval",
    model="OpenSora",
    notes="Bit widths follow the individual rows, including the 8/8 comparisons.")

coverage("Tables 1–2 include all image generation and video quality scores. Timing and appendix results are excluded.")
