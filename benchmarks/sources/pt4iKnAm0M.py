# Plug-and-Play Fidelity Optimization for Diffusion Transformer Acceleration via Cumulative Error Minimization
def image(quality, clip):
    return [
        dict(metric="FLOPs", unit="T", direction="lower"), dict(metric="latency", unit="s", direction="lower"),
        dict(metric=quality, direction="higher" if quality == "ImageReward" else "lower"),
        dict(metric=clip, direction="higher"), dict(metric="PSNR", direction="higher"),
        dict(metric="SSIM", direction="higher"), dict(metric="LPIPS", direction="lower"),
    ]
table(7, "Table 1", image("FID 10K", "CLIP (L)"), [
    (dict(method="Origin"), "37.05 1.44 21.75 30.92 INF 1.00 0.00"),
    (dict(method="50% steps"), "18.53 0.73 25.21 32.15 20.19 0.62 0.26"),
    (dict(method="FasterSD"), "27.35 0.33 21.62 32.54 16.42 0.56 0.36"),
    (dict(method="FasterSD + CEM"), "27.35 0.33 19.99 32.85 15.77 0.60 0.35"),
], model="Stable Diffusion 1.5", benchmark="MS-COCO2017", protocol="DDIM 50 steps, 512×512")
table(7, "Table 1", image("FID 50K", "CLIP (L)"), [
    (dict(method="Origin"), "11.18 0.86 28.06 16.29 INF 1.00 0.00"),
    (dict(method="50% steps"), "5.59 0.43 37.41 15.82 18.67 0.70 0.20"),
    (dict(method="FORA"), "5.66 0.52 29.67 16.40 - - -"),
    (dict(method="ToCa"), "4.26 0.44 29.73 16.45 - - -"),
    (dict(method="DuCa (N5)"), "4.79 0.40 41.56 16.46 14.96 0.46 0.42"),
    (dict(method="DuCa + CEM"), "4.75 0.39 27.57 16.37 18.25 0.68 0.21"),
], model="PixArt-α", benchmark="MS-COCO2017", protocol="DPM-Solver 20 steps, 256×256")
table(7, "Table 1", image("ImageReward", "CLIP (G)"), [
    (dict(method="Origin"), "3719.50 35.63 0.9649 32.57 INF 1.00 0.00"),
    (dict(method="25% steps"), "967.07 8.91 0.9310 32.72 14.71 0.58 0.46"),
    (dict(method="FORA"), "1320.07 14.66 0.9227 - - - -"),
    (dict(method="ToCa (N4)"), "1263.22 14.60 0.9822 32.36 18.27 0.67 0.30"),
    (dict(method="ToCa + CEM"), "1263.22 14.13 1.0151 32.67 17.72 0.67 0.31"),
    (dict(method="TeaCache (l=0.6)"), "1115.85 16.57 0.7228 30.66 17.41 0.70 0.35"),
    (dict(method="TeaCache + CEM"), "1115.85 16.05 0.7362 31.13 17.89 0.71 0.33"),
    (dict(method="TaylorSeer (N6)"), "744.81 10.09 0.9410 32.57 15.59 0.60 0.41"),
    (dict(method="TaylorSeer + CEM"), "744.81 10.09 0.9811 32.89 16.11 0.61 0.39"),
], model="FLUX.1-dev", benchmark="MS-COCO2017", protocol="Rectified Flow 50 steps, 1024×1024")

video = [dict(metric="FLOPs", direction="lower", unit="T"), dict(metric="latency", direction="lower", unit="s"), dict(metric="VBench", direction="higher", unit="%")]
table(7, "Table 2", video, [
    (dict(method="Origin"), "3283.20 102.29 79.13"),
    (dict(method="50% steps"), "1641.60 51.16 76.55"),
    (dict(method="Δ-DiT"), "3166.47 98.31 78.21"),
    (dict(method="ToCa"), "1394.03 54.70 78.34"),
    (dict(method="DuCa (N3)"), "1315.62 50.64 78.39"),
    (dict(method="DuCa + CEM"), "1315.62 50.24 78.45"),
], model="OpenSora", protocol="rflow 30 steps, 480P, 51 frames", benchmark="VBench")
table(7, "Table 2", video, [
    (dict(method="Origin"), "29773.00 441.76 78.46"),
    (dict(method="25% steps"), "7741.11 111.13 70.89"),
    (dict(method="FORA"), "5960.40 93.92 78.83"),
    (dict(method="ToCa"), "7006.20 109.89 78.86"),
    (dict(method="TeaCache (l=0.4)"), "6550.06 108.54 77.56"),
    (dict(method="TeaCache + CEM"), "6550.06 105.94 78.15"),
    (dict(method="TaylorSeer (N6)"), "5939.10 95.22 79.78"),
    (dict(method="TaylorSeer + CEM"), "5939.10 95.01 81.24"),
], model="Hunyuan", protocol="flow-solver 50 steps, 480P, 65 frames", benchmark="VBench")
table(7, "Table 2", [dict(metric="FLOPs speedup", unit="×", direction="higher")] + video[1:], [
    (dict(method="Origin"), "1.00 187.46 78.97"),
    (dict(method="25% steps"), "3.85 48.97 61.64"),
    (dict(method="Δ-DiT"), "1.24 165.89 75.97"),
    (dict(method="TaylorSeer (N6)"), "5.56 39.55 75.31"),
    (dict(method="TaylorSeer + CEM"), "5.56 39.37 76.18"),
], model="Wan2.1-1.3B", protocol="unipc 50 steps, 480P, 65 frames", benchmark="VBench")

metrics = [dict(metric="latency", direction="lower", unit="s")] + [dict(metric=m, direction="lower" if m in ("FID","sFID","LPIPS") else "higher") for m in ("FID","sFID","IS","precision","recall","PSNR","SSIM","LPIPS")]
table(8, "Table 3", metrics, [
    (dict(method="Origin", protocol="Quantization comparison", weight_bits="16", activation_bits="16"), "0.62 5.31 17.61 245.85 0.81 0.68 INF 1.00 0.00"),
    (dict(method="Q-DiT", protocol="Quantization comparison", weight_bits="6", activation_bits="8"), "0.45 5.44 17.61 237.34 0.80 0.68 31.10 0.95 0.04"),
    (dict(method="Q-DiT + CEM", protocol="Quantization comparison", weight_bits="6", activation_bits="8"), "0.22 5.51 17.49 240.36 0.80 0.68 31.06 0.93 0.05"),
    (dict(method="Q-DiT", protocol="Quantization comparison", weight_bits="4", activation_bits="8"), "0.39 6.31 17.81 209.30 0.76 0.69 24.88 0.82 0.14"),
    (dict(method="Q-DiT + CEM", protocol="Quantization comparison", weight_bits="4", activation_bits="8"), "0.20 6.20 17.62 213.50 0.76 0.69 24.99 0.82 0.14"),
    (dict(method="Origin", protocol="DDPM/250"), "2.51 2.23 4.57 275.64 0.83 0.58 INF 1.00 0.00"),
    (dict(method="50% steps", protocol="DDPM/250"), "1.26 2.42 5.04 270.40 0.82 0.57 8.55 0.14 0.78"),
    (dict(method="FORA", protocol="DDPM/250"), "1.01 2.80 6.21 - 0.80 0.59 - - -"),
    (dict(method="ToCa (N6)", protocol="DDPM/250"), "0.84 3.08 6.58 246.59 0.79 0.59 20.92 0.71 0.21"),
    (dict(method="ToCa + CEM", protocol="DDPM/250"), "0.82 3.09 6.00 248.58 0.80 0.59 22.63 0.76 0.16"),
    (dict(method="Origin", protocol="DDIM/50"), "0.53 2.25 4.33 239.93 0.80 0.59 INF 1.00 0.00"),
    (dict(method="33% steps", protocol="DDIM/50"), "0.18 4.24 5.52 214.35 0.77 0.56 9.22 0.17 0.81"),
    (dict(method="AdaCache", protocol="DDIM/50"), "0.46 4.64 - - - - - - -"),
    (dict(method="LazyDiT", protocol="DDIM/50"), "0.28 2.70 4.47 237.03 0.80 0.59 - - -"),
    (dict(method="ToCa (N5)", protocol="DDIM/50"), "0.20 6.37 7.09 199.48 0.74 0.53 16.56 0.53 0.40"),
    (dict(method="ToCa + CEM", protocol="DDIM/50"), "0.18 4.68 6.41 212.13 0.77 0.55 21.59 0.72 0.20"),
    (dict(method="DuCa (N5)", protocol="DDIM/50"), "0.17 6.07 6.64 199.64 0.74 0.52 16.63 0.53 0.39"),
    (dict(method="DuCa + CEM", protocol="DDIM/50"), "0.17 3.96 5.87 218.66 0.78 0.55 23.00 0.76 0.16"),
    (dict(method="TaylorSeer (N6)", protocol="DDIM/50"), "0.14 3.56 7.52 223.83 0.79 0.56 24.69 0.80 0.13"),
    (dict(method="TaylorSeer + CEM", protocol="DDIM/50"), "0.13 3.08 6.43 231.10 0.80 0.57 25.64 0.83 0.10"),
], model="DiT-XL/2", benchmark="ImageNet", notes="50,000 class labels.")
coverage("Main Tables 1–3 including the quantized DiT comparison. Ablations, robustness analysis and appendix excluded.")
