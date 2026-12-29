# Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation
eff = [dict(metric="time", unit="s", direction="lower"), dict(metric="speedup", unit="×", direction="higher"), dict(metric="global density", unit="%")]
quality = [dict(metric="PSNR", unit="dB", direction="higher"), dict(metric="SSIM", direction="higher"),
           dict(metric="LPIPS", direction="lower"), dict(metric="VB", direction="higher")]
setup = dict(model="InfinityStar", hardware="NVIDIA H200")
table(8, "Table 1", eff + quality, [
    (dict(method="Dense", benchmark="VBench"), "56.49 1.00 100.00 ∞ 1.0000 0.0000 84.76"),
    (dict(method="PISA", benchmark="VBench"), "33.64 1.68 23.30 30.36 0.8817 0.0696 84.09"),
    (dict(method="Sol-Attn", benchmark="VBench"), "33.34 1.69 23.95 29.80 0.8714 0.0771 83.99"),
    (dict(method="SVG2", benchmark="VBench"), "81.80 0.69 27.73 30.88 0.8841 0.0678 84.03"),
    (dict(method="FastSTAR", benchmark="VBench", notes="Authors’ reimplementation"), "33.66 1.68 41.32 28.03 0.8368 0.1146 83.69"),
    (dict(method="OSR", benchmark="VBench"), "30.35 1.86 19.45 32.31 0.9056 0.0537 84.82"),
    (dict(method="OSR + FP8", benchmark="VBench", format="FP8 FFN"), "28.08 2.01 19.46 32.04 0.9016 0.0557 84.53"),
    (dict(method="Dense", benchmark="VBench-I2V"), "56.59 1.00 100.00 ∞ 1.0000 0.0000 88.45"),
    (dict(method="PISA", benchmark="VBench-I2V"), "33.41 1.69 20.02 24.92 0.7926 0.1394 87.09"),
    (dict(method="Sol-Attn", benchmark="VBench-I2V"), "33.62 1.68 23.57 27.80 0.8584 0.0849 88.05"),
    (dict(method="SVG2", benchmark="VBench-I2V"), "74.94 0.76 27.53 28.40 0.8660 0.0797 88.04"),
    (dict(method="FastSTAR", benchmark="VBench-I2V", notes="Authors’ reimplementation"), "34.87 1.62 41.20 25.45 0.8086 0.1313 87.48"),
    (dict(method="OSR", benchmark="VBench-I2V"), "31.11 1.82 19.08 30.30 0.8972 0.0581 88.41"),
    (dict(method="OSR + FP8", benchmark="VBench-I2V", format="FP8 FFN"), "28.50 1.99 19.08 29.99 0.8926 0.0606 88.18"),
], protocol="720p/5s, five seeds", **setup)
kv = [dict(metric="KV compression ratio", unit="×", direction="higher")]
table(8, "Table 2", eff + kv + quality, [
    (dict(method="Dense", benchmark="VBench"), "69.89 1.00 100.00 1.00 ∞ 1.0000 0.0000 81.89"),
    (dict(method="OSR + KIVI", benchmark="VBench", kv_bits="2"), "56.50 1.24 40.86 4.86 25.08 0.7148 0.2096 80.97"),
    (dict(method="OSR + QVG", benchmark="VBench", kv_bits="2"), "52.26 1.34 40.38 6.14 24.79 0.6987 0.2291 80.30"),
    (dict(method="OSR + RIQ", benchmark="VBench"), "46.57 1.50 39.10 5.74 27.25 0.7895 0.1105 81.68"),
    (dict(method="Dense", benchmark="VBench-I2V"), "70.22 1.00 100.00 1.00 ∞ 1.0000 0.0000 87.30"),
    (dict(method="OSR + KIVI", benchmark="VBench-I2V", kv_bits="2"), "56.32 1.25 42.73 4.86 25.25 0.7269 0.2286 82.74"),
    (dict(method="OSR + QVG", benchmark="VBench-I2V", kv_bits="2"), "50.75 1.38 42.83 6.14 24.93 0.7086 0.2473 80.09"),
    (dict(method="OSR + RIQ", benchmark="VBench-I2V"), "47.93 1.47 42.66 5.74 28.13 0.8150 0.1056 87.11"),
], protocol="480p/10s, five seeds", notes="KV ratio relative to BF16 OSR history, including shared routing statistics.", **setup)
coverage("Main-body Tables 1 and 2. Official VBench and VBench-I2V sets for T2V and I2V, respectively. Dense PSNR is printed as infinity. Excludes figures and appendices.")
