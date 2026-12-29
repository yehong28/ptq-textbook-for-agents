# Q237  Quant VideoGen: Auto-Regressive Long Video Generation via 2-Bit KV-Cache Quantization

table(6, "Table 1", [
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16","kv_bits":"16"}, "96.22 72.72 95.51 64.83"),
],
    model="LongCat-Video-13B",
    protocol="INT2 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"KV cache vs BF16","metric":"Compression ratio","direction":"higher"},
    {"benchmark":"Video fidelity vs BF16","metric":"PSNR","direction":"higher","notes":"First generated chunk"},
    {"benchmark":"Video fidelity vs BF16","metric":"SSIM","direction":"higher","notes":"First generated chunk"},
    {"benchmark":"Video fidelity vs BF16","metric":"LPIPS","direction":"lower","notes":"First generated chunk"},
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"RTN"}, "6.40× 20.872 0.719 0.203 84.84 59.60 70.63 43.38"),
    ({"method":"KIVI"}, "6.40× 20.317 0.719 0.208 84.84 38.10 75.25 41.58"),
    ({"method":"Quarot"}, "6.40× 21.573 0.759 0.171 86.12 50.70 80.61 49.49"),
    ({"method":"QVG-Pro"}, "4.97× 30.376 0.935 0.048 96.20 71.74 94.92 63.88"),
    ({"method":"QVG"}, "6.94× 28.716 0.909 0.065 95.06 71.47 94.11 62.22"),
],
    model="LongCat-Video-13B",
    kv_bits="2",
    format="INT2",
    protocol="INT2 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16","kv_bits":"16"}, "96.22 72.72 95.51 64.83"),
],
    model="LongCat-Video-13B",
    protocol="INT4 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"KV cache vs BF16","metric":"Compression ratio","direction":"higher"},
    {"benchmark":"Video fidelity vs BF16","metric":"PSNR","direction":"higher","notes":"First generated chunk"},
    {"benchmark":"Video fidelity vs BF16","metric":"SSIM","direction":"higher","notes":"First generated chunk"},
    {"benchmark":"Video fidelity vs BF16","metric":"LPIPS","direction":"lower","notes":"First generated chunk"},
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"RTN"}, "3.55× 32.984 0.940 0.045 96.13 72.14 95.53 64.57"),
    ({"method":"KIVI"}, "3.55× 32.158 0.946 0.040 96.16 72.67 95.26 64.53"),
    ({"method":"Quarot"}, "3.55× 33.744 0.960 0.033 95.48 72.47 95.48 64.92"),
    ({"method":"QVG-Pro"}, "3.05× 37.095 0.977 0.024 96.67 72.66 95.44 64.93"),
    ({"method":"QVG"}, "3.72× 37.141 0.978 0.024 95.94 72.34 94.34 64.88"),
],
    model="LongCat-Video-13B",
    kv_bits="4",
    format="INT4",
    protocol="INT4 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16","kv_bits":"16"}, "97.92 74.33 97.90 69.85"),
],
    model="HY-WorldPlay-8B",
    protocol="INT2 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"KV cache vs BF16","metric":"Compression ratio","direction":"higher"},
    {"benchmark":"Video fidelity vs BF16","metric":"PSNR","direction":"higher","notes":"Long generation"},
    {"benchmark":"Video fidelity vs BF16","metric":"SSIM","direction":"higher","notes":"Long generation"},
    {"benchmark":"Video fidelity vs BF16","metric":"LPIPS","direction":"lower","notes":"Long generation"},
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"RTN"}, "6.40× 24.199 0.696 0.229 96.16 71.86 96.08 69.15"),
    ({"method":"KIVI"}, "6.40× 24.272 0.701 0.230 96.95 71.40 95.89 68.19"),
    ({"method":"Quarot"}, "6.40× 25.207 0.738 0.205 97.34 72.26 96.64 69.38"),
    ({"method":"QVG-Pro"}, "5.20× 31.562 0.923 0.069 98.00 74.15 97.96 69.45"),
    ({"method":"QVG"}, "7.05× 29.174 0.882 0.094 97.98 73.87 97.90 69.80"),
],
    model="HY-WorldPlay-8B",
    kv_bits="2",
    format="INT2",
    protocol="INT2 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16","kv_bits":"16"}, "97.92 74.33 97.90 69.85"),
],
    model="HY-WorldPlay-8B",
    protocol="INT4 KV Cache, 480p panel")

table(6, "Table 1", [
    {"benchmark":"KV cache vs BF16","metric":"Compression ratio","direction":"higher"},
    {"benchmark":"Video fidelity vs BF16","metric":"PSNR","direction":"higher","notes":"Long generation"},
    {"benchmark":"Video fidelity vs BF16","metric":"SSIM","direction":"higher","notes":"Long generation"},
    {"benchmark":"Video fidelity vs BF16","metric":"LPIPS","direction":"lower","notes":"Long generation"},
    {"benchmark":"VBench","metric":"Background consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Image quality","direction":"higher"},
    {"benchmark":"VBench","metric":"Subject consistency","direction":"higher"},
    {"benchmark":"VBench","metric":"Aesthetic quality","direction":"higher"},
], [
    ({"method":"RTN"}, "3.55× 33.634 0.948 0.056 97.98 74.26 97.87 70.13"),
    ({"method":"KIVI"}, "3.55× 33.768 0.950 0.055 97.95 74.30 97.95 69.92"),
    ({"method":"Quarot"}, "3.55× 33.997 0.951 0.053 97.97 74.33 97.90 69.76"),
    ({"method":"QVG-Pro"}, "3.15× 35.109 0.960 0.048 97.93 74.30 97.88 69.45"),
    ({"method":"QVG"}, "3.75× 34.454 0.954 0.051 97.96 74.23 97.90 69.66"),
],
    model="HY-WorldPlay-8B",
    kv_bits="4",
    format="INT4",
    protocol="INT4 KV Cache, 480p panel")

coverage("Table 1 includes both resolutions of cache precision at 480p for both models. BF16 perceptual references are repeated by panel. Section 5.1 distinguishes the first-chunk fidelity measurement for LongCat. Figures and post-reference tables are excluded.")
