# 8tDIzHFOx6  Published as a conference paper at ICLR 2026

table(7, "Table 1", [
    {"benchmark":"Set5","metric":"PSNR","direction":"higher"},
    {"benchmark":"Set5","metric":"SSIM","direction":"higher"},
    {"benchmark":"Set14","metric":"PSNR","direction":"higher"},
    {"benchmark":"Set14","metric":"SSIM","direction":"higher"},
    {"benchmark":"B100","metric":"PSNR","direction":"higher"},
    {"benchmark":"B100","metric":"SSIM","direction":"higher"},
    {"benchmark":"Urban100","metric":"PSNR","direction":"higher"},
    {"benchmark":"Urban100","metric":"SSIM","direction":"higher"},
    {"benchmark":"Manga109","metric":"PSNR","direction":"higher"},
    {"benchmark":"Manga109","metric":"SSIM","direction":"higher"},
], [
    ({"method":"MambaIRv2-light","format":"32 bit"}, "38.26 0.9615 34.09 0.9221 32.36 0.9019 33.26 0.9378 39.35 0.9785"),
    ({"method":"PTQ4VM","format":"4 bit"}, "37.17 0.9549 32.86 0.9099 31.57 0.8900 30.47 0.9084 37.22 0.9706"),
    ({"method":"Quamba","format":"4 bit"}, "37.07 0.9544 32.77 0.9092 31.47 0.8896 30.54 0.9107 36.94 0.9699"),
    ({"method":"MambaQuant","format":"4 bit"}, "36.67 0.9495 31.76 0.8899 30.85 0.8756 28.08 0.8407 33.47 0.9186"),
    ({"method":"Ours (SPR 2 Q)","format":"4 bit"}, "37.72 0.9589 33.27 0.9156 31.94 0.8964 31.53 0.9223 38.03 0.9754"),
    ({"method":"PTQ4VM","format":"2 bit"}, "34.38 0.9328 31.05 0.8886 30.21 0.8660 27.61 0.8603 32.04 0.9399"),
    ({"method":"Quamba","format":"2 bit"}, "34.66 0.9339 31.26 0.8899 30.38 0.8687 27.80 0.8613 32.50 0.9407"),
    ({"method":"MambaQuant","format":"2 bit"}, "34.65 0.9337 31.22 0.8885 30.36 0.8685 27.78 0.8610 32.43 0.9395"),
    ({"method":"Ours (SPR 2 Q)","format":"2 bit"}, "35.97 0.9495 31.98 0.9020 30.95 0.8827 28.55 0.8819 34.39 0.9599"),
],
    model="MambaIRv2-light",
    protocol="×2")

table(7, "Table 1", [
    {"benchmark":"Set5","metric":"PSNR","direction":"higher"},
    {"benchmark":"Set5","metric":"SSIM","direction":"higher"},
    {"benchmark":"Set14","metric":"PSNR","direction":"higher"},
    {"benchmark":"Set14","metric":"SSIM","direction":"higher"},
    {"benchmark":"B100","metric":"PSNR","direction":"higher"},
    {"benchmark":"B100","metric":"SSIM","direction":"higher"},
    {"benchmark":"Urban100","metric":"PSNR","direction":"higher"},
    {"benchmark":"Urban100","metric":"SSIM","direction":"higher"},
    {"benchmark":"Manga109","metric":"PSNR","direction":"higher"},
    {"benchmark":"Manga109","metric":"SSIM","direction":"higher"},
], [
    ({"method":"MambaIRv2-light","format":"32 bit"}, "32.51 0.8992 28.84 0.7878 27.75 0.7426 26.82 0.8079 31.24 0.9182"),
    ({"method":"PTQ4VM","format":"4 bit"}, "30.82 0.8670 27.69 0.7546 26.95 0.7115 24.76 0.7321 28.19 0.8660"),
    ({"method":"Quamba","format":"4 bit"}, "31.01 0.8715 27.77 0.7585 26.99 0.7149 25.01 0.7470 28.57 0.8752"),
    ({"method":"MambaQuant","format":"4 bit"}, "30.74 0.8650 27.17 0.7413 26.37 0.6920 23.28 0.6694 26.73 0.8186"),
    ({"method":"Ours (SPR 2 Q)","format":"4 bit"}, "31.60 0.8844 28.27 0.7725 27.33 0.7274 25.64 0.7713 29.60 0.8959"),
    ({"method":"PTQ4VM","format":"2 bit"}, "28.77 0.8162 26.36 0.7167 26.16 0.6802 23.37 0.6704 25.26 0.7943"),
    ({"method":"Quamba","format":"2 bit"}, "28.88 0.8080 26.45 0.7131 26.20 0.6752 23.48 0.6651 25.43 0.7818"),
    ({"method":"MambaQuant","format":"2 bit"}, "28.84 0.8079 26.41 0.7114 26.18 0.6739 23.45 0.6648 25.38 0.7829"),
    ({"method":"Ours (SPR 2 Q)","format":"2 bit"}, "29.37 0.8327 26.73 0.7319 26.42 0.6949 23.69 0.6874 25.77 0.8096"),
],
    model="MambaIRv2-light",
    protocol="×4")

coverage("Table 1 covers the MambaIRv2-light comparison at both scales. Its single Bit field is retained without inferring operand widths. Ablations and SwinIR and one-bit extensions are excluded.")
