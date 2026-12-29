# PTQ4ARVG: Post-Training Quantization for AutoRegressive Visual Generation Models
image = dict(benchmark="ImageNet", protocol="50K generated images")
iscore = dict(metric="IS", direction="higher")
fid = dict(metric="FID", direction="lower")
sfid = dict(metric="sFID", direction="lower")
precision = dict(metric="precision", direction="higher")
all_metrics = [iscore, fid, sfid, precision]
fp = dict(method="FP")

def quant(method, bits):
    return dict(method=method, weight_bits=bits, activation_bits=bits)

table(7, "Table 1", all_metrics, [
    (fp, "283.21 3.60 8.27 0.85"),
    (quant("SmoothQuant", "8"), "229.87 4.29 13.39 0.79"),
    (quant("RepQ*", "8"), "211.21 4.36 13.33 0.76"),
    (quant("OS+", "8"), "230.41 4.11 12.22 0.79"),
    (quant("OmniQuant", "8"), "226.92 4.19 12.49 0.79"),
    (quant("QuaRot", "8"), "231.38 3.99 11.38 0.79"),
    (quant("SVDQuant", "8"), "229.36 4.11 12.72 0.78"),
    (quant("PTQ4ARVG", "8"), "230.04 4.06 12.23 0.79"),
    (quant("SmoothQuant", "6"), "101.55 18.54 17.22 0.57"),
    (quant("RepQ*", "6"), "109.97 16.30 15.57 0.59"),
    (quant("OS+", "6"), "123.38 13.54 12.68 0.64"),
    (quant("OmniQuant", "6"), "98.27 22.19 19.44 0.57"),
    (quant("QuaRot", "6"), "155.76 8.96 13.26 0.67"),
    (quant("SVDQuant", "6"), "130.15 12.53 15.36 0.60"),
    (quant("PTQ4ARVG", "6"), "162.85 8.34 12.63 0.68"),
], model="VAR-d16", **image)

table(7, "Table 1", all_metrics, [
    (fp, "292.80 1.96 6.16 0.82"),
    (quant("SmoothQuant", "8"), "242.97 2.80 7.76 0.78"),
    (quant("RepQ*", "8"), "211.64 4.37 9.70 0.73"),
    (quant("OS+", "8"), "256.01 2.50 7.93 0.78"),
    (quant("OmniQuant", "8"), "281.12 2.23 7.21 0.81"),
    (quant("QuaRot", "8"), "250.54 3.41 13.07 0.77"),
    (quant("SVDQuant", "8"), "164.69 11.94 22.09 0.69"),
    (quant("PTQ4ARVG", "8"), "283.47 2.21 7.22 0.82"),
    (quant("SmoothQuant", "6"), "31.04 63.77 42.08 0.36"),
    (quant("RepQ*", "6"), "18.96 82.31 49.57 0.43"),
    (quant("OS+", "6"), "57.92 40.14 24.58 0.45"),
    (quant("OmniQuant", "6"), "148.89 11.66 12.89 0.67"),
    (quant("QuaRot", "6"), "18.86 101.60 38.43 0.32"),
    (quant("SVDQuant", "6"), "8.97 125.51 65.60 0.39"),
    (quant("PTQ4ARVG", "6"), "206.17 5.13 12.68 0.75"),
], model="RAR-B", **image)

table(7, "Table 1", all_metrics, [
    (fp, "317.16 2.33 8.24 0.82"),
    (quant("SmoothQuant", "8"), "246.68 4.42 12.66 0.77"),
    (quant("RepQ*", "8"), "240.18 4.74 14.10 0.76"),
    (quant("OS+", "8"), "250.61 4.14 12.93 0.77"),
    (quant("OmniQuant", "8"), "244.46 5.20 14.98 0.76"),
    (quant("QuaRot", "8"), "257.71 3.40 13.34 0.77"),
    (quant("SVDQuant", "8"), "253.78 3.29 12.38 0.76"),
    (quant("PTQ4ARVG", "8"), "252.70 3.36 13.24 0.77"),
    (quant("SmoothQuant", "6"), "178.43 7.93 12.80 0.65"),
    (quant("RepQ*", "6"), "160.65 8.84 15.45 0.66"),
    (quant("OS+", "6"), "191.61 6.54 13.40 0.67"),
    (quant("OmniQuant", "6"), "115.02 18.35 23.40 0.61"),
    (quant("QuaRot", "6"), "200.58 5.90 13.68 0.70"),
    (quant("SVDQuant", "6"), "195.83 6.23 13.12 0.70"),
    (quant("PTQ4ARVG", "6"), "204.02 5.51 12.73 0.71"),
], model="VAR-d24", **image)

table(7, "Table 1", all_metrics, [
    (fp, "308.54 1.54 5.31 0.80"),
    (quant("SmoothQuant", "8"), "229.06 3.35 8.33 0.74"),
    (quant("RepQ*", "8"), "212.13 4.22 8.89 0.71"),
    (quant("OS+", "8"), "238.01 3.13 8.53 0.73"),
    (quant("OmniQuant", "8"), "283.67 1.68 5.92 0.78"),
    (quant("QuaRot", "8"), "279.09 2.06 6.47 0.79"),
    (quant("SVDQuant", "8"), "279.94 1.86 5.85 0.76"),
    (quant("PTQ4ARVG", "8"), "304.18 1.58 5.57 0.80"),
    (quant("SmoothQuant", "6"), "30.00 63.70 40.84 0.36"),
    (quant("RepQ*", "6"), "22.50 77.11 44.70 0.30"),
    (quant("OS+", "6"), "19.82 84.63 54.38 0.30"),
    (quant("OmniQuant", "6"), "150.35 13.31 13.23 0.64"),
    (quant("QuaRot", "6"), "43.32 54.40 40.40 0.42"),
    (quant("SVDQuant", "6"), "200.80 5.41 7.75 0.68"),
    (quant("PTQ4ARVG", "6"), "250.70 2.79 6.70 0.76"),
], model="RAR-XL", **image)

table(8, "Table 2", all_metrics, [
    (fp, "259.2 2.61 - 0.82"),
    (quant("SmoothQuant", "8"), "8.28 132.17 79.50 0.06"),
    (quant("RepQ*", "8"), "6.44 138.97 114.35 0.06"),
    (quant("OS+", "8"), "7.31 128.72 93.63 0.07"),
    (quant("OmniQuant", "8"), "215.71 3.55 7.78 0.78"),
    (quant("SVDQuant", "8"), "213.98 3.80 7.79 0.78"),
    (quant("PTQ4ARVG", "8"), "219.50 3.55 7.71 0.79"),
    (quant("SmoothQuant", "6"), "8.08 146.52 69.36 0.05"),
    (quant("RepQ*", "6"), "5.82 157.07 132.66 0.05"),
    (quant("OS+", "6"), "7.27 138.78 86.01 0.06"),
    (quant("OmniQuant", "6"), "15.72 107.29 53.01 0.20"),
    (quant("SVDQuant", "6"), "102.03 19.52 18.19 0.60"),
    (quant("SQ+STWQ", "6"), "107.33 13.26 7.09 0.59"),
    (quant("RepQ*+STWQ", "6"), "72.96 23.04 9.93 0.50"),
    (quant("PTQ4ARVG", "6"), "113.33 12.87 6.80 0.62"),
], model="PAR-XL-4×", **image)

table(8, "Table 2", all_metrics, [
    (fp, "263.2 2.35 - 0.82"),
    (quant("SmoothQuant", "8"), "4.35 207.84 152.22 0.15"),
    (quant("RepQ*", "8"), "5.90 188.37 101.15 0.14"),
    (quant("OS+", "8"), "4.89 192.82 125.03 0.14"),
    (quant("OmniQuant", "8"), "224.87 3.05 6.73 0.78"),
    (quant("SVDQuant", "8"), "222.74 2.91 6.83 0.78"),
    (quant("PTQ4ARVG", "8"), "232.16 2.95 6.60 0.79"),
    (quant("SmoothQuant", "6"), "4.90 175.21 131.43 0.17"),
    (quant("RepQ*", "6"), "4.04 210.32 139.97 0.12"),
    (quant("OS+", "6"), "4.05 194.58 144.41 0.22"),
    (quant("OmniQuant", "6"), "15.15 113.72 73.68 0.18"),
    (quant("SVDQuant", "6"), "101.71 18.80 20.56 0.63"),
    (quant("SQ+STWQ", "6"), "94.27 14.69 7.73 0.59"),
    (quant("RepQ*+STWQ", "6"), "82.35 20.74 12.96 0.54"),
    (quant("PTQ4ARVG", "6"), "119.19 11.05 7.17 0.63"),
], model="PAR-XXL-4×", **image)

table(8, "Table 3", [iscore, fid, precision], [
    (fp, "281.7 2.31 0.82"),
    (quant("OS+", "8"), "169.43 5.94 0.69"),
    (quant("QuaRot", "8"), "173.55 6.82 0.70"),
    (quant("SVDQuant", "8"), "165.47 6.40 0.69"),
    (quant("PTQ4ARVG", "8"), "279.97 2.36 0.82"),
    (quant("OS+", "6"), "109.83 13.56 0.61"),
    (quant("QuaRot", "6"), "140.71 11.97 0.66"),
    (quant("SVDQuant", "6"), "51.95 36.14 0.46"),
    (quant("PTQ4ARVG", "6"), "249.14 2.99 0.78"),
], model="MAR-B", **image)

table(8, "Table 3", [iscore, fid, precision], [
    (fp, "296.0 1.78 0.81"),
    (quant("OS+", "8"), "224.64 2.87 0.73"),
    (quant("QuaRot", "8"), "178.99 7.57 0.68"),
    (quant("SVDQuant", "8"), "190.18 5.19 0.68"),
    (quant("PTQ4ARVG", "8"), "284.02 1.92 0.80"),
    (quant("OS+", "6"), "141.75 11.02 0.62"),
    (quant("QuaRot", "6"), "137.59 13.85 0.63"),
    (quant("SVDQuant", "6"), "30.19 68.52 0.33"),
    (quant("PTQ4ARVG", "6"), "254.13 3.12 0.76"),
], model="MAR-L", **image)

table(8, "Table 3", [iscore, fid, precision], [
    (fp, "303.7 1.55 0.81"),
    (quant("OS+", "8"), "248.27 2.84 0.73"),
    (quant("QuaRot", "8"), "175.23 9.07 0.68"),
    (quant("SVDQuant", "8"), "233.13 4.21 0.71"),
    (quant("PTQ4ARVG", "8"), "294.66 1.67 0.79"),
    (quant("OS+", "6"), "174.49 8.44 0.65"),
    (quant("QuaRot", "6"), "122.76 17.79 0.62"),
    (quant("SVDQuant", "6"), "10.47 142.37 0.18"),
    (quant("PTQ4ARVG", "6"), "261.35 2.62 0.75"),
], model="MAR-H", **image)

table(9, "Table 4", [dict(col, model=m) for m in ("RAR-B", "VAR-d16") for col in all_metrics], [
    (dict(method="SmoothQuant"), "31.04 63.77 72.08 0.36 101.55 18.54 17.22 0.57"),
    (dict(method="GPS"), "62.47 36.51 24.53 0.46 127.13 13.32 14.41 0.64"),
    (dict(method="GPS + STWQ"), "183.21 6.67 12.74 0.71 161.36 8.75 13.53 0.69"),
    (dict(method="GPS + STWQ + DGC"), "206.17 5.13 12.68 0.75 162.85 8.34 12.63 0.69"),
], weight_bits="6", activation_bits="6", **image)

table(9, "Table 5", [iscore, fid, precision], [
    (fp, "283.21 3.60 0.85"),
    (quant("SQ (w/o TW)", "6"), "101.55 18.54 0.57"),
    (quant("SQ+DTWQ", "6"), "73.05 30.14 0.49"),
    (quant("SQ+STWQ", "6"), "151.60 10.41 0.67"),
], model="VAR-d16", **image)
table(9, "Table 5", [dict(metric="time", unit="ms", direction="lower"), dict(metric="speedup", unit="×", direction="higher")], [
    (fp, "1163.0 1.000"),
    (quant("SQ (w/o TW)", "8"), "397.1 2.929"),
    (quant("SQ+DTWQ", "8"), "473.9 2.457"),
    (quant("SQ+STWQ", "8"), "397.9 2.922"),
], model="VAR-d16", benchmark="Generation", protocol="Batch 100, sequence length 256")
table(9, "Table 6", [iscore, fid, precision], [
    (dict(method="SmoothQuant"), "135.40 10.26 0.68"),
    (dict(method="RepQ*"), "92.44 33.79 0.59"),
    (dict(method="OS+"), "161.63 7.71 0.69"),
    (dict(method="SQ+RepQ*"), "170.07 7.43 0.70"),
    (dict(method="GPS"), "206.17 5.13 0.75"),
], model="RAR-B", benchmark="ImageNet", protocol="Scaling replacement in 6-bit PTQ4ARVG", weight_bits="6", activation_bits="6")
coverage("Main Tables 1–6. Table 4 retains the printed 72.08 sFID and 0.69 precision despite different Table 1 values. Table 5 separates six-bit quality from eight-bit deployment per section 5.2. Figures and appendix excluded.")
