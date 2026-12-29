# DAZvMAlZRp  Published as a conference paper at ICLR 2026

table(8, "Table 1", [
    {"model":"VAR-d16","metric":"IS","direction":"higher"},
    {"model":"VAR-d16","metric":"FID","direction":"lower"},
    {"model":"VAR-d16","metric":"FID2FP16","direction":"lower"},
    {"model":"VAR-d20","metric":"IS","direction":"higher"},
    {"model":"VAR-d20","metric":"FID","direction":"lower"},
    {"model":"VAR-d20","metric":"FID2FP16","direction":"lower"},
    {"model":"VAR-d24","metric":"IS","direction":"higher"},
    {"model":"VAR-d24","metric":"FID","direction":"lower"},
    {"model":"VAR-d24","metric":"FID2FP16","direction":"lower"},
    {"model":"VAR-d30","metric":"IS","direction":"higher"},
    {"model":"VAR-d30","metric":"FID","direction":"lower"},
    {"model":"VAR-d30","metric":"FID2FP16","direction":"lower"},
], [
    ({"method":"Full-precision","weight_bits":"16","activation_bits":"16"}, "274.8 3.41 - 302.9 2.73 - 313.2 2.17 - 303.5 1.97 -"),
    ({"method":"BRECQ","weight_bits":"6","activation_bits":"6"}, "202.9 5.56 4.29 239.5 3.23 2.72 261.4 2.73 2.44 250.9 3.38 2.55"),
    ({"method":"LiteVAR","weight_bits":"6","activation_bits":"6"}, "212.1 5.17 4.05 247.8 3.13 2.50 261.8 2.76 2.43 258.5 3.27 2.48"),
    ({"method":"Ours","weight_bits":"6","activation_bits":"6"}, "213.5 4.46 3.14 249.5 3.01 2.34 264.8 2.59 2.30 262.7 2.88 2.09"),
    ({"method":"Ours+LiteVAR","weight_bits":"6","activation_bits":"6"}, "226.1 4.08 2.64 253.3 2.89 2.09 269.9 2.38 1.97 266.8 2.66 1.85"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"8"}, "203.8 6.07 4.76 226.2 4.21 3.82 261.7 2.90 2.23 270.4 2.91 1.96"),
    ({"method":"LiteVAR","weight_bits":"4","activation_bits":"8"}, "217.8 5.56 3.85 242.6 3.58 2.93 270.4 2.72 2.19 273.4 2.85 2.03"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "212.5 5.71 4.05 241.0 3.71 2.98 275.8 2.60 1.91 276.8 2.71 1.81"),
    ({"method":"Ours+LiteVAR","weight_bits":"4","activation_bits":"8"}, "227.8 4.83 3.00 256.4 3.32 2.32 285.6 2.50 1.73 279.4 2.60 1.76"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"6"}, "145.6 11.16 10.57 189.1 6.74 6.62 215.8 4.89 4.82 221.4 5.09 4.17"),
    ({"method":"LiteVAR","weight_bits":"4","activation_bits":"6"}, "158.1 9.93 9.09 205.6 5.23 5.06 225.4 4.23 4.04 218.9 5.41 4.60"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"6"}, "162.1 9.20 8.44 202.2 5.36 5.09 230.7 3.96 3.90 227.8 4.59 3.74"),
    ({"method":"Ours+LiteVAR","weight_bits":"4","activation_bits":"6"}, "189.3 6.62 5.28 219.2 4.46 3.98 248.1 3.32 3.01 235.3 4.43 3.56"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"4"}, "67.6 33.03 32.82 94.1 23.03 22.42 119.0 16.89 17.07 125.3 15.71 14.66"),
    ({"method":"LiteVAR","weight_bits":"4","activation_bits":"4"}, "66.9 35.87 36.67 100.7 21.71 21.10 128.6 15.75 16.81 149.3 12.25 11.11"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "90.7 24.57 24.35 116.8 17.74 17.28 148.0 12.04 11.71 177.5 9.26 8.68"),
    ({"method":"Ours+LiteVAR","weight_bits":"4","activation_bits":"4"}, "110.9 18.92 18.32 145.4 12.43 12.03 172.7 8.85 8.24 180.6 9.12 8.48"),
],
    benchmark="ImageNet",
    protocol="Conditional image generation")

coverage("Table 1 includes the four VAR depths, reference and all W/A combinations. Infinity, further VAR-d30 results and ablations remain outside this extraction.")
