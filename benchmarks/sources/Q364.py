# Q364 | BiDM: Pushing the Limit of Quantization for Diffusion Models

table(
    8, "Table 1",
    [
        {"metric": "IS","direction": "higher"},
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "Precision","direction": "higher"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "8.90 5.54 4.46 67.92"),
        ({"method": "XNOR++[2]","format": "1/1","weight_bits": "1","activation_bits": "1"}, "2.23 251.14 60.85 44.98"),
        ({"method": "DoReFa[78]","format": "1/1","weight_bits": "1","activation_bits": "1"}, "1.43 397.60 139.97 0.17"),
        ({"method": "ReActNet[33]","format": "1/1","weight_bits": "1","activation_bits": "1"}, "3.35 231.55 119.80 18.37"),
        ({"method": "ReSTE[62]","format": "1/1","weight_bits": "1","activation_bits": "1"}, "1.26 394.29 125.84 0.18"),
        ({"method": "XNOR[49]","format": "1/1","weight_bits": "1","activation_bits": "1"}, "4.23 113.36 27.67 46.96"),
        ({"method": "BiDM","format": "1/1","weight_bits": "1","activation_bits": "1"}, "5.18 81.65 25.68 52.92"),
    ],
    model="DDIM",
    benchmark="CIFAR-10",
    protocol="32 × 32",
)

table(
    9, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "Precision","direction": "higher"},
        {"metric": "Recall","direction": "higher"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "2.99 7.08 65.02 47.54"),
        ({"method": "XNOR++","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "319.66 184.75 0.00 0.00"),
        ({"method": "BBCU","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "236.07 89.66 0.59 5.66"),
        ({"method": "EfficientDM","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "194.45 113.24 0.99 9.20"),
        ({"method": "DoReFa","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "188.30 89.28 0.86 0.18"),
        ({"method": "ReActNet","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "154.74 61.50 4.63 9.30"),
        ({"method": "ReSTE","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "59.44 42.16 12.06 2.92"),
        ({"method": "XNOR","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "106.62 56.81 6.82 5.22"),
        ({"method": "BiDM","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "LSUN-Bedrooms"}, "22.74 17.91 33.54 19.90"),
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32","model": "LDM-8","benchmark": "LSUN-Churches"}, "4.36 16.00 74.64 48.98"),
        ({"method": "XNOR++","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "292.48 168.65 0.02 0.00"),
        ({"method": "DoReFa","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "162.06 95.37 7.85 0.74"),
        ({"method": "ReActNet","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "56.39 54.68 45.13 2.06"),
        ({"method": "ReSTE","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "47.88 52.44 51.98 3.34"),
        ({"method": "XNOR","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "42.87 49.24 51.53 4.28"),
        ({"method": "BiDM","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-8","benchmark": "LSUN-Churches"}, "29.70 45.14 55.75 14.80"),
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32","model": "LDM-4","benchmark": "FFHQ"}, "4.87 6.96 74.73 50.57"),
        ({"method": "XNOR++","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "379.49 320.64 0.00 0.00"),
        ({"method": "DoReFa","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "214.06 177.63 2.09 0.00"),
        ({"method": "ReActNet","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "147.88 141.31 3.36 0.69"),
        ({"method": "ReSTE","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "144.37 97.43 4.03 0.03"),
        ({"method": "XNOR","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "89.37 54.04 31.31 4.11"),
        ({"method": "BiDM","format": "1/1","weight_bits": "1","activation_bits": "1","model": "LDM-4","benchmark": "FFHQ"}, "43.42 32.35 49.44 13.96"),
    ],
    protocol="256 × 256",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 9). Pixel and latent diffusion comparisons. Ablation tables remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
