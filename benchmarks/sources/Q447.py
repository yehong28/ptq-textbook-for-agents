# Q447 | PMQ-VE: Progressive Multi-Frame Quantization for Video Enhancement

table(
    7, "Table 1",
    [
        {"metric": "PSNR","direction": "higher","benchmark": "Vid4"},
        {"metric": "SSIM","direction": "higher","benchmark": "Vid4"},
        {"metric": "PSNR","direction": "higher","benchmark": "Vimeo-Fast"},
        {"metric": "SSIM","direction": "higher","benchmark": "Vimeo-Fast"},
        {"metric": "PSNR","direction": "higher","benchmark": "Vimeo-Medium"},
        {"metric": "SSIM","direction": "higher","benchmark": "Vimeo-Medium"},
        {"metric": "PSNR","direction": "higher","benchmark": "Vimeo-Slow"},
        {"metric": "SSIM","direction": "higher","benchmark": "Vimeo-Slow"},
    ],
    [
        ({"method": "RSTT-S [12]","format": "32/32","weight_bits": "32","activation_bits": "32","model": "RSTT-S"}, "26.29 0.7941 36.58 0.9381 35.43 0.9358 33.30 0.9123"),
        ({"method": "Trilinear","format": "32/32","weight_bits": "32","activation_bits": "32","model": "Trilinear"}, "22.90 0.5883 29.45 0.8019 29.16 0.8351 28.21 0.8091"),
        ({"method": "OpenVINO [15]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "18.24 0.3151 23.39 0.6103 23.60 0.6227 23.87 0.6242"),
        ({"method": "TensorRT [65]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "20.31 0.5118 23.41 0.6106 23.61 0.6236 23.88 0.6283"),
        ({"method": "SNPE [21]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "15.22 0.2378 23.40 0.6106 23.61 0.6241 23.88 0.6281"),
        ({"method": "Percentile [29]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "12.67 0.1349 15.27 0.2274 14.80 0.2165 14.67 0.2156"),
        ({"method": "MinMax [23]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "10.34 0.0138 10.52 0.0266 10.48 0.0289 10.45 0.0303"),
        ({"method": "NoisyQuant [42]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "12.06 0.1028 12.50 0.1669 11.81 0.1465 11.49 0.1508"),
        ({"method": "DBDC+Pac [64]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "22.64 0.5695 28.94 0.8254 28.87 0.8214 27.86 0.7905"),
        ({"method": "2DQuant [40]","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "22.91 0.5883 29.38 0.8315 29.14 0.8330 28.18 0.8086"),
        ({"method": "Ours","format": "2/2","weight_bits": "2","activation_bits": "2","model": "RSTT-S"}, "23.48 0.6252 30.33 0.8424 30.19 0.8523 29.14 0.8316"),
        ({"method": "OpenVINO [15]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "18.84 0.4591 21.82 0.6372 21.63 0.6315 18.84 0.4591"),
        ({"method": "TensorRT [65]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "18.63 0.4578 21.74 0.6019 21.70 0.6324 18.63 0.4578"),
        ({"method": "SNPE [21]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "17.84 0.3977 21.64 0.6018 21.56 0.6301 18.76 0.4584"),
        ({"method": "Percentile [29]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "23.26 0.6314 27.12 0.7664 27.16 0.7709 26.58 0.7531"),
        ({"method": "MinMax [23]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "21.60 0.5242 26.41 0.6990 25.94 0.7059 25.44 0.6957"),
        ({"method": "NoisyQuant [42]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "24.26 0.6905 31.22 0.8719 30.64 0.8705 29.61 0.8462"),
        ({"method": "DBDC+Pac [64]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "24.50 0.6923 32.64 0.8857 32.06 0.8866 30.64 0.8643"),
        ({"method": "2DQuant [40]","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "25.04 0.7256 33.59 0.9035 32.83 0.9009 31.21 0.8766"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4","model": "RSTT-S"}, "25.42 0.7501 34.69 0.9181 33.74 0.9150 31.94 0.8903"),
    ],

)

table(
    8, "Table 2",
    [
        {"metric": "PSNR","direction": "higher","model": "EMA-VFI [T] [78]"},
        {"metric": "SSIM","direction": "higher","model": "EMA-VFI [T] [78]"},
        {"metric": "LPIPS","direction": "lower","model": "EMA-VFI [T] [78]"},
        {"metric": "NIQE","direction": "lower","model": "EMA-VFI [T] [78]"},
        {"metric": "PSNR","direction": "higher","model": "EMA-VFI [D] [86]"},
        {"metric": "SSIM","direction": "higher","model": "EMA-VFI [D] [86]"},
        {"metric": "LPIPS","direction": "lower","model": "EMA-VFI [D] [86]"},
        {"metric": "NIQE","direction": "lower","model": "EMA-VFI [D] [86]"},
    ],
    [
        ({"method": "Baseline","format": "32/32","weight_bits": "32","activation_bits": "32"}, "29.41 0.9279 0.086 6.736 30.29 0.9418 0.078 6.545"),
        ({"method": "OpenVINO [15]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "26.03 0.8703 0.222 8.022 25.38 0.8579 0.257 8.2784"),
        ({"method": "TensorRT [65]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "25.33 0.8551 0.268 8.582 25.21 0.8537 0.269 8.4035"),
        ({"method": "SNPE [21]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "25.49 0.8581 0.259 8.500 25.83 0.8683 0.236 8.0399"),
        ({"method": "Percentile [29]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "26.82 0.8919 0.185 7.765 28.54 0.9198 0.132 7.0667"),
        ({"method": "MinMax [23]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "23.03 0.7918 0.389 9.475 24.19 0.8309 0.313 8.5153"),
        ({"method": "DBDC+Pac[64]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "27.30 0.8976 0.171 7.545 28.36 0.9179 0.134 7.1221"),
        ({"method": "2DQuant [40]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "28.06 0.9110 0.152 7.494 28.78 0.9233 0.120 6.9884"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "28.41 0.9162 0.136 7.361 29.59 0.9335 0.101 6.7881"),
    ],
    benchmark="Vimeo90K",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). STVSR and VFI panels retain the printed bit pairs. The VSR comparison and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
