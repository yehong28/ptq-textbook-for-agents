# JElN0LJMKB  Published as a conference paper at ICLR 2025

table(7, "Table 3", [
    {"model":"Mobile-v2"},
    {"model":"Res-18"},
    {"model":"Reg-600"},
    {"model":"Mnas2.0"},
], [
    ({"method":"Full Prec.","weight_bits":"32","activation_bits":"32"}, "72.49 71.08 73.71 76.68"),
    ({"method":"AdaRound(Nagel et al., 2020)","weight_bits":"4","activation_bits":"4"}, "64.33 69.36 - -"),
    ({"method":"AdaQuant(Hubara et al., 2021)","weight_bits":"4","activation_bits":"4"}, "47.16 69.60 - -"),
    ({"method":"BRECQ(Li et al., 2021)","weight_bits":"4","activation_bits":"4"}, "66.57 69.60 68.33 73.56"),
    ({"method":"QDROP(Wei et al., 2022b)","weight_bits":"4","activation_bits":"4"}, "68.84 69.62 71.18 73.71"),
    ({"method":"PD-Quant (Liu et al., 2023a)","weight_bits":"4","activation_bits":"4"}, "68.33 69.30 71.04 73.30"),
    ({"method":"MRECG (Ma et al., 2023)","weight_bits":"4","activation_bits":"4"}, "68.84 69.46 71.22 -"),
    ({"method":"NWQ (Wang et al., 2022a)","weight_bits":"4","activation_bits":"4"}, "69.14 69.85 71.92 74.60"),
    ({"method":"AdaQTransform NWQ (ours)","weight_bits":"4","activation_bits":"4"}, "70.01 69.88 71.97 74.80"),
    ({"method":"BRECQ(Li et al., 2021)","weight_bits":"3","activation_bits":"3"}, "23.41 65.87 55.16 49.78"),
    ({"method":"QDROP(Wei et al., 2022b)","weight_bits":"3","activation_bits":"3"}, "57.98 66.75 65.54 66.81"),
    ({"method":"PD-Quant (Liu et al., 2023a)","weight_bits":"3","activation_bits":"3"}, "57.64 66.12 65.09 64.88"),
    ({"method":"MRECG (Ma et al., 2023)","weight_bits":"3","activation_bits":"3"}, "58.40 66.30 66.08 -"),
    ({"method":"NWQ (Wang et al., 2022a)","weight_bits":"3","activation_bits":"3"}, "61.24 67.58 67.38 68.85"),
    ({"method":"AdaQTransform NWQ (ours)","weight_bits":"3","activation_bits":"3"}, "63.44 67.73 67.81 69.52"),
    ({"method":"BRECQ(Li et al., 2021)","weight_bits":"2","activation_bits":"2"}, "0.24 42.54 3.58 0.61"),
    ({"method":"QDROP(Wei et al., 2022b)","weight_bits":"2","activation_bits":"2"}, "13.05 54.72 41.47 28.77"),
    ({"method":"PD-Quant (Liu et al., 2023a)","weight_bits":"2","activation_bits":"2"}, "13.67 53.14 40.92 28.03"),
    ({"method":"MRECG (Ma et al., 2023)","weight_bits":"2","activation_bits":"2"}, "14.44 54.46 43.67 -"),
    ({"method":"NWQ (Wang et al., 2022a)","weight_bits":"2","activation_bits":"2"}, "26.42 59.14 48.49 41.17"),
    ({"method":"AdaQTransform NWQ (ours)","weight_bits":"2","activation_bits":"2"}, "32.19 60.12 51.20 44.54"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher")

coverage("Table 3 covers all four ImageNet models and W/A settings. Detection, transformer, language, super-resolution and timing panels remain outside this extraction.")
