# Q332 | PTQD: Accurate Post-Training Quantization for Diffusion Models

table(
    9, "Table 2",
    [
        {"metric": "Model size","unit": "MB","direction": "lower"},
        {"metric": "BOPs","unit": "T","direction": "lower"},
        {"metric": "IS","direction": "higher"},
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "1603.35 102.21 225.16 12.45 7.85"),
        ({"method": "Naive PTQ","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "430.06 8.25 152.91 12.14 8.43"),
        ({"method": "Ours","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "430.06 8.25 153.92 11.94 8.03"),
        ({"method": "Q-Diffusion","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "234.51 5.12 212.52 10.63 14.80"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "234.51 5.12 214.73 10.40 12.68"),
        ({"method": "Q-Diffusion","format": "MP","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "234.51 4.73 7.86 116.61 172.99"),
        ({"method": "Ours","format": "MP","protocol": "(steps = 20 eta = 0.0 scale = 3.0)"}, "234.51 4.73 175.19 7.75 18.78"),
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "1603.35 102.21 185.04 5.05 7.10"),
        ({"method": "Naive PTQ","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "430.06 8.25 180.56 4.06 5.91"),
        ({"method": "Ours","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "430.06 8.25 180.83 4.02 5.81"),
        ({"method": "Q-Diffusion","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "234.51 5.12 148.74 5.37 9.56"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "234.51 5.12 149.74 5.11 8.49"),
        ({"method": "Q-Diffusion","format": "MP","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "234.51 4.81 121.10 9.97 18.23"),
        ({"method": "Ours","format": "MP","protocol": "(steps = 250 eta = 1.0 scale = 1.5)"}, "234.51 4.81 126.26 6.44 8.43"),
    ],
    model="LDM-4",
    benchmark="ImageNet 256 × 256",
)

table(
    10, "Table 3",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
    ],
    [
        ({"method": "Full precision","format": "32/32","weight_bits": "32","activation_bits": "32","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "3.00 7.13"),
        ({"method": "Full precision","format": "32/32","weight_bits": "32","activation_bits": "32","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "6.30 18.24"),
        ({"method": "Q-Diffusion","format": "8/8","weight_bits": "8","activation_bits": "8","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "3.80 9.95"),
        ({"method": "Q-Diffusion","format": "8/8","weight_bits": "8","activation_bits": "8","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "6.94 18.93"),
        ({"method": "Ours","format": "8/8","weight_bits": "8","activation_bits": "8","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "3.75 9.89"),
        ({"method": "Ours","format": "8/8","weight_bits": "8","activation_bits": "8","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "6.40 18.34"),
        ({"method": "Q-Diffusion","format": "4/8","weight_bits": "4","activation_bits": "8","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "6.72 18.80"),
        ({"method": "Q-Diffusion","format": "4/8","weight_bits": "4","activation_bits": "8","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "7.80 19.97"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "5.94 15.16"),
        ({"method": "Ours","format": "4/8","weight_bits": "4","activation_bits": "8","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "7.33 19.40"),
        ({"method": "Q-Diffusion","format": "MP","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "5.75 12.79"),
        ({"method": "Q-Diffusion","format": "MP","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "218.59 312.86"),
        ({"method": "Ours","format": "MP","model": "LDM-4 (steps = 200, eta = 1.0)","benchmark": "LSUN-Bedrooms 256 × 256"}, "5.49 12.04"),
        ({"method": "Ours","format": "MP","model": "LDM-8 (steps = 200, eta = 0.0)","benchmark": "LSUN-Churches 256 × 256"}, "17.99 37.34"),
    ],

)

coverage("Extracted Table 2 (p. 9), Table 3 (p. 10). MP refers to step-aware mixed precision. The Table 2 BOP compression ratio, component tests and separate latency panel are omitted. Other tables, figures and appendix results remain outside this extraction.")
