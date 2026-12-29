# Q343 | BiMatting: Efficient Video Matting via Binarization

table(
    8, "Table 2",
    [
        {"metric": "Alpha MAD","direction": "lower"},
        {"metric": "Alpha MSE","direction": "lower"},
        {"metric": "Alpha Grad","direction": "lower"},
        {"metric": "Alpha Conn","direction": "lower"},
        {"metric": "Alpha dtSSD","direction": "lower"},
        {"metric": "FG MSE","direction": "lower"},
    ],
    [
        ({"model": "DeepLabV3","method": "DeepLabV3","benchmark": "VM","protocol": "Low resolution","format": "32 bits"}, "14.47 9.67 8.55 1.69 5.18 -"),
        ({"model": "BGMv2","method": "BGMv2","benchmark": "VM","protocol": "Low resolution","format": "32 bits"}, "25.19 19.63 2.28 3.26 2.74 -"),
        ({"model": "RVM","method": "RVM (oracle)","benchmark": "VM","protocol": "Low resolution","format": "32 bits"}, "6.08 1.47 0.88 0.41 1.36 -"),
        ({"model": "RVM","method": "RVM-BNN†","benchmark": "VM","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "189.13 184.33 15.01 27.39 3.65 -"),
        ({"model": "RVM","method": "RVM-DoReFa","benchmark": "VM","protocol": "Low resolution","format": "1 bits"}, "51.64 34.50 8.85 7.14 4.09 -"),
        ({"model": "RVM","method": "RVM-ReCU†","benchmark": "VM","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "189.13 184.33 15.01 27.39 3.65 -"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "VM","protocol": "Low resolution","format": "1 bits"}, "28.49 18.16 6.80 3.74 3.64 -"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "VM","protocol": "Low resolution","format": "1 bits"}, "12.82 6.65 2.97 1.42 2.69 -"),
        ({"model": "DeepLabV3","method": "DeepLabV3","benchmark": "D646","protocol": "Low resolution","format": "32 bits"}, "24.50 20.1 20.30 6.41 4.51 -"),
        ({"model": "BGMv2","method": "BGMv2","benchmark": "D646","protocol": "Low resolution","format": "32 bits"}, "43.62 38.84 5.41 11.32 3.08 2.60"),
        ({"model": "RVM","method": "RVM (oracle)","benchmark": "D646","protocol": "Low resolution","format": "32 bits"}, "7.28 3.01 2.81 1.83 1.01 2.93"),
        ({"model": "RVM","method": "RVM-BNN†","benchmark": "D646","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "281.20 276.85 25.26 73.59 1.08 6.95"),
        ({"model": "RVM","method": "RVM-DoReFa","benchmark": "D646","protocol": "Low resolution","format": "1 bits"}, "133.63 116.69 17.09 35.08 2.58 6.97"),
        ({"model": "RVM","method": "RVM-ReCU†","benchmark": "D646","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "281.20 276.85 25.26 73.59 1.08 6.95"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "D646","protocol": "Low resolution","format": "1 bits"}, "56.41 43.10 14.05 14.85 2.56 6.85"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "D646","protocol": "Low resolution","format": "1 bits"}, "32.74 24.48 9.34 8.62 2.21 5.86"),
        ({"model": "DeepLabV3","method": "DeepLabV3","benchmark": "AIM","protocol": "Low resolution","format": "32 bits"}, "29.64 23.78 20.17 7.71 4.32 -"),
        ({"model": "BGMv2","method": "BGMv2","benchmark": "AIM","protocol": "Low resolution","format": "32 bits"}, "44.61 39.08 5.54 11.60 2.69 3.31"),
        ({"model": "RVM","method": "RVM (oracle)","benchmark": "AIM","protocol": "Low resolution","format": "32 bits"}, "14.84 8.93 4.35 3.83 1.01 5.01"),
        ({"model": "RVM","method": "RVM-BNN†","benchmark": "AIM","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "327.02 321.15 23.80 85.55 0.75 7.84"),
        ({"model": "RVM","method": "RVM-DoReFa","benchmark": "AIM","protocol": "Low resolution","format": "1 bits"}, "129.29 107.79 17.31 34.18 2.62 7.85"),
        ({"model": "RVM","method": "RVM-ReCU†","benchmark": "AIM","protocol": "Low resolution","format": "1 bits","notes": "Marked as crashed by the authors."}, "327.02 321.15 23.80 85.55 0.75 7.84"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "AIM","protocol": "Low resolution","format": "1 bits"}, "59.90 44.08 14.32 15.90 2.37 8.00"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "AIM","protocol": "Low resolution","format": "1 bits"}, "35.17 26.53 9.42 9.24 1.82 7.00"),
    ],

)

table(
    8, "Table 3",
    [
        {"metric": "SAD","direction": "lower"},
        {"metric": "MSE","direction": "lower"},
        {"metric": "Grad","direction": "lower"},
        {"metric": "dtSSD","direction": "lower"},
    ],
    [
        ({"model": "RVM","method": "RVM","benchmark": "VM","protocol": "High resolution","format": "32 bits"}, "6.57 1.93 10.55 1.90"),
        ({"model": "BGMv2∗","method": "BGMv2∗","benchmark": "VM","protocol": "High resolution","format": "32 bits"}, "49.83 44.71 74.71 4.09"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "VM","protocol": "High resolution","format": "1 bits"}, "31.60 20.29 34.28 4.08"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "VM","protocol": "High resolution","format": "1 bits"}, "18.16 11.15 21.90 3.25"),
        ({"model": "RVM","method": "RVM","benchmark": "D646","protocol": "High resolution","format": "32 bits"}, "8.67 4.28 30.06 1.64"),
        ({"model": "BGMv2∗","method": "BGMv2∗","benchmark": "D646","protocol": "High resolution","format": "32 bits"}, "57.40 52.00 149.20 2.56"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "D646","protocol": "High resolution","format": "1 bits"}, "57.38 42.14 71.24 3.03"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "D646","protocol": "High resolution","format": "1 bits"}, "52.85 44.08 61.60 3.12"),
        ({"model": "RVM","method": "RVM","benchmark": "AIM","protocol": "High resolution","format": "32 bits"}, "14.89 9.01 34.97 1.71"),
        ({"model": "BGMv2∗","method": "BGMv2∗","benchmark": "AIM","protocol": "High resolution","format": "32 bits"}, "45.76 38.75 124.06 2.02"),
        ({"model": "RVM","method": "RVM-ReAct","benchmark": "AIM","protocol": "High resolution","format": "1 bits"}, "57.38 42.14 71.24 3.03"),
        ({"model": "BiMatting","method": "BiMatting (Ours)","benchmark": "AIM","protocol": "High resolution","format": "1 bits"}, "48.27 38.37 61.72 2.80"),
    ],

)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 8). The tables preserve the reported outcomes of failed runs. Computational cost, parameter counts and the ablation study are omitted. Other tables, figures and appendix results remain outside this extraction.")
