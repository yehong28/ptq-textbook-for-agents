# Predicting High-precision Depth on Low-Precision Devices Using 2D Hilbert Curves
table(7,"Table 1",[dict(metric=m,unit=u,direction=d,format=f,hardware=h) for m,u,d in [
    ("Abs Rel","%","lower"),("RMSE","px","lower"),("SC",None,"higher"),("EPE","px","lower"),("D1","%","lower")]
    for f,h in [("FP32","CPU"),("W8A8","DSP"),("W8A8","CPU dequantization")]],[
    (dict(model="DispNet",method="DispNet"), "1.01 2.03 1.15 1.12 2.24 1.10 0.86 0.58 0.68 0.29 0.69 0.31 1.81 5.35 1.73"),
    (dict(model="h1DispNet",method="h1DispNet"), "1.06 1.50 1.12 0.97 1.09 0.97 0.86 0.67 0.79 0.27 0.35 0.29 1.27 2.25 1.27"),
    (dict(model="h2DispNet",method="h2DispNet"), "0.85 0.98 0.88 0.90 0.94 0.91 0.87 0.75 0.83 0.22 0.25 0.23 1.01 1.26 1.02"),
    (dict(model="h3DispNet",method="h3DispNet"), "0.88 0.93 0.87 1.00 1.03 1.00 0.87 0.81 0.86 0.24 0.24 0.24 1.25 1.26 1.25"),
    (dict(model="h4DispNet",method="h4DispNet"), "0.90 0.94 0.92 1.02 1.02 1.02 0.85 0.83 0.85 0.24 0.25 0.24 1.24 1.25 1.24"),
    (dict(model="DPT",method="DPT"), "0.75 4.18 1.48 0.87 2.09 1.03 0.89 0.52 0.87 0.21 1.03 0.39 0.95 5.78 1.39"),
    (dict(model="h1DPT",method="h1DPT"), "0.70 1.48 0.78 0.88 1.41 0.89 0.88 0.54 0.88 0.20 0.41 0.22 1.01 2.77 1.03"),
    (dict(model="h2DPT",method="h2DPT"), "0.71 1.12 0.72 0.91 1.02 0.91 0.88 0.62 0.88 0.20 0.29 0.20 1.07 1.27 1.08"),
    (dict(model="h3DPT",method="h3DPT"), "0.55 1.35 0.63 0.80 1.33 0.80 0.90 0.70 0.90 0.15 0.32 0.17 0.78 1.28 0.78"),
    (dict(model="h4DPT",method="h4DPT"), "0.74 1.27 0.76 0.94 1.38 0.94 0.87 0.73 0.86 0.21 0.32 0.21 1.14 1.62 1.14"),
],benchmark="ScanNet v2 rendered stereo",notes="Samsung S24+, Snapdragon 8 Gen 3.")
table(8,"Table 2",[dict(metric=m,unit=u,direction=d) for m,u,d in [
    ("Abs Rel","%","lower"),("EPE","px","lower"),("D1","%","lower"),("SC",None,"higher"),("T","ms","lower"),("P","mW·s/infr.","lower")]],[
    (dict(model="DispNet",method="Original",format="FP32"), "1.01 0.29 1.81 0.858 - -"),
    (dict(model="DispNet",method="Original",format="FP16"), "1.50 0.37 1.80 0.855 19.54 19.52"),
    (dict(model="DispNet",method="Original",format="W8A16"), "1.78 0.63 5.22 0.798 18.7 12.3"),
    (dict(model="DispNet",method="Original",format="W8A8"), "2.02 0.69 5.34 0.585 10.5 7.1"),
    (dict(model="DispNet",method="Ours",format="W8A8"), "0.93 0.24 1.26 0.807 12.0 8.7"),
    (dict(model="DPT",method="Original",format="FP32"), "0.75 0.21 0.95 0.889 - -"),
    (dict(model="DPT",method="Original",format="FP16"), "1.14 0.27 0.97 0.884 54.1 110.5"),
    (dict(model="DPT",method="Original",format="W8A16"), "4.03 0.97 5.58 0.825 46.2 64.5"),
    (dict(model="DPT",method="Original",format="W8A8"), "4.16 1.03 5.76 0.520 26.7 28.3"),
    (dict(model="DPT",method="Ours",format="W8A8"), "1.35 0.32 1.28 0.697 30.4 29.7"),
],benchmark="ScanNet v2 rendered stereo",hardware="Samsung S24+, Snapdragon 8 Gen 3",notes="Ours includes transfer and CPU postprocessing.")
coverage("Tables 1 and 2 at the paper’s respective precisions. Omits visual and appendix comparisons.")
