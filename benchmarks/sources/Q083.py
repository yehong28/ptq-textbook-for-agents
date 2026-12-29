# Ditto: Quantization-aware Secure Inference of Transformers upon MPC
cols=[dict(model=m,benchmark=b,metric=k,direction="higher") for m in ["Bert-base","Bert-large"]
    for b,k in [("RTE","Accuracy"),("CoLA","Matthews correlation"),("QQP","F1"),("QNLI","Accuracy")]]
cols += [dict(model=m,benchmark="Wikitext-103",metric="Perplexity",direction="lower") for m in ["GPT2-base","GPT2-medium"]]
table(8,"Table 1",cols,[
    (dict(method="Baseline",protocol="No approximation"), "68.59 57.06 87.96 91.62 72.56 63.09 88.52 92.58 12.25 10.60"),
    (dict(method="MPCFormer",protocol="Quad"), "67.85 54.47 87.76 91.68 71.86 57.53 88.34 92.53 - -"),
    (dict(method="MPCFormer",protocol="Quad+2ReLU"), "64.30 52.75 86.95 90.76 70.29 55.53 87.64 91.85 - -"),
    (dict(method="PUMA",protocol="Poly"), "68.47 56.96 87.95 91.48 72.56 62.60 88.50 92.55 12.25 10.49"),
    (dict(method="Dittow/o{a}",protocol="No approximation"), "67.87 54.17 87.15 91.74 72.55 56.25 88.22 92.58 12.99 10.61"),
    (dict(method="Ditto",protocol="Quad"), "67.82 54.52 87.72 91.78 71.84 56.45 88.23 92.58 13.78 11.35"),
    (dict(method="Ditto",protocol="Quad+2ReLU"), "63.89 52.78 86.92 87.71 71.48 51.69 87.51 87.53 - -"),
])
table(8,"Table 2",[dict(protocol=f"Input length {n}",metric=k,unit=u) for n in [32,64,128,256]
    for k,u in [("Communication","GB"),("Time","s")]],[
    (dict(model="Bert-base",method="Baseline"),"2.79 13.57 6.24 27.32 15.12 53.17 40.65 114.83"),
    (dict(model="Bert-base",method="MPCFormer"),"2.08 35.15 3.02 63.94 6.70 124.81 19.12 253.20"),
    (dict(model="Bert-base",method="PUMA"),"2.16 12.97 4.65 22.59 10.59 43.98 26.07 88.70"),
    (dict(model="Bert-base",method="Ditto"),"0.72 7.36 1.68 14.80 4.35 30.58 12.78 62.48"),
    (dict(model="GPT2-base",method="Baseline"),"8.88 37.88 12.50 52.63 22.03 84.04 47.91 157.47"),
    (dict(model="GPT2-base",method="MPCFormer"),"3.05 57.57 4.01 104.97 7.73 182.20 20.24 403.85"),
    (dict(model="GPT2-base",method="PUMA"),"8.61 35.22 11.95 48.33 17.57 73.77 33.00 131.33"),
    (dict(model="GPT2-base",method="Ditto"),"3.59 19.52 5.18 29.41 8.25 49.93 17.44 93.52"),
],benchmark="Secure inference",direction="lower")
coverage("Utility and absolute inference cost, Tables 1–2. Omits relative speedup rows, WAN tests and ablations.")
