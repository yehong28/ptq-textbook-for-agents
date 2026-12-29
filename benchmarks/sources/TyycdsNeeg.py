def runs(methods,results):
    return [(dict(method=m,model=m),v) for m,v in zip(methods,results)]
cfg=dict(metric="Relative L2 on trajectory",direction="lower",split="Test",
         notes="A dash indicates divergent inference. Zebra quantizes latent codes (p. 5).")
cols=[dict(benchmark=b) for b in ("Advection","Heat","Burgers","Wave b","Combined","Wave 2D","Vorticity 2D")]
table(7,"Table 3",cols,runs(["CAPE","CODA","[CLS] ViT","MPP-in-context","Zebra"],['0.00941 0.223 0.213 0.978 0.00857 – –',
 '0.00687 0.546 0.767 1.020 0.0120 0.777 0.678',
 '0.140 0.136 0.116 0.971 0.0446 0.271 0.972',
 '0.0902 0.472 0.582 0.472 0.0885 0.390 0.173',
 '0.00794 0.154 0.115 0.245 0.00965 0.207 0.119']),
    shots="1",protocol="Condition on a similar trajectory",**cfg)
table(9,"Table 4",cols,runs(["CAPE","CODA","MPP[2]","MPP[3]","MPP-in-context","Zebra"],['0.00682 0.234 0.225 1.10 0.0125 – –',
 '0.00560 0.378 0.472 0.994 0.0197 0.974 0.623',
 '0.0075 0.0814 0.100 1.0393 0.0250 0.285 0.101',
 '0.919 1.0393 0.581 0.900 0.201 0.596 0.219',
 '0.197 0.204 0.176 1.13 0.0985 0.363 0.1393',
 '0.00631 0.227 0.221 0.992 0.0084 0.201 0.0874']),
    shots="0",protocol="Prediction from two input frames",**cfg)
table(10,"Table 5",[dict(benchmark=b,shots=n) for b in ("Heat","Wave 2D","Vorticity 2D") for n in ("1","0")],
    runs(["CAPE","CODA","MPP[2]","MPP-in-context","Zebra"],['0.47 0.33 – – – –',
 '1.03 0.66 1.51 1.32 1.71 1.59',
 '– 0.19 – 0.70 – 0.22',
 '0.52 0.32 0.68 0.66 0.30 0.28',
 '0.15 0.34 0.68 0.55 0.24 0.21']),protocol="Out of distribution",**cfg)
coverage("Main Tables 3–5 on pp. 7, 9 and 10. Earlier tables, plotted curves and supplemental material are excluded.")
