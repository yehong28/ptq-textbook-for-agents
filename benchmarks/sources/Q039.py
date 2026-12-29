shared=dict(benchmark="ImageNet",model="MobileNetV2",split="validation",direction="higher",unit="%")
rows=[]
for bits,group in [("4",[("LSQ*","69.5 -2.3"),("PACT","61.4 -10.3"),("DSQ","64.8 -6.9"),("EWGS","70.3 -1.6"),
    ("LSQ + BR","70.4 -1.4"),("LSQ + Dampen","70.5 -1.2"),("LSQ + Freeze","70.6 -1.1")]),
    ("3",[("LSQ*","65.3 -6.5"),("LSQ + BR","67.4 -4.4"),("LSQ + Dampen","67.8 -3.9"),("LSQ + Freeze","67.6 -4.1")])]:
    for m,v in group:
        rows.append((dict(method=m,weight_bits=bits,activation_bits=bits,training="QAT",notes="LSQ* from Han et al. (2021). Reference accuracy varies across papers."),v))
table(8,"Table 6",[dict(metric="accuracy")],[(dict(method="Full-precision",weight_bits="32",activation_bits="32"),"71.7")],**shared)
table(8,"Table 6",[dict(metric="accuracy"),dict(metric="difference from respective full precision")],rows,**shared)
coverage("Table 6, including reported differences. Earlier diagnostic and ablation tables remain to check.")
