# Each row records the training length and the nominal W/A target.
data=[("Full precision","120","32","32",None,"13.2 71.9 44.6 70.5"),
    ("DDQ","30","4","8","mixed","1.8 71.7 5.8 71.0"),("DDQ","90","4","8","mixed","1.8 71.9 5.8 71.3"),
    ("Deep Compression",None,"4","32",None,"1.8 71.2 - -"),("HMQ","50","4","32","mixed","1.7 71.4 - -"),("HAQ","100","4","32","mixed","1.8 71.4 - -"),
    ("WPRN","100","4","8",None,"- - 5.8 66.4"),("BCGD","80","4","8",None,"- - 5.8 68.9"),("LQ-Net","120","4","32",None,"- - 5.8 70.0")]
for m,t,mode,v in [("DDQ","90","mixed","1.8 71.8 5.8 71.2"),("DDQ","30","mixed","1.8 71.5 5.8 71.0"),
    ("DDQ","90","fixed","1.8 71.3 5.8 71.1"),("DDQ","30","fixed","1.8 70.7 5.8 70.7"),
    ("PROFIT","140",None,"1.8 71.5 - -"),("SAT","150",None,"1.8 71.1 - -"),("HMQ","50","mixed","1.7 70.9 - -"),
    ("APOT","30",None,"1.8 69.7* - -"),("APOT","100",None,"1.8 71.0* 5.8 70.7"),("LSQ","90",None,"1.8 70.6* 5.8 71.1"),
    ("PACT","110",None,"1.8 61.4 5.6 69.2"),("DSQ","90",None,"1.8 64.8 5.8 69.6"),("TQT","50",None,"1.8 67.8 5.8 69.5"),
    ("Uhlich et al.","50","mixed","1.6 69.7 5.4 70.1"),("QIL","90",None,"- - 5.8 70.1"),("LQ-Net","120",None,"- - 5.8 69.3"),
    ("NICE","120",None,"- - 5.8 69.8"),("BCGD","80",None,"- - 5.8 67.4"),("Dorefa-Net","110",None,"- - 5.8 68.1")]:
    data.append((m,t,"4","4",mode,v))
models=["MobileNetV2","ResNet18"]
table(7,"Table 1",[dict(c,model=m) for m in models for c in [dict(metric="model size",unit="MB",direction="lower"),
    dict(metric="top-1 accuracy",direction="higher")]],
    [(dict(method=m,weight_bits=w,activation_bits=a,mixed_precision=mode,training=t+" epochs" if t else None),v) for m,t,w,a,mode,v in data],
    benchmark="ImageNet",notes="Bitwidths for mixed precision are targets. Asterisk indicates reimplementation with public code.")
table(7,"Table 2",[dict(method=m,protocol="Target 4, maximum "+k) for m,k in zip(["PACT + UQ","PACT + PoT","DDQ fixed","DDQ mixed","DDQ mixed"],"44468")],
    [(dict(model=m,metric=k,direction=d),v) for m,u,w in zip(models,["1× 1× 1× 0.98× 1.03×","1× 1× 1× 1.01× 0.96×"],["65.2 68.6 70.7 71.2 71.5","70.0 67.8 70.7 70.9 71.0"])
    for k,d,v in [("weight memory footprint","lower",u),("top-1 accuracy","higher",w)]],benchmark="ImageNet")
coverage("Tables 1–2, including training epochs and footprint ratios. Other ablations, figures and prose pending.")
