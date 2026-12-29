# Bitwidth Heterogeneous Federated Learning with Progressive Weight Dequantization
table(7,"Table 2",[dict(protocol=f"Int8 clients {pc}%",format=f,metric=m) for pc in [50,80]
    for f,m in [("Int8","Accuracy"),("Float32","Accuracy"),(None,"Gap"),(None,"Average accuracy")]],[
    (dict(method="LOCAL TRAINING"),["69.59 (± 0.34)","75.82 (± 0.41)","+6.23","72.71 (± 0.26)","69.39 (± 0.34)","76.41 (± 0.52)","+7.02","70.79 (± 0.34)"]),
    (dict(method="FEDAVG"),["76.88 (± 0.49)","76.23 (± 0.36)","-0.65","76.56 (± 0.36)","77.43 (± 0.83)","74.64 (± 1.21)","-2.79","76.87 (± 0.87)"]),
    (dict(method="FEDPROX"),["71.16 (± 0.35)","69.28 (± 0.90)","-1.88","70.22 (± 0.55)","69.60 (± 0.50)","66.28 (± 1.24)","-3.32","68.94 (± 0.57)"]),
    (dict(method="FEDPAQ"),["78.01 (± 0.55)","84.93 (± 0.30)","+6.93","81.47 (± 0.29)","76.61 (± 0.60)","82.27 (± 0.42)","+5.66","77.74 (± 0.49)"]),
    (dict(method="FEDCOM"),["75.37 (± 0.52)","77.69 (± 0.45)","+2.32","76.53 (± 0.38)","73.60 (± 1.08)","80.73 (± 0.73)","+7.12","75.03 (± 0.94)"]),
    (dict(method="FEDCOMGATE"),["76.74 (± 0.59)","77.36 (± 0.55)","+0.62","77.05 (± 0.36)","74.48 (± 0.63)","81.18 (± 0.56)","+6.70","75.82 (± 0.53)"]),
    (dict(method="FEDGROUPEDAVG"),["61.85 (± 0.78)","85.08 (± 0.28)","+23.23","73.46 (± 0.29)","71.76 (± 0.68)","78.07 (± 0.58)","+6.31","73.02 (± 0.65)"]),
    (dict(method="FEDGROUPEDAVG-ASYMMETRIC"),["78.39 (± 0.54)","84.97 (± 0.27)","+6.57","81.68 (± 0.26)","70.14 (± 0.36)","78.70 (± 0.48)","+8.56","71.85 (± 0.36)"]),
    (dict(method="PROWD"),["82.87 (± 0.37)","85.99 (± 0.20)","+3.12","84.43 (± 0.22)","79.23 (± 0.25)","81.26 (± 0.45)","+2.03","79.63 (± 0.23)"]),
],benchmark="CIFAR-10",model="VGG-7",unit="%",notes="95% confidence intervals over three runs. Right panel follows column header (80/20), despite repeated 50/50 in caption.")
table(8,"Table 3",[dict(format=x,metric="Accuracy") for x in ["INT6","INT8","INT12","INT16"]]+[dict(metric="Gap"),dict(metric="Average accuracy")],[
    (dict(method="LOCAL TRAINING"),"69.51 69.25 68.96 70.40 +0.89 69.50"),
    (dict(method="FEDAVG"),"80.17 85.71 86.49 87.02 +6.85 84.47"),
    (dict(method="FEDPAQ"),"80.78 85.30 85.98 86.93 +6.15 84.40"),
    (dict(method="FEDCOM"),"39.47 55.14 53.07 53.26 +13.79 49.65"),
    (dict(method="FEDCOMGATE"),"56.74 68.43 67.63 68.14 +11.69 64.70"),
    (dict(method="FEDGROUPEDAVG"),"79.27 80.62 76.94 77.39 -1.88 78.83"),
    (dict(method="FEDGROUP-ASYM"),"80.25 79.74 79.18 77.73 -2.52 79.38"),
    (dict(method="PROWD (OURS)"),"82.89 86.11 86.47 87.51 +4.62 85.50"),
],benchmark="CIFAR-10",model="VGG-7",unit="%",protocol="Int6/8/12/16 clients 30/30/20/20%")
coverage("Tables 2 and 3 heterogeneous clients. Omits Table 4 ablation.")
