def config(method,w,t):
    return dict(method=method,weight_bits=w,activation_bits=w,training=t)
def run(i,cols,values):
    table(7 if i==2 else 8,"Table "+str(i),cols,[(dict(model=m),v) for m,v in values],
        benchmark="ImageNet",metric="accuracy",direction="higher")
run(2,[dict(method="Full precision baseline")]+[config(m,w,"QAT from scratch") for w in "468" for m in ["OCTAV","Max-Scaling"]],[('ResNet-50', '76.07 75.15 72.67 76.07 76.01 76.24 76.12'),
 ('ResNet-18', '70.12 69.17 65.65 69.78 69.52 70.07 70.19'),
 ('ResNet-101', '77.28 76.48 72.53 77.30 77.04 77.31 77.15'),
 ('MobileNet-V2', '71.71 70.88 69.17 71.64 71.79 71.71 71.77'),
 ('MobileNet-V3-Small', '65.99 54.68 0.39 65.02 60.17 65.98 65.14'),
 ('MobileNet-V3-Large', '72.97 65.86 1.25 72.12 69.38 72.89 72.78')])
run(3,[config(m,"4","Short retraining QAT") for m in ["Dynamic OCTAV","Dynamic Max-Scaling","Static OCTAV","Static MSE sweep",
    "Static 99.9th percentile","Static 99.99th percentile","Static 99.999th percentile"]],[('ResNet-50', '75.38 71.44 75.84 75.85 75.66 75.51 75.29'),
 ('ResNet-18', '69.16 65.53 69.18 69.28 69.04 69.08 68.93'),
 ('ResNet-101', '76.10 70.88 76.96 77.01 76.79 76.99 76.34'),
 ('MobileNet-V2', '69.32 66.94 0.66 0.93 1.72 2.14 2.76'),
 ('MobileNet-V3-Small', '53.52 0.10 0.43 0.58 0.65 0.10 1.46'),
 ('MobileNet-V3-Large', '64.97 39.46 0.39 0.30 0.34 0.71 0.57')])
run(4,[config(m,"4","Long retraining QAT") for m in ["Dynamic OCTAV","Static OCTAV"]],[('ResNet-50', '76.21 76.46'),
 ('ResNet-18', '69.90 70.13'),
 ('ResNet-101', '76.84 77.48'),
 ('MobileNet-V2', '71.23 1.21'),
 ('MobileNet-V3-Small', '58.93 0.80'),
 ('MobileNet-V3-Large', '69.21 0.60')])
coverage("Tables 2–4. ImageNet comparisons, including the low static MobileNet scores. Other tables, plots and prose pending.")
